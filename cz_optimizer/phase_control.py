"""Use Lab Control Center device profiles to control the CZ instruments over VISA."""

import ctypes as C
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import json
import re


def resolve_phase_device(path, name: str) -> str:
    return resolve_device(path, name, "dg4000", "RIGOL DG4000")


def resolve_device(path, name: str, kind: str, model: str) -> str:
    with path.open(encoding="utf-8-sig") as source:
        data = json.load(source)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("请选 Lab Control Center 的设备配置或导出的配置 JSON。")
    if data.get("format") == "rigol-control-configuration":
        files = data.get("files")
        data = files.get("devices.json") if isinstance(files, dict) else None
    devices = data.get("devices") if isinstance(data, dict) and data.get("schema_version") == 1 else None
    if not isinstance(devices, list):
        raise ValueError("Lab Control Center 配置里没有设备列表。")
    key = "".join(name.split()).casefold()
    matching = [item for item in devices if isinstance(item, dict)
                and key and key == "".join(str(item.get("name", "")).split()).casefold()]
    if len(matching) != 1:
        raise ValueError(f"请在 Lab Control Center 配置里确认「{name}」对应唯一一台设备。")
    item = matching[0]
    if item.get("kind") != kind:
        raise ValueError(f"「{name}」的设备类型与 {model} 不符。")
    resource = item.get("resource")
    if not isinstance(resource, str) or not re.fullmatch(
            r"(?:TCPIP|USB)\d*::[\x21-\x7e]+::(?:INSTR|SOCKET)", resource.strip(), re.IGNORECASE):
        raise ValueError(f"「{name}」需要有效的 USB 或 LAN VISA 地址。")
    return resource.strip()


def _uncoupled(reply: str) -> bool:
    if reply in {"0", "OFF"}:
        return True
    entries = reply.split(",")
    if len(entries) != 3:
        return False
    states = {}
    for entry in entries:
        key, separator, value = entry.partition(":")
        if not separator or key.strip()[:4] in states:
            return False
        states[key.strip()[:4]] = value.strip()
    return set(states) == {"FREQ", "PHAS", "AMPL"} and all(v in {"OFF", "0"} for v in states.values())


def read_phase(instrument, channel: int, angle: int | None = None) -> int:
    if type(channel) is not int or channel not in (1, 2):
        raise ValueError("请选择 420 PSK 相位接在 CH1 还是 CH2。")
    if angle is not None and (type(angle) is not int or not 0 <= angle <= 180):
        raise ValueError("PSK 相位须为 0–180° 范围内的整数。")
    identity = instrument.query("*IDN?").split(",")
    if len(identity) < 2 or "RIGOL" not in identity[0].upper() or not re.fullmatch(
            r"DG4\d{3}", identity[1].strip().upper()):
        raise ValueError("所连仪器未识别为 RIGOL DG4000 系列。")
    if not _uncoupled(instrument.query(":COUP:STAT?").strip().upper()):
        raise ValueError("无法确认 DG4000 的两个通道独立，请检查通道耦合设置。")
    source = f":SOUR{channel}"
    if (instrument.query(f"{source}:MOD?").strip().upper() not in {"1", "ON"}
            or instrument.query(f"{source}:MOD:TYPE?").strip().strip('"').upper() not in {"PSK", "PSKEY"}
            or instrument.query(f"{source}:MOD:PSK:SOUR?").strip().strip('"').upper() not in {"EXT", "EXTERNAL"}):
        raise ValueError(f"请先在 Lab Control Center 确认 CH{channel} 已启用 PSK，并选择外部调制源。")
    command = f"{source}:MOD:PSK:PHAS"
    if angle is not None:
        instrument.write(f"{command} {angle}")
        if instrument.query("*OPC?").strip() != "1":
            raise ValueError("相位仪器未确认完成设置。")
    try:
        actual = Decimal(instrument.query(command + "?").strip())
        if not actual.is_finite() or not 0 <= actual <= 180 or actual != int(actual):
            raise ValueError()
    except (InvalidOperation, ValueError):
        raise ValueError("相位仪器未返回 0–180° 的有效整数角度。") from None
    if angle is not None and actual != angle:
        raise ValueError(f"PSK 相位读回为 {actual}°，设定值为 {angle}°。")
    return int(actual)


def read_frequency(instrument, frequency_step: int | None = None, *, bounds=(10700, 11300)) -> int:
    low, high = bounds
    if frequency_step is not None and (type(frequency_step) is not int or not low <= frequency_step <= high):
        raise ValueError(f"1013 频率须在 {low/100:g}–{high/100:g} MHz 范围内，步长为 0.01 MHz。")
    identity = instrument.query("*IDN?").split(",")
    if len(identity) < 2 or "SIGLENT" not in identity[0].upper() or identity[1].strip().upper() != "SSG3021X":
        raise ValueError("1013 未识别为 SIGLENT SSG3021X。")
    if instrument.query(":SWEep:STATe?").strip().strip('"').upper() != "OFF":
        raise ValueError("1013 须处于固定频率模式，请在设备中心确认扫描已关闭。")
    if instrument.query(":OUTPut?").strip().upper() not in {"1", "ON"}:
        raise ValueError("1013 的 RF 输出未开启，请在设备中心核对。")
    command = ":FREQuency"
    if frequency_step is not None:
        if int(instrument.query("*ESR?")) & 0x3C:
            raise ValueError("1013 报告已有的仪器错误，请核对后重试。")
        instrument.write(f"{command} {frequency_step * 10000}")
        if int(instrument.query("*ESR?")) & 0x3C:
            raise ValueError("1013 报告设频错误。")
    try:
        actual = Decimal(instrument.query(command + "?").strip()) / 10000
        if not actual.is_finite() or not low <= actual <= high or actual != actual.to_integral_value():
            raise ValueError
    except (InvalidOperation, ValueError):
        raise ValueError(f"1013 未读回 {low/100:g}–{high/100:g} MHz 内有效的 0.01 MHz 刻度频率。") from None
    if frequency_step is not None and actual != frequency_step:
        raise ValueError(f"1013 频率读回为 {actual / 100:.2f} MHz，设定值为 {frequency_step / 100:.2f} MHz。")
    return int(actual)


class VisaSession:
    """Small NI-VISA C API transport for the FPGA SDK's Python process."""

    def __init__(self, resource: str):
        self.resource = resource
        self.manager, self.session = C.c_uint32(), C.c_uint32()
        try:
            self.library = C.WinDLL("visa64.dll")
        except OSError as exc:
            raise RuntimeError("未找到 64 位 VISA 驱动。请在实验机安装支持该设备的 VISA。") from exc
        handle = C.c_uint32
        pointer = C.POINTER(handle)
        for name, args in {
            "viOpenDefaultRM": (pointer,),
            "viOpen": (handle, C.c_char_p, handle, handle, pointer),
            "viSetAttribute": (handle, handle, C.c_size_t),
            "viWrite": (handle, C.c_char_p, handle, pointer),
            "viRead": (handle, C.c_void_p, handle, pointer),
            "viClose": (handle,),
        }.items():
            fn = getattr(self.library, name)
            fn.argtypes, fn.restype = args, C.c_int32

    def _call(self, name, *args):
        code = getattr(self.library, name)(*args)
        if code < 0:
            raise OSError(f"VISA {name} 失败（0x{code & 0xffffffff:08X}），请检查仪器连接和占用情况。")

    def __enter__(self):
        try:
            self._call("viOpenDefaultRM", C.byref(self.manager))
            self._call("viOpen", self.manager, self.resource.encode("ascii"), 1, 2500, C.byref(self.session))
            self._call("viSetAttribute", self.session, 0x3FFF001A, 2500)  # I/O timeout in ms
            self._call("viSetAttribute", self.session, 0x3FFF0018, 10)    # newline terminator
            self._call("viSetAttribute", self.session, 0x3FFF0038, 1)     # enable read terminator
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_error):
        for handle in (self.session, self.manager):
            if handle.value:
                self.library.viClose(handle)

    def write(self, command):
        data = (command + "\n").encode("ascii")
        written = C.c_uint32()
        self._call("viWrite", self.session, data, len(data), C.byref(written))
        if written.value != len(data):
            raise OSError("VISA 命令发送不完整。")

    def query(self, command):
        self.write(command)
        data, received = C.create_string_buffer(4096), C.c_uint32()
        self._call("viRead", self.session, data, len(data), C.byref(received))
        if not 0 < received.value < len(data):
            raise ValueError("VISA 未返回一行有效读回。")
        return data.raw[:received.value].decode("ascii").strip()


def set_or_read_phase(settings, angle=None) -> int:
    with VisaSession(settings["resource"]) as instrument:
        return read_phase(instrument, settings["channel"], angle)


def set_or_read_frequency(settings, frequency_step=None) -> int:
    with VisaSession(settings["resource"]) as instrument:
        return read_frequency(instrument, frequency_step, bounds=settings.get("bounds", (10700, 11300)))


@contextmanager
def armed_frequency_sweep(instrument, frequencies, bounds):
    """Apply and verify STEP settings while OFF, then arm for rising edges."""
    if (len(frequencies) < 2 or any(type(f) is not int or not bounds[0] <= f <= bounds[1] for f in frequencies)
            or frequencies[1] <= frequencies[0]
            or list(frequencies) != list(range(frequencies[0], frequencies[-1] + 1, frequencies[1] - frequencies[0]))):
        raise ValueError("1013 外触发扫频需要等间距的递增频率表")
    original = read_frequency(instrument, bounds=bounds)
    settings = (
        (":SWEep:TYPE", "STEP"), (":SWEep:MODE", "CONTinue"), (":SWEep:DIRect", "FWD"),
        (":SWEep:SWEep:TRIGger:TYPE", "AUTO"), (":SWEep:POINt:TRIGger:TYPE", "EXT"),
        (":INPut:TRIGger:SLOPe", "POSitive"), (":SWEep:STEP:SHAPe", "SAWTooth"),
        (":SWEep:STEP:SPACe", "LINear"), (":SWEep:STEP:DWELl", .030),
        (":SWEep:STEP:STARt:FREQuency", frequencies[0] * 10000),
        (":SWEep:STEP:STOP:FREQuency", frequencies[-1] * 10000),
        (":SWEep:STEP:POINts", len(frequencies)),
    )

    def confirm(command, expected):
        actual = instrument.query(command + "?").strip().strip('"').upper()
        if isinstance(expected, str):
            matches = actual.startswith(expected[:3].upper())
        else:
            matches = Decimal(actual) == Decimal(str(expected))
        if not matches:
            raise ValueError(f"1013 {command} 读回为 {actual}，期望 {expected}")
        return actual

    try:
        for command, value in settings:
            instrument.write(f"{command} {value}")
        if instrument.query("*OPC?").strip() != "1" or int(instrument.query("*ESR?")) & 0x3C:
            raise ValueError("1013 未确认扫频配置完成")
        config_readback = {command: confirm(command, value) for command, value in settings}
        confirm(":SWEep:STATe", "OFF")
        instrument.write(":SWEep:STATe FREQ")
        confirm(":SWEep:STATe", "FREQ")
        confirm(":SWEep:POINt:TRIGger:TYPE", "EXT")
        yield config_readback
    finally:
        instrument.write(":SWEep:STATe OFF")
        confirm(":SWEep:STATe", "OFF")
        read_frequency(instrument, original, bounds=bounds)


"""Windows adapter for the CZ instruments and three portable experiment SDKs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
from threading import Event
from time import monotonic
from .archive import create_run_folder

from .core import Count, Measurement, Point
from .phase_control import resolve_device, resolve_phase_device


@dataclass
class HardwareConfig:
    fpga_root: str = ""
    capture_root: str = ""
    analysis_root: str = ""
    project: str = ""
    sequence: str = ""
    excitation_sequence: str = ""
    variables: str = ""
    fpga_port: str = ""
    counter_port: str = ""
    instrument_command: str = ""
    channels: str = "0,1,5,6,10,11,15,20"
    pairs: str = "0,1;5,6;10,11"
    singles: str = "15,20"
    rows_per_cycle: int = 3
    output: str = ""
    thresholds: str = ""
    loading_readouts: str = "1,-1"
    lab_devices: str = ""
    phase_device: str = "420"
    phase_channel: int = 0
    frequency_device: str = "1013"
    ni_device: str = ""
    arm_mode: int = 999
    addressing_profile: str = ""
    labsuite: str = ""


def _path(value: str, label: str, *, directory: bool = False) -> Path:
    if not value.strip():
        raise ValueError(f"请填写{label}")
    path = Path(value).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{label}不存在：{path}")
    return path


def _integers(text: str, label: str) -> list[int]:
    try:
        values = [int(value.strip()) for value in text.replace("，", ",").split(",")]
    except ValueError:
        raise ValueError(f"{label}须填写以逗号分隔的整数") from None
    if len(set(values)) != len(values):
        raise ValueError(f"{label}含重复编号")
    return values


def _validate(config: HardwareConfig) -> dict:
    data = asdict(config)
    root_checks = (
        ("fpga_root", "FPGA 控制软件目录", "fpga_python_control"),
        ("capture_root", "串口采集软件目录", "serial_data_acquisition"),
        ("analysis_root", "数据分析软件目录", "experiment_data_processing"),
    )
    if config.labsuite:
        from .labsuite import profile
        data["labsuite"] = str(_path(config.labsuite, "LabSuite 接入文件"))
        settings = data["suite_settings"] = profile(data["labsuite"])
        for key, domain in zip(("fpga_root","capture_root","analysis_root"), ("fpga","acquisition","processing")):
            data[key] = str(Path(settings["root"]) / "apps" / domain)
    else:
        for key, label, module in root_checks:
            path = _path(data[key], label, directory=True)
            if not (path / "runtime/python/python.exe").is_file() or not (path / "src" / module / "__init__.py").is_file():
                raise ValueError(f"{label}应为完整解压的 Windows 便携版目录")
            data[key] = str(path)
        _path(str(Path(data["capture_root"]) / "integration.json"), "串口联动入口 integration.json")
    for key, label in (("project", "FPGA 板卡工程"), ("sequence", "门时序"), ("variables", "共享变量表")):
        data[key] = str(_path(data[key], label))
    if not config.labsuite:
        if not (config.fpga_port.strip() and config.counter_port.strip()):
            raise ValueError("请填写 FPGA 与计数器各自的 COM 口")
        data["fpga_port"] = config.fpga_port.strip()
        data["counter_port"] = config.counter_port.strip()
        if data["fpga_port"].upper() == data["counter_port"].upper():
            raise ValueError("FPGA 控制口和计数器串口不能是同一个 COM 口")
    if config.lab_devices.strip():
        file = _path(config.lab_devices, "Lab Control Center 配置 JSON")
        if config.phase_channel not in (1, 2):
            raise ValueError("请选择 420 PSK 相位所在的 CH1 或 CH2。")
        data["phase_setup"] = {"resource": resolve_phase_device(file, config.phase_device),
                               "channel": config.phase_channel}
        if not config.instrument_command.strip():
            data["frequency_setup"] = {"resource": resolve_device(
                file, config.frequency_device, "siglent_ssg", "SIGLENT SSG")}
    if config.instrument_command.strip():
        try:
            argv = json.loads(config.instrument_command)
        except (TypeError, ValueError):
            raise ValueError("仪器命令须填写 JSON 参数数组，例如 [\"C:/Lab/Python/python.exe\", \"D:/Lab/bridge.py\"]") from None
        if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or not arg.strip() for arg in argv):
            raise ValueError("仪器命令须为非空的 JSON 字符串数组")
        argv[0] = str(_path(argv[0], "仪器命令的可执行文件"))
        if Path(argv[0]).suffix.lower() not in {".exe", ".com"}:
            raise ValueError("仪器命令第一项应为 Windows 可执行文件，例如 python.exe")
        data["argv"] = argv
    elif not data.get("frequency_setup"):
        raise ValueError("请填写 Lab Control Center 设备配置，或填写已有的仪器控制命令。")
    if type(config.rows_per_cycle) is not int or not 3 <= config.rows_per_cycle <= 10003:
        raise ValueError("每次实验的计数行数须在 3–10003 之间")
    channels = _integers(config.channels, "数据列")
    pairs = [_integers(value, "双原子通道组") for value in config.pairs.replace("；", ";").split(";")]
    singles = _integers(config.singles, "单原子通道")
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("每个双原子组需要两个通道，组之间用分号隔开")
    used = [channel for pair in pairs for channel in pair] + singles
    if not set(used) <= set(channels) or len(set(used)) != len(used) or min(channels) < 0:
        raise ValueError("单原子、双原子分组须使用互不重复的已选非负数据列")
    rows = _integers(config.loading_readouts, "装载和回捕行")
    if len(rows) != 2 or any(not -config.rows_per_cycle <= row < config.rows_per_cycle for row in rows):
        raise ValueError("填写两项有效的装载和回捕零基行号，-1 表示末行")
    rows = [row % config.rows_per_cycle for row in rows]
    if rows[0] == rows[1] or rows[1] == 1:
        raise ValueError("装载和回捕必须为不同的行，回捕行不能为第二行")
    try:
        thresholds = json.loads(config.thresholds or "{}")
        if not isinstance(thresholds, dict):
            raise ValueError
        presence = {0, 1, config.rows_per_cycle - 1, *rows}
        allowed = {f"{channel}:{row}" for channel in channels for row in range(config.rows_per_cycle)}
        if not set(thresholds) <= allowed:
            raise ValueError
        if any(type(value) not in (float, int) or not isfinite(value) for value in thresholds.values()):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ValueError("手动阈值须用有效通道和零基读出行，例如 {\"0:1\":12,\"0:2\":12}") from None
    data.update(channel_ids=channels, pair_channels=pairs, single_channels=singles,
                loading_rows=rows, manual_thresholds=thresholds)
    if not config.output.strip():
        raise ValueError("请设置实验原始数据目录")
    output = Path(config.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    data["output"] = str(output)
    return data


def _write_request(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def calibration_templates(arm_mode=999):
    directory = Path(__file__).with_name("sequences")
    if arm_mode == 190:
        p00 = directory / "CZ190_P00_5short.fseq"
        bell = directory / "CZ190_BELL_POPULATION_5short.fseq"
        return {"excitation": p00, "psk": p00, "check": p00, "phase_repeat": p00,
                "readout": directory / "CZ190_READOUT_5short.fseq",
                "z": directory / "CZ190_Z_5short.fseq",
                "bell_population": bell, "cz_echo": bell, "rb": bell,
                "bell_parity": directory / "CZ190_BELL_PARITY_5short.fseq"}
    return {"excitation": directory / "CZ_EXCITATION_PSK_ADDR.fseq",
            "psk": directory / "PSK.fseq", "z": directory / "CZ_Z_BLOWAWAY_999.fseq"}


class HardwareBackend:
    """Run one constant instrument setting per sealed acquisition."""

    point_overhead = 8.0  # Initial estimate includes one 3-second tail.
    cycle_seconds = 0.30830324

    def __init__(self, config: HardwareConfig, *, calibration=None, run_folder=None, diagnostic_only=False,
                 workflow_steps=None):
        if config.arm_mode not in (999, 190):
            raise ValueError("ARM 模式须为 999 或 190")
        arm_mode = config.arm_mode
        if diagnostic_only and (arm_mode != 190 or calibration is None):
            raise ValueError("计数检查需要 MODE 190 校准配置")
        self.diagnostic_only = diagnostic_only
        self.templates = calibration_templates(arm_mode) if calibration is not None else None
        if self.templates:
            calibration.validate(require_thresholds=not diagnostic_only)
            if config.excitation_sequence.strip():
                self.templates["excitation"] = _path(config.excitation_sequence, "共振与 Rabi 时序")
            config = replace(config, sequence=str(self.templates["psk"]), rows_per_cycle=8 if arm_mode == 190 else 3,
                             loading_readouts="1,-1", thresholds="")
        self.data = _validate(config)
        self.addressing = None
        if self.templates:
            self.data["frequency_bounds"] = [10000, 12000]
            if max(self.data["channel_ids"]) >= 24 or len(self.data["single_channels"]) < 2:
                raise ValueError("校准需要 24 列计数和至少两个单原子参考通道")
            self.data["manual_thresholds"] = {
                f"{ch}:{row}": threshold
                for ch, threshold in enumerate(calibration.manual_thresholds) for row in (1, config.rows_per_cycle - 1)
            }
        else:
            needed = {f"{ch}:{r}" for ch in self.data["channel_ids"] for r in self.data["loading_rows"]}
            if not needed.issubset(self.data["manual_thresholds"]):
                raise ValueError("请先填写本轮各通道装载和末次读出的固定阈值")
        self.config = config
        self.run_folder = run_folder or create_run_folder(Path(self.data["output"]))
        self.root = self.run_folder / "hardware"
        self.root.mkdir()
        self._block_number = 0
        self.worker = Path(__file__).with_name("_experiment_worker.py").resolve()
        if not self.worker.is_file():
            raise RuntimeError("程序缺少实验 SDK 子进程文件 _experiment_worker.py")
        request = self.root / "preflight.json"
        preflight = self.data
        if self.templates:
            preflight = {**self.data, "sequence": str(self.templates["check" if diagnostic_only else "excitation"]),
                         "preflight_pulse_ns": calibration.resonance_pulse_ns or None,
                         "calibration": {"kind": "共振粗扫", "axis": None,
                                                       "values": [], "blow": False,
                                                       "task": "check" if diagnostic_only else None}}
        _write_request(request, preflight)
        result = self._invoke("fpga_root", "preflight", request)
        cycle = float(result["cycle_seconds"])
        if not isfinite(cycle) or cycle <= 0:
            raise RuntimeError("FPGA SDK 未返回有效的时序周期")
        self.cycle_seconds = cycle
        if self.templates and not diagnostic_only:
            self.resonance_pulse_ns = result["resonance_pulse_ns"]
            if arm_mode == 999 or workflow_steps is None or 12 in workflow_steps:
                z_request = self.root / "preflight-z.json"
                _write_request(z_request, {**self.data, "sequence": str(self.templates["z"]),
                                          "calibration": {"kind": "Z 补偿预检", "axis": "t_ramsey",
                                                          "values": [5, 25], "blow": arm_mode == 999,
                                                          "task": "z" if arm_mode == 190 else None}})
                self._invoke("fpga_root", "preflight", z_request)
            if arm_mode == 190 and (workflow_steps is None or {9, 10} & workflow_steps):
                echo_request = self.root / "preflight-echo.json"
                _write_request(echo_request, {**self.data, "sequence": str(self.templates["cz_echo"]),
                                              "calibration": {"kind": "双 CZ 回波预检", "axis": None,
                                                              "values": [], "blow": False,
                                                              "task": "cz_echo",
                                                              "parameters": {"echo_blocks": 5}}})
                self._invoke("fpga_root", "preflight", echo_request)
            if arm_mode == 190 and (workflow_steps is None or 11 in workflow_steps):
                phase_request = self.root / "preflight-echo-phase.json"
                _write_request(phase_request, {**self.data, "sequence": str(self.templates["cz_echo"]),
                                               "calibration": {"kind": "回波相位预检", "axis": None,
                                                               "values": [], "blow": False, "task": "cz_echo",
                                                               "parameters": {
                                                                   "echo_blocks": calibration.echo_phase_blocks,
                                                                   "analysis_axis": "minus",
                                                                   "analysis_z_ns": calibration.bell_z_quarter_ns}}})
                self._invoke("fpga_root", "preflight", phase_request)
        if not diagnostic_only:
            self._invoke("fpga_root", "instrument", request)
        self.port_request = None
        if config.labsuite:
            return
        from .fpga_handoff import PortRequest
        self.port_request = PortRequest(config.fpga_port)
        self.port_request.start()

    def _invoke(self, package: str, mode: str, request: Path, stop: Event | None = None) -> dict:
        root = Path(self.data[package])
        interpreter = root / "runtime/python/python.exe"
        if self.data.get("labsuite") and package == "fpga_root":
            interpreter = root / "python.exe"
        args = [str(interpreter), "-I", "-B", str(self.worker), mode, str(root), str(request)]
        env = {name: value for name, value in os.environ.items()
               if name.upper() not in {"PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"}}
        with subprocess.Popen(
            args, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace",
            creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
        ) as child:
            if mode == "acquire":
                # A running FPGA worker owns the serial port. Ask it to stop safely instead
                # of killing it and losing the boundary stop and capture finish handshake.
                while True:
                    if stop is not None and stop.is_set():
                        (request.parent / "stop.request").touch(exist_ok=True)
                    try:
                        stdout, stderr = child.communicate(timeout=.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            else:
                try:
                    stdout, stderr = child.communicate(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.communicate()
                    raise RuntimeError(f"实验接口 {mode} 超时") from None
        (request.parent / (mode + ".log")).write_text(stderr, encoding="utf-8")
        if child.returncode:
            raise RuntimeError((stderr.strip() or stdout.strip())[-2000:] or f"实验接口 {mode} 失败")
        try:
            response = json.loads(stdout)
        except ValueError:
            raise RuntimeError(f"实验接口 {mode} 返回无效数据，见 {request.parent}") from None
        if not isinstance(response, dict):
            raise RuntimeError(f"实验接口 {mode} 未返回数据对象")
        return response

    def measure(self, point: Point, shots: int, stop: Event) -> Measurement | None:
        if stop.is_set():
            return None
        if type(shots) is not int or not 1 <= shots <= 2**31-1:
            raise ValueError("实际采样次数须为正整数")
        if not (150 <= point.pulse_ns <= 350 and point.pulse_ns % 5 == 0 and
                10700 <= point.frequency_step <= 11300 and 0 <= point.phase_deg <= 180):
            raise ValueError("候选点超出硬件允许的范围或步长")
        self._block_number += 1
        block = self.root / f"block-{self._block_number:04}"
        block.mkdir()
        data = {**self.data, "block": str(block), "point": asdict(point), "shots": shots}
        request = block / "request.json"
        _write_request(request, data)
        started = monotonic()
        capture = self._invoke("fpga_root", "acquire", request, stop)
        if capture.get("cancelled"):
            return None
        data.update(capture_directory=capture["directory"], run_id=capture["run_id"])
        _write_request(request, data)
        result = self._invoke("analysis_root", "analyze", request)
        if result.get("cancelled"):
            return None
        self.cycle_seconds = float(capture["cycle_seconds"])
        overhead = max(0., monotonic() - started - self.cycle_seconds * result["shots"])
        self.point_overhead = .65 * self.point_overhead + .35 * overhead
        return Measurement(point, result["shots"], Count(*result["pair"]), Count(*result["single"]),
                           capture["directory"],
                           tuple(Count(*v) for v in result["counts"][:len(self.data["pair_channels"])]),
                           tuple(Count(*v) for v in result["counts"][len(self.data["pair_channels"]):]))

    def close(self) -> None:
        if self.port_request is not None:
            self.port_request.close()

    def capture_calibration(self, kind, *, frequency, phase, pulse, shots, axis, values, blow, stop,
                            task=None, parameters=None):
        if stop.is_set():
            return None
        if self.diagnostic_only and task != "check":
            raise ValueError("检查连接只运行 MODE 190 的计数检查")
        parameters = dict(parameters or {})
        template = "z" if axis == "t_ramsey" else "psk"
        if kind.startswith("共振") or kind == "Rabi 扫宽":
            template = "excitation"
        if task is not None:
            if self.config.arm_mode != 190:
                raise ValueError("此测量需要 ARM MODE 190 的五短窗时序")
            if task == "local":
                if parameters.get("sequence"):
                    sequence = _path(parameters["sequence"], "现场核对过的寻址时序")
                else:
                    if parameters.get("operations") and not parameters.get("addressing"):
                        if self.addressing is None and self.config.addressing_profile.strip():
                            from .local_timing import read_addressing
                            path = _path(self.config.addressing_profile, "已验证的局域寻址配置")
                            self.addressing = read_addressing(path, self.data["pair_channels"])
                        parameters["addressing"] = self.addressing
                    if not parameters.get("operations") or not parameters.get("addressing"):
                        raise ValueError("请提供经现场核对的寻址映射或寻址时序")
                    sequence = self.templates["bell_population"]
            elif task in ("check", "readout", "z", "bell_population", "bell_parity", "phase_repeat", "cz_echo", "rb"):
                sequence = self.templates[task]
            else:
                raise ValueError(f"未知的 MODE 190 测量：{task}")
        else:
            sequence = self.templates[template]
        self._block_number += 1
        block = self.root / f"block-{self._block_number:04}"
        block.mkdir()
        data = {**self.data, "block": str(block), "shots": shots,
                "sequence": str(sequence),
                "point": asdict(Point(pulse, frequency, phase)),
                "calibration": {"kind": kind, "axis": axis, "values": values, "blow": blow,
                                "task": task, "parameters": parameters}}
        request = block / "request.json"
        _write_request(request, data)
        started = monotonic()
        capture = self._invoke("fpga_root", "acquire", request, stop)
        if capture.get("cancelled") or stop.is_set():
            return None
        data.update(capture_directory=capture["directory"], run_id=capture["run_id"])
        _write_request(request, data)
        result = self._invoke("analysis_root", "analyze", request)
        if result.get("cancelled"):
            return None
        self.cycle_seconds = float(capture["cycle_seconds"])
        overhead = max(0., monotonic() - started - self.cycle_seconds*shots*max(1,len(values)))
        self.point_overhead = .65*self.point_overhead + .35*overhead
        return {**result, "source": capture["directory"]}



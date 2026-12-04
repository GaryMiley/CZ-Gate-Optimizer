"""Step the DG4000 PSK phase on the FPGA's NI counter edges."""

import ctypes as C
from decimal import Decimal
from threading import Event, Thread
from time import monotonic


class CountEdges:
    """Use the installed NI-DAQmx driver from the FPGA SDK's Python runtime."""

    def __init__(self, device):
        self.device = device
        self.task = C.c_void_p()
        try:
            self.driver = C.WinDLL("nicaiu.dll")
        except OSError as exc:
            raise RuntimeError("找不到 NI-DAQmx 驱动，无法使用 420 NI 触发步进") from exc
        handle, string, uint = C.c_void_p, C.c_char_p, C.c_uint32
        for name, args in {
            "GetExtendedErrorInfo": (string, uint),
            "GetSysDevNames": (string, uint),
            "GetDevIsSimulated": (string, C.POINTER(uint)),
            "CreateTask": (string, C.POINTER(handle)),
            "CreateCICountEdgesChan": (handle, string, string, C.c_int32, uint, C.c_int32),
            "SetCICountEdgesTerm": (handle, string, string),
            "StartTask": (handle,),
            "ReadCounterScalarU32": (handle, C.c_double, C.POINTER(uint), C.c_void_p),
            "ClearTask": (handle,),
        }.items():
            function = getattr(self.driver, "DAQmx" + name)
            function.argtypes, function.restype = args, C.c_int32

    def _call(self, name, *args):
        result = getattr(self.driver, "DAQmx" + name)(*args)
        if result < 0:
            detail = C.create_string_buffer(4096)
            self.driver.DAQmxGetExtendedErrorInfo(detail, len(detail))
            raise RuntimeError(f"NI {name} 失败（{result}）。{detail.value.decode('mbcs', errors='replace')}")
        return result

    def __enter__(self):
        size = self._call("GetSysDevNames", None, 0)
        devices = C.create_string_buffer(max(1, size))
        self._call("GetSysDevNames", devices, len(devices))
        available = []
        for name in devices.value.split(b","):
            if name := name.strip():
                simulated = C.c_uint32()
                self._call("GetDevIsSimulated", name, C.byref(simulated))
                if not simulated.value:
                    available.append(name)
        if self.device:
            available = [name for name in available if name.decode("ascii").casefold() == self.device.casefold()]
        if len(available) != 1:
            raise ValueError("请在基础设置填写 NI 计数设备名称，或确认只连接了一台 NI 设备")
        name = available[0]
        try:
            self._call("CreateTask", b"", C.byref(self.task))
            # 10280 = rising edge; 10128 = count up.
            self._call("CreateCICountEdgesChan", self.task, name + b"/ctr0", b"cz_edge", 10280, 0, 10128)
            self._call("SetCICountEdgesTerm", self.task, b"cz_edge", b"/" + name + b"/PFI0")
            self._call("StartTask", self.task)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        if self.task.value:
            self._call("ClearTask", self.task)

    def read(self):
        counts = C.c_uint32()
        self._call("ReadCounterScalarU32", self.task, .1, C.byref(counts), None)
        return counts.value


class PhaseStepper:
    def __init__(self, counter, instrument, channel, angles, shots, deadline):
        self.counter = counter
        self.instrument = instrument
        self.command = f":SOUR{channel}:MOD:PSK:PHAS"
        self.angles = angles
        self.expected = len(angles) * shots
        self.deadline = deadline
        self.received = self.applied = 0
        self.slowest = 0.0
        self.failure = None
        self.stop = Event()
        self.thread = Thread(target=self._step, name="420-PSK")

    def __enter__(self):
        self.last_poll = monotonic()
        if self.counter.read():
            raise RuntimeError("FPGA 开始前已收到 NI 触发，请检查 PFI0 信号")
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def _step(self):
        try:
            while not self.stop.wait(.003):
                now = monotonic()
                self.received = self.counter.read()
                if self.received == self.applied + 1 and self.received <= self.expected:
                    angle = self.angles[self.applied % len(self.angles)]
                    self.instrument.write(f"{self.command} {angle}")
                    if self.instrument.query("*OPC?").strip() != "1":
                        raise RuntimeError("420 相位命令未完成")
                    if Decimal(self.instrument.query(self.command + "?").strip()) != angle:
                        raise RuntimeError(f"420 相位读回与第 {self.received} 个触发的设定值 {angle}° 不一致")
                    elapsed = monotonic() - self.last_poll
                    self.slowest = max(self.slowest, elapsed)
                    if elapsed > self.deadline:
                        raise RuntimeError(f"第 {self.received} 个 NI 触发的相位更新晚于 420 门控允许时间")
                    self.applied += 1
                elif self.received != self.applied:
                    raise RuntimeError(f"NI 触发积压或超出点表，收到 {self.received}，已下发 {self.applied}")
                self.last_poll = now
        except Exception as exc:
            self.failure = exc

    def check(self):
        if self.failure is not None:
            raise self.failure

    def verify(self):
        self.stop.set()
        self.thread.join()
        self.check()
        self.received = self.counter.read()
        if self.received != self.expected or self.applied != self.expected:
            raise RuntimeError(f"NI 计划 {self.expected} 次触发，实收 {self.received}，已下发 {self.applied}")

    def summary(self):
        return {"expected": self.expected, "received": self.received, "applied": self.applied,
                "max_latency_ms": round(self.slowest * 1000, 3), "deadline_ms": round(self.deadline * 1000, 3)}

"""Cooperative idle-port handoff for a vendor GUI started with this launcher."""
import ctypes
from pathlib import Path
import sys
from ctypes import wintypes


def mutex_api():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    api.OpenMutexW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
    api.CreateMutexW.restype = api.OpenMutexW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    return api


class PortRequest:
    def __init__(self, port):
        self.name = "Local\\CZOptimizerRequest_" + port.strip().upper()
        self.api = mutex_api()
        self.handle = None

    def start(self):
        self.handle = self.api.CreateMutexW(None, False, self.name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:
            self.close()
            raise RuntimeError("另一个优化器正在使用此控制口")

    def active(self):
        handle = self.api.OpenMutexW(0x100000, False, self.name)
        if handle:
            self.api.CloseHandle(handle)
        return bool(handle)

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def launch(root, port):
    import os
    os.chdir(root)
    sys.path[:0] = [str(root / "tools"), str(root / "src")]
    from environment_check import configure_runtime
    configure_runtime()
    from fpga_python_control.gui import main_window
    from PyQt6.QtCore import QTimer

    class CooperativeWindow(main_window.MainWindow):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.request = PortRequest(port)
            self.yielded = False
            self.handoff_timer = QTimer(self)
            self.handoff_timer.timeout.connect(self.check_request)
            self.handoff_timer.start(300)

        def check_request(self):
            try:
                if self.yielded:
                    if not self.request.active():
                        self.yielded = False
                        self.setEnabled(True)
                        self.connect_hardware()
                    return
                if not self.request.active() or not self.service.connected:
                    return
                if (self.transport_mode.currentIndex() == 0 or self.serial_port.text().strip().upper() != port.upper()
                        or getattr(self, "_device_worker", None) or self.service.task_run_status.active
                        or self.service.operation_mode != "idle"):
                    return
                link = self.service.acquisition_link
                if (link and link.active) or self.service.query_status().state != 0:
                    return
                self.service.disconnect(safe=False)
                self.yielded = True
                self.setEnabled(False)
                self.statusBar().showMessage("控制串口已借给 CZ 优化器")
            except Exception as exc:
                self.handoff_timer.stop()
                self.setEnabled(True)
                self.statusBar().showMessage(f"自动交接已暂停：{exc}")

    main_window.MainWindow = CooperativeWindow
    return main_window.main()


if __name__ == "__main__":
    raise SystemExit(launch(Path(sys.argv[1]).resolve(), sys.argv[2]))

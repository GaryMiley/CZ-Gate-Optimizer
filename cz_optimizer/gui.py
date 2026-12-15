"""PySide6 desktop console for CZ gate optimization."""
from dataclasses import asdict
import json
from math import floor, isfinite
from pathlib import Path
import re
import sys
from threading import Event
from time import monotonic

from PySide6.QtCore import (QIODevice, QObject, QPointF, QRectF, QSaveFile, QStandardPaths,
                            QThread, QTimer, Qt, QUrl, Signal, Slot)
from PySide6.QtGui import QColor, QDesktopServices, QFont, QFontDatabase, QPainter, QPen, QPolygonF
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .archive import create_run_folder, latest_calibration
from .calibration import (CalibrationOptions, MODE190_STARTS, SimulatedCalibration, completed_steps,
                          estimate_seconds, scan_seconds, mode190_plan, resume_steps, run_calibration)
from .calibration_plot import MODE190_EXTRA_PLOT_PAGES, PLOT_PAGES
from .core import Point, ReferenceSettings, SimulationBackend

DATA_SETTINGS_FILENAME = "cz-optimizer-settings.json"


def read_settings_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_settings_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    writer = QSaveFile(str(path))
    if not writer.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(f"无法保存 {path}（{writer.errorString()}）")
    if writer.write(payload) != len(payload):
        writer.cancelWriting()
        raise OSError(f"无法写入 {path}（{writer.errorString()}）")
    if not writer.commit():
        raise OSError(f"无法保存 {path}（{writer.errorString()}）")


STYLE = """
QWidget { background:#161D28; color:#ECEFF4; font-size:14px; }
QFrame#nav, QFrame#panel, QListWidget#pages { background:#222B38; }
QFrame#panel { border:1px solid #45556A; border-radius:8px; }
QLabel, QWidget#row { background:transparent; }
QLabel#title { font-size:25px; font-weight:bold; }
QLabel#brand, QLabel#section { font-size:16px; font-weight:bold; }
QLabel#muted { color:#ADBBCD; }
QLabel#metric { color:#88C0D0; font-size:24px; font-weight:bold; }
QLabel#time { color:#88C0D0; font-size:17px; font-weight:bold; }
QLabel#warning { color:#EBCB8B; }
QLabel#runStatus { color:#EBCB8B; }
QLabel#runStatus[state="completed"] { color:#A3BE8C; }
QLabel#runStatus[state="manual_stop"] { color:#ADBBCD; }
QLabel#runStatus[state="fault"] { color:#F08C94; }
QLabel#stepState[state="completed"] { color:#A3BE8C; }
QLabel#stepState[state="running"] { color:#EBCB8B; }
QLabel#stepState[state="fault"] { color:#F08C94; }
QLabel#stepState, QLabel#stepTime { color:#ADBBCD; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background:#101820; border:1px solid #637791; border-radius:5px; padding:5px 8px;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPushButton:focus {
    border:1px solid #88C0D0;
}
QPushButton { background:#2E3B4B; color:#ECEFF4; border:1px solid #637791;
    border-radius:5px; padding:7px 12px; }
QPushButton:hover { background:#3A4A5D; }
QPushButton#step { padding:1px 0; font-size:17px; font-weight:bold; color:#ECEFF4; }
QPushButton#step:disabled { color:#8290A3; }
QPushButton#start { background:#88C0D0; color:#14212B; font-weight:bold; }
QPushButton#stop { background:#472831; color:#FFD0D4; border-color:#F08C94; }
QPushButton:disabled, QPushButton#start:disabled, QPushButton#stop:disabled { color:#AFBAC9; background:#273241; border-color:#45556A; }
QListWidget { outline:0; border:0; }
QListWidget::item { padding:11px 12px; margin-bottom:3px; border-radius:5px; }
QListWidget::item:selected { background:#354C5C; color:#E9F7FA; }
QScrollArea { border:none; }
QTabWidget#settingsTabs::pane { border:0; top:6px; }
QTabBar::tab { background:#222B38; color:#ADBBCD; border:1px solid #45556A;
    border-radius:5px; margin-right:6px; padding:8px 18px; }
QTabBar::tab:hover { background:#2E3B4B; color:#ECEFF4; }
QTabBar::tab:selected { background:#354C5C; color:#E9F7FA; border-color:#88C0D0; }
QHeaderView::section { color:#ECEFF4; background:#222B38; border:0;
    border-bottom:1px solid #45556A; padding:6px; }
QTableWidget { background:#161D28; alternate-background-color:#1D2633;
    border:1px solid #45556A; gridline-color:#324151; }
"""

HISTORICAL_CYCLE = 0.30830324
REFERENCE_RANGES = {
    "reference_pulse": (150, 350, 5, " ns"),
    "reference_frequency": (107, 113, .01, " MHz"),
    "reference_phase": (0, 180, 1, "°"),
    "reference_shots": (1, 100000, 1, " 次"),
}


def duration_text(seconds):
    if seconds is None:
        return "—"
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} 小时 {minutes} 分 {seconds} 秒"
    return f"{minutes} 分 {seconds} 秒" if minutes else f"{seconds} 秒"


def point_text(point):
    return f"{point.pulse_ns} ns  /  {point.frequency_step / 100:.2f} MHz  /  {point.phase_deg}°"


def rate_text(count):
    return "—" if count.rate is None else f"{count.rate:.2%}"


def describe_count(count, shots):
    text = f"{rate_text(count)}（{count.success}/{count.total}）"
    if count.rate is None:
        return text
    lower, upper = count.interval(shots)
    return text + f" · 约 95% 区间 {lower:.1%}–{upper:.1%}"


def label(text="", role="", wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    if role:
        widget.setObjectName(role)
    return widget


def panel(title=""):
    widget = QFrame()
    widget.setObjectName("panel")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(15, 12, 15, 12)
    layout.setSpacing(9)
    if title:
        layout.addWidget(label(title, "section"))
    return widget, layout


def row_container(*widgets):
    container = QWidget()
    container.setObjectName("row")
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return container


class ReloadChart(QWidget):
    def __init__(self):
        super().__init__()
        self.values = []
        self.setMinimumHeight(175)

    def clear(self):
        self.values.clear()
        self.update()

    def add(self, measurement):
        self.values.append((measurement.single.rate, measurement.pair.rate))
        del self.values[:-24]
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = QRectF(51, 17, max(10, self.width() - 71), max(10, self.height() - 47))
        painter.fillRect(self.rect(), QColor("#101820"))
        counts = [rate for rates in self.values for rate in rates if rate is not None]
        lower = max(0.0, min(.8, floor((min(counts) if counts else .8) * 10) / 10))
        upper = 1.0
        def at_rate(rate):
            return plot.bottom() - plot.height() * (rate - lower) / (upper - lower)
        for index in range(5):
            fraction = lower + (upper - lower) * index / 4
            y = at_rate(fraction)
            painter.setPen(QColor("#354453"))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor("#ADBBCD"))
            painter.drawText(QPointF(8, y + 4), f"{fraction:.0%}")
        if not self.values:
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "完成首个测量后显示回捕率")
            return
        for index, color in enumerate(("#88C0D0", "#EBCB8B")):
            span = QPolygonF()
            pen = QPen(QColor(color), 2)
            for number, rates in enumerate(self.values):
                rate = rates[index]
                if rate is None:
                    painter.setPen(pen)
                    painter.drawPolyline(span)
                    span.clear()
                    continue
                point = QPointF(plot.left() + plot.width() * number / max(1, len(self.values) - 1),
                                at_rate(rate))
                span.append(point)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(color))
                painter.drawEllipse(point, 3, 3)
            painter.setPen(pen)
            painter.drawPolyline(span)
        painter.setPen(QColor("#ADBBCD"))
        painter.drawText(QPointF(plot.left(), self.height() - 8), "近 24 个测量块")


class ExperimentWorker(QObject):
    scan_started = Signal()
    progress = Signal(object)
    ready = Signal(float, float)
    run_path = Signal(object)
    checkpoint = Signal(object)
    outcome = Signal(str, object)
    finished = Signal()

    def __init__(self, settings, configuration, output, stop, action, options=None, *, start_step=1,
                 previous=None, rerun_steps=()):
        super().__init__()
        self.settings, self.configuration = settings, configuration
        self.output, self.stop, self.action = output, stop, action
        self.options = options
        self.start_step, self.previous = start_step, previous
        self.rerun_steps = rerun_steps
        self.force_full = False

    @Slot()
    def execute(self):
        backend = None
        folder = None

        def connect_backend():
            nonlocal backend
            try:
                if self.configuration is None:
                    backend = SimulatedCalibration() if self.options else SimulationBackend()
                else:
                    from .hardware import HardwareBackend
                    workflow_steps = None
                    if self.options and self.options.arm_mode == 190 and self.action == "calibrate":
                        workflow_steps = {number for number, saved in mode190_plan(
                            self.previous, self.start_step, self.rerun_steps) if saved is None}
                    backend = HardwareBackend(self.configuration, calibration=self.options, run_folder=folder,
                                              diagnostic_only=self.action == "check", workflow_steps=workflow_steps)
            except Exception as exc:
                if folder is not None:
                    try:
                        (folder / "run-error.txt").write_text(str(exc) or type(exc).__name__, encoding="utf-8")
                    except OSError:
                        pass
                raise
            self.ready.emit(backend.cycle_seconds, backend.point_overhead)
            return backend

        try:
            if self.options is not None:
                folder = create_run_folder(self.output)
                self.run_path.emit(folder)
                if self.action == "check":
                    from .mode190 import check_readout
                    point = self.settings.point
                    result = check_readout(self.options, connect_backend(), point.frequency_step,
                                           point.phase_deg, folder, self.stop)
                else:
                    result = run_calibration(self.options, connect_backend, folder, self.stop, self.progress.emit,
                                             checkpoint=self.checkpoint.emit, start_step=self.start_step,
                                             previous=self.previous, rerun_steps=self.rerun_steps,
                                             force_full=self.force_full, on_scan=self.scan_started.emit,
                                             mode="hardware" if self.configuration else "simulation")
            else:
                result = connect_backend().measure(self.settings.point, self.settings.shots, self.stop)
            self.outcome.emit(self.action, result)
        except Exception as exc:
            if self.action == "check":
                self.outcome.emit("check", {"groups": 0, "output": str(folder) if folder else None,
                                            "diagnostics": [str(exc) or type(exc).__name__]})
            else:
                self.outcome.emit("error", str(exc) or type(exc).__name__)
        finally:
            try:
                if backend is not None and callable(getattr(backend, "close", None)):
                    backend.close()
            except Exception as exc:
                self.outcome.emit("error", f"设备收尾失败：{exc}")
            finally:
                self.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self, config_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("CZ 门优化 · 0.7.1")
        self.resize(1190, 765)
        self.setMinimumSize(895, 620)
        self.setStyleSheet(STYLE)
        local = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
        documents = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation))
        self.settings_location = local / "last-data-folder.json" if config_path is None else None
        if config_path is None:
            portable = Path(sys.executable).parent / "settings.json"
            config_path = portable if getattr(sys, "frozen", False) and portable.is_file() else local / "settings.json"
        self.config_path = config_path
        self.default_output = documents / "CZ 门优化"
        self.fields, self.hardware_fields = {}, {}
        self.loaded = self.read_settings()
        self.cycle_seconds, self.point_overhead = .325, 9.45
        self.thread = self.worker = self.stop_event = None
        self.close_pending = False
        self.active_settings = self.active_output = None
        self.active_options = self.last_estimated_total = None
        self.active_start_step = 1
        self.active_rerun_steps = ()
        self.previous_calibration = None
        self.step_clock = None
        self.plot_pages = PLOT_PAGES
        self.follow_characterization_plots = False
        self.estimate_sample = None
        self.estimate_timer = QTimer(self)
        self.estimate_timer.setInterval(1000)
        self.estimate_timer.timeout.connect(self.refresh_remaining)

        content = QWidget()
        shell = QHBoxLayout(content)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.setCentralWidget(content)
        rail = QFrame()
        rail.setObjectName("nav")
        rail.setFixedWidth(150)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(12, 22, 12, 13)
        rail_layout.addWidget(label("CZ 门优化", "brand"))
        self.menu = QListWidget()
        self.menu.setObjectName("pages")
        self.menu.setAccessibleName("页面导航")
        self.menu.addItems(["实验运行", "实验设置", "本次记录"])
        rail_layout.addSpacing(16)
        rail_layout.addWidget(self.menu, 1)
        self.mode_nav = label("", "warning", True)
        rail_layout.addWidget(self.mode_nav)
        shell.addWidget(rail)

        self.pages = QStackedWidget()
        shell.addWidget(self.pages, 1)
        self.run_page = self.make_run_page()
        self.settings_page = self.make_settings_page()
        self.records_page = self.make_records_page()
        for page in (self.run_page, self.settings_page, self.records_page):
            if page is self.settings_page:
                self.pages.addWidget(page)
                continue
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
        self.menu.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.menu.setCurrentRow(0)
        for field in self.fields.values():
            field.valueChanged.connect(self.update_estimates)
        for field, _ in self.calibration_fields.values():
            field.valueChanged.connect(self.update_estimates)
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.arm_mode_picker.currentIndexChanged.connect(self.arm_mode_changed)
        self.hardware_fields["output"].textChanged.connect(self.refresh_resume)
        for k in ("labsuite","project","variables","excitation_sequence","lab_devices"):
            self.hardware_fields[k].editingFinished.connect(self.refresh_resume)
        self.external_frequency_sweep.toggled.connect(self.update_estimates)
        self.ni_phase_sweep.toggled.connect(self.update_estimates)
        self.force_full.toggled.connect(self.update_estimates)
        self.mode_changed()
        self.arm_mode_changed()

    def page(self, title, description=""):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(20, 19, 20, 18)
        layout.setSpacing(13)
        layout.addWidget(label(title, "title"))
        if description:
            layout.addWidget(label(description, "muted", True))
        return widget, layout

    def numeric(self, name):
        minimum, maximum, step, suffix = REFERENCE_RANGES[name]
        frequency = name == "reference_frequency"
        box = QDoubleSpinBox() if frequency else QSpinBox()
        if frequency:
            box.setDecimals(2)
        box.setRange(minimum, maximum)
        box.setSingleStep(step)
        box.setSuffix(suffix)
        box.setKeyboardTracking(False)
        settings = ReferenceSettings()
        defaults = {
            "reference_pulse": settings.point.pulse_ns,
            "reference_frequency": settings.point.frequency_step,
            "reference_phase": settings.point.phase_deg,
            "reference_shots": settings.shots,
        }
        default = defaults[name]
        value = self.loaded.get("reference", {}).get(name, default)
        if type(value) not in (int, float) or not isfinite(value):
            value = default
        box.setValue(value/100 if frequency else round(value))
        self.fields[name] = box
        return box

    def stepper(self, caption, box):
        box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        down, up = QPushButton("−"), QPushButton("+")
        for button, action in ((down, "减少"), (up, "增加")):
            button.setObjectName("step")
            button.setAccessibleName(f"{action}{caption}")
            button.setToolTip(f"{action}{caption}")
            button.setFixedSize(28, 31)
            button.setAutoRepeat(True)
        down.clicked.connect(box.stepDown)
        up.clicked.connect(box.stepUp)

        def reflect_limits(value):
            down.setEnabled(value > box.minimum())
            up.setEnabled(value < box.maximum())

        box.valueChanged.connect(reflect_limits)
        reflect_limits(box.value())
        widget = row_container(down, box, up)
        layout = widget.layout()
        layout.setSpacing(4)
        layout.setStretch(1, 1)
        return widget

    def make_run_page(self):
        page, layout = self.page("实验运行")
        self.run_status = label("", "runStatus", True)
        layout.addWidget(self.run_status)
        columns = QHBoxLayout()
        columns.setSpacing(12)
        left, controls = panel("本次运行")
        controls.setSpacing(5)
        left.setMinimumWidth(332)
        left.setMaximumWidth(390)
        self.active_point = label("等待开始", wrap=True)
        self.range_summary = label("", "muted", True)
        controls.addWidget(self.active_point)
        controls.addWidget(self.range_summary)
        controls.addSpacing(5)
        self.arm_summary = label("", "muted", True)
        controls.addWidget(self.arm_summary)
        stages = QGridLayout()
        stages.setHorizontalSpacing(12)
        stages.setVerticalSpacing(3)
        stages.setColumnStretch(0, 1)
        self.stage_states, self.stage_times = [], []
        for index, (name, _) in enumerate(PLOT_PAGES, 1):
            row = index-1 if index < 5 else 8
            caption = label(f"{index}  {name}")
            if index == 1:
                self.stage_captions = []
            self.stage_captions.append(caption)
            stages.addWidget(caption, row, 0)
            state, elapsed = label("待运行", "stepState"), label("—", "stepTime")
            elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            stages.addWidget(state, row, 1)
            stages.addWidget(elapsed, row, 2)
            self.stage_states.append(state)
            self.stage_times.append(elapsed)
        self.workflow_rows = {}
        for row, number, title in (
            (4, 4, "内态读出校准"), (5, 9, "双 CZ 回波"), (6, 10, "贝叶斯优化"),
            (7, 11, "回波相位诊断"), (9, 13, "全局 Bell"), (10, 14, "五层 RB"), (11, 15, "归档"),
        ):
            widgets = label(f"{number}  {title}"), label("待运行", "stepState"), label("—", "stepTime")
            widgets[2].setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            for column, widget in enumerate(widgets):
                stages.addWidget(widget, row, column)
            self.workflow_rows[number] = widgets
        controls.addLayout(stages)
        self.time_basis = label("", "muted", True)
        self.message = label("", "muted", True)
        controls.addWidget(self.time_basis)
        controls.addWidget(self.message)
        controls.addStretch(1)
        self.start_step_picker = QComboBox()
        self.start_step_picker.setAccessibleName("校准起点")
        self.start_step_picker.addItem("第 1 步 · 从头开始", 1)
        self.start_step_picker.currentIndexChanged.connect(self.start_step_changed)
        self.resume_hint = label("", "muted", True)
        controls.addWidget(row_container(label("校准起点"), self.start_step_picker))
        self.rerun_steps_edit = QLineEdit()
        self.rerun_steps_edit.setAccessibleName("仅重做步骤")
        self.rerun_steps_edit.setPlaceholderText("例如 5,6,10")
        self.rerun_steps_edit.setToolTip("填写后按流程顺序重测指定步骤，其余沿用最近一次归档")
        self.rerun_steps_row = row_container(label("仅重做步骤"), self.rerun_steps_edit)
        controls.addWidget(self.rerun_steps_row)
        self.rerun_steps_edit.textChanged.connect(lambda: self.start_step_changed())
        self.force_full = QCheckBox("强制全范围搜索（仅下次第 5 步）")
        controls.addWidget(self.force_full)
        controls.addWidget(self.resume_hint)
        self.start_button = QPushButton("开始实验")
        self.start_button.setObjectName("start")
        self.start_button.clicked.connect(lambda: self.start("calibrate"))
        self.count_check_button = QPushButton("第 3 步 检查计数")
        self.count_check_button.clicked.connect(lambda: self.start("check"))
        self.stop_button = QPushButton("手动停止")
        self.stop_button.setObjectName("stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.request_stop)
        controls.addWidget(row_container(self.start_button, self.stop_button))
        controls.addWidget(self.count_check_button)
        columns.addWidget(left)

        right = QVBoxLayout()
        right.setSpacing(12)
        stats = QHBoxLayout()
        pair_card, pair_layout = panel("双原子存活")
        single_card, single_layout = panel("单原子 reload")
        self.kpi_pair, self.kpi_single = label("—", "metric"), label("—", "metric")
        pair_layout.addWidget(self.kpi_pair)
        single_layout.addWidget(self.kpi_single)
        pair_layout.addStretch(1)
        single_layout.addStretch(1)
        stats.addWidget(single_card, 2)
        stats.addWidget(pair_card, 2)
        clock_card, clock_layout = panel()
        self.remaining, self.total = label("—", "time"), label("—", "time")
        clock_layout.addWidget(label("预计还需", "muted"))
        clock_layout.addWidget(self.remaining)
        clock_layout.addWidget(label("预计总用时", "muted"))
        clock_layout.addWidget(self.total)
        stats.addWidget(clock_card, 3)
        right.addLayout(stats)
        chart_box, chart_body = panel()
        self.plot_caption = label("", "section")
        self.plot_prev = QPushButton("‹")
        self.plot_next = QPushButton("›")
        self.plot_prev.setAccessibleName("上一幅测量图")
        self.plot_next.setAccessibleName("下一幅测量图")
        self.plot_prev.setToolTip("上一幅测量图")
        self.plot_next.setToolTip("下一幅测量图")
        self.plot_prev.clicked.connect(lambda: self.navigate_plot(-1))
        self.plot_next.clicked.connect(lambda: self.navigate_plot(1))
        self.plot_nav = row_container(self.plot_prev, self.plot_next)
        chart_header = QHBoxLayout()
        chart_header.addWidget(self.plot_caption)
        chart_header.addStretch()
        chart_header.addWidget(self.plot_nav)
        chart_body.addLayout(chart_header)
        self.chart_views = QStackedWidget()
        self.chart_views.setMinimumHeight(180)
        self.chart = ReloadChart()
        self.plot_blank = QWidget()
        self.plot = QSvgWidget()
        self.plot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        for view in (self.plot_blank, self.plot, self.chart):
            self.chart_views.addWidget(view)
        chart_body.addWidget(self.chart_views, 1)
        self.plot_index = 0
        self.plot_file = None
        self.show_plot_page(0)
        right.addWidget(chart_box, 1)
        result_box, result_body = panel()
        self.result_title = label("运行结果", "section")
        self.result_params = label("完成测量后显示结果", wrap=True)
        self.result_details = label("", "muted", True)
        for item in (self.result_title, self.result_params, self.result_details):
            result_body.addWidget(item)
        self.result_details.hide()
        result_scroll = QScrollArea()
        result_scroll.setWidgetResizable(True)
        result_scroll.setWidget(result_box)
        result_scroll.setFixedHeight(180)
        right.addWidget(result_scroll)
        columns.addLayout(right, 1)
        layout.addLayout(columns, 1)
        return page

    def add_numeric_rows(self, form, items):
        for name, caption in items:
            widget = self.numeric(name)
            widget.setAccessibleName(caption)
            form.addRow(caption, self.stepper(caption, widget))

    def add_calibration_settings(self, layout, saved):
        defaults = CalibrationOptions(arm_mode=self.arm_mode_picker.currentData())

        def editor(key, title, suffix, limits, *, scale=1, digits=0, step=1):
            box = QDoubleSpinBox() if digits else QSpinBox()
            if digits:
                box.setDecimals(digits)
            box.setRange(*limits)
            box.setSingleStep(step)
            box.setSuffix(suffix)
            box.setKeyboardTracking(False)
            default = getattr(defaults, key, 80)
            value = saved.get(key, default)
            if type(value) not in (float, int) or not isfinite(value):
                value = default
            box.setValue(value / scale if digits else int(value))
            box.setAccessibleName(title)
            self.calibration_fields[key] = box, scale
            field = QWidget()
            column = QVBoxLayout(field)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(4)
            caption = label(title)
            caption.setBuddy(box)
            column.addWidget(caption)
            column.addWidget(box)
            return field

        def group(title, rows):
            section, body = panel(title)
            grid = QGridLayout()
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(8)
            width = max(map(len, rows))
            for column in range(width):
                grid.setColumnStretch(column, 1)
            for row, cells in enumerate(rows):
                for column, cell in enumerate(cells):
                    grid.addWidget(cell, row, column, 1, width if len(cells) == 1 else 1)
            body.addLayout(grid)
            layout.addWidget(section)
            return section

        shots = (3, 1000)
        frequency = dict(scale=100, digits=2, step=.01)
        excitation_box, body = panel("共振与 Rabi 时序")
        timing_form = QFormLayout()
        timing_form.setContentsMargins(0, 0, 0, 0)
        self.hardware_field(timing_form, "excitation_sequence", "激发时序 .fseq", picker="sequence")
        self.hardware_fields["excitation_sequence"].setPlaceholderText("内置 MODE 190 五空窗时序")
        body.addLayout(timing_form)
        layout.addWidget(excitation_box)
        pulse = editor("resonance_pulse_ns", "420 激发脉宽", " ns", (0, 5000), step=5)
        self.calibration_fields["resonance_pulse_ns"][0].setSpecialValueText("跟随共享变量表")
        self.scan_time = label("", "muted", True)
        self.auto_scan = group("5 · 自动寻找 1013 右谷", [
            (editor("full_step", "粗扫步长", " MHz", (.01, 1), **frequency),
             editor("full_shots", "粗扫每点轮数", " 轮", shots), pulse),
            (editor("fine_step", "精扫步长", " MHz", (.01, .5), **frequency),
             editor("fine_shots", "精扫每点轮数", " 轮", shots),
             editor("fine_half", "精扫半宽", " MHz", (.1, 10), **frequency)),
            (self.scan_time,),
        ])
        self.legacy_scan = group("1 · MODE 999 共振", [
            (editor("resonance_start", "起始频率", " MHz", (100, 120), **frequency),
             editor("resonance_stop", "终止频率", " MHz", (100, 120), **frequency),
             editor("resonance_step", "频率步长", " MHz", (.01, 10), **frequency)),
            (editor("resonance_coarse_shots", "粗扫轮数", " 轮", shots),
             editor("resonance_fine_shots", "细扫轮数", " 轮", shots),
             editor("pulse999", "420 脉宽，0 跟随表", " ns", (0, 5000), step=5))
        ])
        group("6 · 集体 Rabi", [
            (editor("rabi_points", "脉宽点数", " 点", (10, 200)),
             editor("rabi_step", "脉宽步长", " ns", (5, 1000), step=5),
             editor("rabi_shots", "每点轮数", " 轮", shots)),
        ])
        self.psk_repeat_field = editor("psk_repeats", "每轮连续 PSK 次数", " 次", (1, 9))
        self.calibration_fields["psk_repeats"][0].setToolTip(
            "MODE 190 下，本轮固定频率和相位，只在全部 PSK 完成后读出。第 7 步筛选采用回捕率下限的 N 次方。"
        )
        group("7 · 频率与相位", [
            (editor("phase_frequency_start", "频率起点（相对 f₁）", " MHz", (-3, 3), **frequency),
             editor("phase_frequency_step", "频率步长", " MHz", (-3, 3), **frequency),
             editor("phase_frequency_points", "频率点数", " 点", (1, 601))),
            (editor("phase_start", "PSK 相位起点", "°", (0, 180)),
             editor("phase_step", "PSK 相位步长", "°", (-180, 180)),
             editor("phase_points", "PSK 相位点数", " 点", (2, 181))),
            (editor("phase_scan_shots", "每个频率与相位的采集组数", " 组", (1, 100000)),
             self.psk_repeat_field),
        ])
        group("8 · 脉宽复核", [
            (editor("width_shots", "脉宽精扫每点轮数", " 轮", shots),
             editor("width_verify_shots", "双脉冲复核每相位轮数", " 轮", shots),
             editor("pair_floor", "双脉冲回捕率下限", "%", (.1, 100), scale=.01, digits=1, step=.1)),
        ])
        group("4 · 内态读出校准（第 8 步后）", [
            (editor("readout_shots", "每种已知态装载次数", " 轮", shots),
             editor("readout_pi_ns", "已标定全局 X(π) 时长", " ns", (5, 1000000), step=5)),
        ])
        self.echo_settings = group("9 · 双 CZ 回波　1、2、3、4、5 块", [
            (editor("echo_shots", "回波与搜索每条线路", " 轮", shots),),
        ])
        self.bo_settings = group("10 · 贝叶斯优化　搜索 1、3、5 块，复测 1–5 块", [
            (editor("bo_freq", "频率半宽", " MHz", (.01, .3), **frequency),
             editor("bo_phase", "相位半宽", "°", (5, 30), step=5),
             editor("bo_width", "单段脉宽半宽", " ns", (5, 30), step=5)),
            (editor("bo_initial", "初始点数（含 A）", " 点", (2, 32)),
             editor("bo_steps", "模型建议点数", " 点", (1, 64)),
             editor("verify_shots", "交错复测每条线路", " 轮", shots)),
            (editor("bo_extensions", "最多扩边次数", " 次", (0, 4)),
             editor("bo_extra", "每次扩边新增", " 点", (1, 20))),
        ])
        self.echo_phase_settings = group("11 · 回波相位诊断", [
            (editor("echo_phase_blocks", "回波块数", " 块", (1, 10)),
             editor("echo_phase_shots", "每条分析线路装载次数", " 轮", shots)),
        ])
        group("12 · 全局 Z 补偿（必做）", [
            (editor("z_coarse_shots", "粗扫每点轮数", " 轮", shots),
             editor("z_fine_shots", "细扫每点轮数", " 轮", shots),
             editor("z_control_shots", "无 CZ 对照轮数", " 轮", shots)),
        ])
        self.bell_settings = group("13 · 全局 Bell", [
            (editor("bell_population_shots", "布居采集轮数", " 轮", shots),
             editor("bell_z_quarter_ns", "分析 Z(π/2) 时长", " ns", (5, 1000000), step=5)),
            (editor("bell_phase_start", "分析相位起点", "°", (0, 360)),
             editor("bell_phase_step", "相位步长", "°", (1, 90)),
             editor("bell_phase_points", "相位点数", " 点", (5, 181))),
            (editor("bell_phase_shots", "各相位采集轮数", " 轮", shots),),
        ])
        from .rb import MAX_START, SEED_STRIDE
        self.rb_policy = QComboBox()
        self.rb_policy.setAccessibleName("RB 线路选择")
        self.rb_policy.addItem("独立验收 · 自动避开历史种子", True)
        self.rb_policy.addItem("A/B 对照 · 固定种子", False)
        self.rb_policy.setCurrentIndex(1 if saved.get("rb_independent") is False else 0)
        self.rb_import = QPushButton("读取 A 组种子")
        self.rb_import.clicked.connect(self.import_rb_seeds)
        self.rb_hint = label("", "muted", True)
        self.rb_policy.currentIndexChanged.connect(self.update_rb_hint)
        self.update_rb_hint()
        self.rb_settings = group("14 · 全局 RB　随机 1–5 层，含零门基线", [
            (editor("rb_seeds", "每层线路数", " 条", (1, 99)),
             editor("rb_shots", "每条线路装载次数", " 轮", shots),
             editor("rb_seed", "随机种子起点", "", (0, MAX_START), step=SEED_STRIDE)),
            (row_container(self.rb_policy, self.rb_import),),
            (self.rb_hint,),
        ])
        group("共享校准参数", [
            (editor("detuning_coefficient", "失谐经验系数", "", (.000001, 10), digits=6, step=.000001),),
        ])

    def update_rb_hint(self):
        if self.rb_policy.currentData():
            self.rb_hint.setText("检查数据目录中的 RB 线路表。有重叠时起点加 1000，直到整批无重复。")
        else:
            self.rb_hint.setText("固定模式会复用相同起点和每层线路数。根据结果调参后，请切回独立验收。")

    def import_rb_seeds(self):
        from .rb import paired_settings
        file, _ = QFileDialog.getOpenFileName(self, "选择 A 组的 rb-circuits.json",
                                               self.hardware_fields["output"].text(), "RB 线路表 (rb-circuits.json)")
        if not file:
            return
        try:
            start, count = paired_settings(Path(file))
        except ValueError as exc:
            QMessageBox.warning(self, "检查 RB 线路表", str(exc))
            return
        self.rb_policy.setCurrentIndex(1)
        self.calibration_fields["rb_seed"][0].setValue(start)
        self.calibration_fields["rb_seeds"][0].setValue(count)
        self.rb_hint.setText(f"已载入 A 组种子 {start}，每层 {count} 条。装载次数和门参数保持当前设置。")

    def browse(self, edit, kind):
        start = edit.text().strip()
        if kind == "lab_devices" and start:
            start = str(self.config_path.parent / start)
        if kind == "directory":
            candidate = QFileDialog.getExistingDirectory(self, "选择目录", start)
        else:
            filters = {
                "labsuite": "LabSuite 接入文件 (*.json)",
                "project": "FPGA 工程 (*.json);;所有文件 (*)",
                "sequence": "门时序 (*.fseq);;所有文件 (*)",
                "variables": "共享变量 (*.json);;所有文件 (*)",
                "lab_devices": "Lab Control Center 配置 (*.json);;所有文件 (*)",
            }
            candidate, _ = QFileDialog.getOpenFileName(self, "选择文件", start, filters[kind])
        if candidate:
            edit.setText(candidate)

    def hardware_field(self, form, key, title, *, default="", picker="", hint=""):
        edit = QLineEdit(str(self.loaded.get("hardware", {}).get(key, default)))
        edit.setAccessibleName(title)
        edit.setToolTip(hint)
        if picker:
            browse = QPushButton("浏览…")
            browse.clicked.connect(lambda: self.browse(edit, picker))
            form.addRow(title, row_container(edit, browse))
        else:
            form.addRow(title, edit)
        self.hardware_fields[key] = edit

    def make_settings_page(self):
        page, page_layout = self.page("实验设置")
        header = QHBoxLayout()
        header.addWidget(page_layout.takeAt(0).widget())
        header.addStretch()
        self.settings_message = label("", "muted", True)
        header.addWidget(self.settings_message)
        self.single_button = QPushButton("用参考点试测")
        self.single_button.clicked.connect(lambda: self.start("single"))
        header.addWidget(self.single_button)
        self.single_button.hide()
        self.save_button = QPushButton("保存设置")
        self.save_button.clicked.connect(self.save_on_request)
        header.addWidget(self.save_button)
        page_layout.addLayout(header)
        page_layout.addWidget(label("开始前加载 ARM 模板，并选用当天的共享变量表。", "muted", True))
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setObjectName("settingsTabs")
        self.settings_tabs.setAccessibleName("设置分类")
        page_layout.addWidget(self.settings_tabs, 1)
        mode_box, body = panel("运行方式")
        self.mode = QComboBox()
        self.mode.addItem("模拟（不会连接设备）", "simulation")
        self.mode.addItem("连接实际实验设备", "hardware")
        self.mode.setCurrentIndex(1 if self.loaded.get("mode", "hardware") == "hardware" else 0)
        body.addWidget(self.mode)
        basic_box, basic = panel()
        common_box, common = panel("常用设置")
        basic.addWidget(mode_box)

        self.calibration_fields = {}
        basic_form = QFormLayout()
        basic.addLayout(basic_form)
        saved = self.loaded.get("calibration", {})
        saved = dict(saved) if isinstance(saved, dict) else {}
        default_mode = 999 if self.loaded.get("mode") == "simulation" else 190
        arm_mode = saved.get("arm_mode", default_mode)
        self.arm_mode_picker = QComboBox()
        self.arm_mode_picker.addItem("MODE 190 · 重排＋五次短窗", 190)
        self.arm_mode_picker.addItem("MODE 999 · 三次外态", 999)
        self.arm_mode_picker.setCurrentIndex(1 if arm_mode == 999 else 0)
        basic_form.addRow("ARM 模式", self.arm_mode_picker)
        if arm_mode == 999:
            saved.setdefault("pulse999", saved.get("resonance_pulse_ns", 80))
        if "bo_initial" not in saved and arm_mode == 190:
            for k in ("resonance_step", "resonance_start", "resonance_stop"):
                saved.pop(k, None)
            if (saved.get("phase_frequency_start", 5), saved.get("phase_frequency_step", 5),
                    saved.get("phase_frequency_points", 6)) == (5, 5, 6):
                saved.update(phase_frequency_start=15, phase_frequency_points=3)
        self.external_frequency_sweep = QCheckBox("1013 外触发扫频（已核对首点和回绕）")
        self.external_frequency_sweep.setChecked(saved.get("external_frequency_sweep", False) is True)
        basic_form.addRow(self.external_frequency_sweep)
        self.ni_phase_sweep = QCheckBox("420 PSK 用 NI 触发步进")
        self.ni_phase_sweep.setChecked(saved.get("ni_phase_sweep", True) is True)
        basic_form.addRow(self.ni_phase_sweep)
        self.add_calibration_settings(common, saved)
        self.auto_basic = QWidget()
        form = QFormLayout(self.auto_basic)
        cutoff = QDoubleSpinBox()
        cutoff.setRange(.1, 99.9)
        cutoff.setSuffix("%")
        cutoff.setValue(saved.get("valley_threshold", .30)*100)
        hours = QSpinBox()
        hours.setRange(1, 720)
        hours.setValue(saved.get("history_hours", 24))
        hours.setSuffix(" 小时")
        self.calibration_fields.update(valley_threshold=(cutoff, .01), history_hours=(hours, 1))
        form.addRow("共振谷 P00 判定阈值", cutoff)
        form.addRow("共振中心有效期", hours)
        basic.addWidget(self.auto_basic)

        reference_box, reference_body = panel("参考点参数")
        reference_form = QFormLayout()
        self.add_numeric_rows(reference_form, [
            ("reference_pulse", "每段 420 脉宽"), ("reference_frequency", "1013 频率"),
            ("reference_phase", "420 PSK 相位"), ("reference_shots", "参考点采样次数"),
        ])
        reference_body.addLayout(reference_form)
        connections, body = panel("软件路径与设备连接")
        suite_form = QFormLayout()
        self.hardware_field(suite_form, "labsuite", "LabSuite 接入文件", picker="labsuite")
        suite = self.hardware_fields["labsuite"]
        suite.setPlaceholderText("留空使用旧便携版 · 选择 CZ 接入 JSON 启用 1.3.1 / 1.3.3 试用版")
        body.addLayout(suite_form)
        status = label("", "muted", True)
        body.addWidget(status)
        form = QFormLayout()
        for key, title in (
            ("fpga_root", "FPGA 控制软件目录"), ("capture_root", "串口采集软件目录"),
            ("analysis_root", "数据分析软件目录"),
        ):
            self.hardware_field(form, key, title, picker="directory")
        for key, title in (("project", "FPGA 板卡工程"), ("variables", "共享变量表")):
            self.hardware_field(form, key, title, picker=key)
        self.hardware_field(form, "fpga_port", "FPGA 控制 COM 口")
        self.hardware_field(form, "counter_port", "计数器 COM 口")
        self.hardware_field(form, "output", "实验数据保存目录", default=str(self.default_output), picker="directory")
        body.addLayout(form)
        basic.addWidget(connections)
        launcher = QPushButton("启动支持空闲串口交接的 FPGA 界面")
        launcher.clicked.connect(self.launch_fpga)
        basic.addWidget(launcher)
        connection_form = form
        def update_backend(*_):
            linked = bool(suite.text().strip())
            status.setText("LabSuite 试用 · 平台接管两串口，先做第 3 步检查计数" if linked else
                           "旧便携版 · 使用三个独立软件和 COM 口")
            for k in ("fpga_root", "capture_root", "analysis_root", "fpga_port", "counter_port"):
                field = self.hardware_fields[k]
                connection_form.setRowVisible(field.parentWidget() if k.endswith("_root") else field, not linked)
            launcher.setVisible(not linked)
        suite.textChanged.connect(update_backend)
        update_backend()

        instruments, body = panel("420 相位与 1013 频率")
        form = QFormLayout()
        self.hardware_field(form, "lab_devices", "Lab Control Center 设备配置", picker="lab_devices",
                            hint="选择 Lab Control Center 的 devices.json 或从首页导出的配置 JSON。")
        self.hardware_field(form, "frequency_device", "1013 设备名称", default="1013")
        self.hardware_field(form, "phase_device", "420 设备名称", default="420")
        self.hardware_field(form, "ni_device", "NI 计数设备（只有一台时可留空）")
        channel = QSpinBox()
        channel.setRange(0, 2)
        channel.setPrefix("CH")
        channel.setSpecialValueText("请选择通道")
        saved_channel = self.loaded.get("hardware", {}).get("phase_channel", 0)
        channel.setValue(saved_channel if type(saved_channel) is int else 0)
        self.hardware_fields["phase_channel"] = channel
        form.addRow("PSK 相位通道", self.stepper("PSK 相位通道", channel))
        self.hardware_field(form, "instrument_command", "自定义仪器命令（可选）",
                            hint='使用现有连接器时填写 JSON 参数数组，例如 ["C:/设备软件/连接器.exe"]。')
        body.addLayout(form)
        body.addWidget(label("标准配置用设备中心的 JSON 连接两台仪器，频率和相位会分别写入并读回。", "muted", True))
        basic.addWidget(instruments)

        readout, body = panel("光子计数读出")
        form = QFormLayout()
        self.hardware_field(form, "channels", "计数通道列", default="0,1,5,6,10,11,15,20",
                            hint="从 0 开始的列索引，使用英文逗号。")
        self.hardware_field(form, "pairs", "双原子通道配对", default="0,1;5,6;10,11",
                            hint="每组两个列索引，组与组之间使用英文分号。")
        self.hardware_field(form, "singles", "单原子通道", default="15,20")
        self.manual_calibration_cutoffs = QLineEdit(
            ",".join(map(str, saved.get("manual_thresholds", ())))
            if isinstance(saved.get("manual_thresholds"), (list, tuple)) else ""
        )
        self.manual_calibration_cutoffs.setPlaceholderText("按 00–23 输入 24 个固定计数阈值")
        self.manual_calibration_cutoffs.setAccessibleName("固定计数阈值")
        form.addRow("固定计数阈值", self.manual_calibration_cutoffs)
        body.addLayout(form)
        body.addWidget(label("MODE 190 用第 2 行确认装载、第 8 行统计回捕。内态阈值由第 4 步单独校准。", "muted", True))
        common.addWidget(readout)

        reference_readout, readout_body = panel("试测时序与读出")
        manual = QFormLayout()
        readout_body.addLayout(manual)
        self.hardware_field(manual, "sequence", "门时序 .fseq", picker="sequence")
        self.hardware_field(manual, "loading_readouts", "装载与末次读出行", default="1,-1",
                            hint="每次实验内从 0 开始的行索引，-1 表示最后一行。")
        self.hardware_field(manual, "thresholds", "手动计数阈值",
                            hint='请输入本轮确认的 JSON，例如 {"0:1":12}。')
        summary = label("", "muted", True)
        def refresh_summary(raw):
            try:
                entries = json.loads(raw or "{}")
                summary.setText(f"当前固定阈值共 {len(entries)} 项（通道 × 读出行）")
            except (ValueError, TypeError):
                summary.setText("固定阈值格式待核对")
        self.hardware_fields["thresholds"].textChanged.connect(refresh_summary)
        refresh_summary(self.hardware_fields["thresholds"].text())
        readout_body.addWidget(summary)
        rows = QSpinBox()
        rows.setRange(3, 128)
        saved_rows = self.loaded.get("hardware", {}).get("rows_per_cycle", 8)
        rows.setValue(saved_rows if type(saved_rows) is int else 3)
        self.hardware_fields["rows_per_cycle"] = rows
        manual.addRow("每次实验读出行数", self.stepper("每次实验读出行数", rows))
        reference_body.addWidget(reference_readout)
        for name, panel_widget in (
            ("实验设置", common_box), ("基础设置", basic_box), ("参考点测试", reference_box),
        ):
            section = QWidget()
            layout = QVBoxLayout(section)
            layout.setContentsMargins(0, 0, 0, 6)
            layout.addWidget(panel_widget)
            layout.addStretch()
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(section)
            self.settings_tabs.addTab(scroll, name)
        reference_tab = self.settings_tabs.count() - 1
        self.settings_tabs.currentChanged.connect(
            lambda index: self.single_button.setVisible(index == reference_tab))
        return page

    def make_records_page(self):
        page, layout = self.page("本次记录", "测量按完成顺序显示，完整数据保存在运行目录。")
        self.records = QTableWidget(0, 6)
        self.records.setHorizontalHeaderLabels(["阶段", "参数", "采样次数", "双原子存活", "单原子 reload", "数据来源"])
        self.records.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.records.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.records.setAlternatingRowColors(True)
        self.records.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.records.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.records, 1)
        self.open_output = QPushButton("打开运行目录")
        self.open_output.clicked.connect(self.open_run_folder)
        self.open_output.setEnabled(False)
        layout.addWidget(self.open_output, alignment=Qt.AlignmentFlag.AlignLeft)
        return page

    def read_settings(self):
        data = read_settings_json(self.config_path)
        hardware = data.get("hardware", {})
        if not isinstance(hardware, dict):
            return {}
        remembered = read_settings_json(self.settings_location).get("output") if self.settings_location else None
        for folder in (remembered, hardware.get("output")):
            if not isinstance(folder, str) or not folder.strip():
                continue
            snapshot = read_settings_json(Path(folder).expanduser() / DATA_SETTINGS_FILENAME)
            if isinstance(snapshot.get("hardware"), dict) and isinstance(snapshot.get("calibration"), dict):
                data = snapshot
                break
        if not isinstance(data.get("reference"), dict):
            old = data.get("search", {})
            data["reference"] = {key: old[key] for key in REFERENCE_RANGES if key in old} if isinstance(old, dict) else {}
        saved = data.get("calibration")
        if isinstance(saved, dict):
            for start_key, stop_key, step_key, points_key, default_start, default_step in (
                ("phase_frequency_start", "phase_frequency_stop", "phase_frequency_step", "phase_frequency_points", 5, 5),
                ("phase_start", "phase_stop", "phase_step", "phase_points", 0, 15),
            ):
                start, stop, step = saved.get(start_key, default_start), saved.get(stop_key), saved.get(step_key, default_step)
                if points_key not in saved and all(type(v) is int for v in (start, stop, step)) and step > 0 and stop > start:
                    saved[points_key] = (stop - start) // step + 1
        return data

    def reference_settings(self):
        point = Point(self.fields["reference_pulse"].value(),
                      round(self.fields["reference_frequency"].value() * 100),
                      self.fields["reference_phase"].value())
        return ReferenceSettings(point, self.fields["reference_shots"].value())

    def hardware_values(self, *, resolve_paths=False):
        values = {
            name: widget.text().strip() if isinstance(widget, QLineEdit) else widget.value()
            for name, widget in self.hardware_fields.items()
        }
        if resolve_paths:
            for key in ("lab_devices", "excitation_sequence"):
                if values[key]:
                    values[key] = str(self.config_path.parent / values[key])
        return values

    def run_path(self):
        root = self.output_path()
        values = self.hardware_values(resolve_paths=True)
        if self.mode.currentData() == "hardware" and values["labsuite"]:
            from .labsuite import namespace
            return root / "LabSuite" / namespace(values)
        return root

    def output_path(self):
        value = self.hardware_fields["output"].text().strip()
        if not value:
            raise ValueError("请选择实验数据保存目录。")
        return Path(value).expanduser().resolve()

    def save_settings(self, settings):
        reference = {"reference_pulse": settings.point.pulse_ns, "reference_frequency": settings.point.frequency_step,
                     "reference_phase": settings.point.phase_deg, "reference_shots": settings.shots}
        data = {"mode": self.mode.currentData(), "reference": reference, "hardware": self.hardware_values(),
                "calibration": asdict(self.calibration_options())}
        data["calibration"]["pulse999"] = self.calibration_fields["pulse999"][0].value()
        if data["calibration"]["arm_mode"] == 190:
            for k in ("resonance_start", "resonance_stop", "resonance_step", "resonance_coarse_shots", "resonance_fine_shots"):
                data["calibration"].pop(k, None)
        output = self.output_path()
        snapshot = {**data, "hardware": self.hardware_values(resolve_paths=True)}
        snapshot["hardware"]["output"] = str(output)
        # Bundled defaults should continue to resolve beside the new portable executable.
        device_config = data["hardware"]["lab_devices"]
        if device_config == "lab-devices.json" and (self.config_path.parent / device_config).is_file():
            snapshot["hardware"]["lab_devices"] = device_config
        save_settings_json(output / DATA_SETTINGS_FILENAME, snapshot)
        save_settings_json(self.config_path, data)
        if self.settings_location:
            save_settings_json(self.settings_location, {"output": str(output)})

    def calibration_options(self):
        hundredths = {"phase_frequency_start", "phase_frequency_step",
                      "resonance_start", "resonance_stop", "resonance_step", "full_step", "fine_step", "fine_half", "bo_freq"}
        values = {}
        for key, (box, scale) in self.calibration_fields.items():
            value = box.value() * scale
            values[key] = round(value) if key in hundredths else value
        cutoff_text = self.manual_calibration_cutoffs.text().strip()
        values["external_frequency_sweep"] = self.external_frequency_sweep.isChecked()
        values["ni_phase_sweep"] = self.ni_phase_sweep.isChecked()
        values["arm_mode"] = self.arm_mode_picker.currentData()
        values["rb_independent"] = self.rb_policy.currentData()
        pulse999 = values.pop("pulse999")
        if values["arm_mode"] == 999:
            values["resonance_pulse_ns"] = pulse999
        else:
            for key in ("resonance_start", "resonance_stop", "resonance_step", "resonance_coarse_shots", "resonance_fine_shots"):
                values.pop(key)
        if cutoff_text:
            try:
                values["manual_thresholds"] = tuple(int(v) for v in re.split(r"[\s,，]+", cutoff_text))
            except ValueError as error:
                raise ValueError("固定计数阈值请按 00–23 输入 24 个整数，用逗号分隔") from error
        return CalibrationOptions(**values)

    @staticmethod
    def _number_list(value):
        return tuple(int(part) for part in re.split(r"[\s,，]+", value.strip()) if part)

    def requested_rerun_steps(self):
        if self.arm_mode_picker.currentData() != 190:
            return ()
        try:
            return self._number_list(self.rerun_steps_edit.text())
        except ValueError as error:
            raise ValueError("仅重做步骤用逗号分隔，例如 5,6,10") from error

    def launch_fpga(self):
        import subprocess
        root = Path(self.hardware_fields["fpga_root"].text().strip()).resolve()
        helper = Path(__file__).with_name("fpga_handoff.py")
        try:
            subprocess.Popen([str(root / "runtime/python/python.exe"), str(helper), str(root),
                              self.hardware_fields["fpga_port"].text().strip()], cwd=root,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        except OSError as exc:
            QMessageBox.warning(self, "启动 FPGA 界面", str(exc))

    def save_on_request(self):
        try:
            settings = self.reference_settings()
            self.calibration_options().validate()
            self.save_settings(settings)
        except (ValueError, OSError) as exc:
            self.settings_message.setText(str(exc))
        else:
            self.settings_message.setText("设置已保存到实验数据目录")

    def mode_changed(self):
        simulation = self.mode.currentData() == "simulation"
        self.cycle_seconds = HISTORICAL_CYCLE
        self.point_overhead = 0. if simulation else 8.
        self.mode_nav.setText("模拟数据" if simulation else "实际实验设备")
        self.show_status("模拟模式 · 就绪" if simulation else "实验设备 · 等待开始")
        self.refresh_resume()

    def refresh_resume(self, *, update_estimate=True):
        if self.thread is not None:
            return
        try:
            self.previous_calibration = latest_calibration(self.run_path(), self.mode.currentData(),
                                                           self.arm_mode_picker.currentData())
        except (ValueError, OSError):
            self.previous_calibration = None
        previous = self.previous_calibration
        count = len(completed_steps(previous))
        selected = self.start_step_picker.currentData() or 1
        self.start_step_picker.blockSignals(True)
        self.start_step_picker.clear()
        offset = 4 if self.arm_mode_picker.currentData() == 190 else 0
        self.start_step_picker.addItem(f"第 {1+offset} 步 · 从头开始", 1)
        for index in range(2, min(count + 1, 4 if offset else len(PLOT_PAGES)) + 1):
            self.start_step_picker.addItem(f"第 {index+offset} 步 · {PLOT_PAGES[index-1][0]}", index)
        if offset and previous:
            for index, title in enumerate(("双 CZ 回波（先校准读出）", "贝叶斯优化", "回波相位诊断", "Z 补偿", "全局 Bell", "五层 RB"), 5):
                try:
                    mode190_plan(previous, index)
                except ValueError:
                    continue
                self.start_step_picker.addItem(f"第 {MODE190_STARTS[index-1]} 步 · {title}", index)
        self.start_step_picker.setCurrentIndex(max(0, self.start_step_picker.findData(selected)))
        self.start_step_picker.blockSignals(False)
        self.update_stage_progress(previous, historical=True)
        self.start_step_changed(update_estimate=update_estimate)

    def start_step_changed(self, *, update_estimate=True):
        step = self.start_step_picker.currentData() or 1
        previous = self.previous_calibration
        offset = 4 if self.arm_mode_picker.currentData() == 190 else 0
        custom = offset and self.rerun_steps_edit.text().strip()
        if custom:
            self.start_button.setText("按指定步骤重做")
        else:
            self.start_button.setText("开始实验" if step == 1 else f"从第 {step+offset} 步开始")
        if previous:
            folder = Path(previous["output"]).name
            used = f"沿用第 {1+offset} 步" if step == 2 else f"沿用第 {1+offset}–{step-1+offset} 步"
            self.resume_hint.setText(f"沿用来源 · {folder}" if custom else
                                     f"{used} · {folder}" if step > 1 else f"最近一次校准 · {folder}")
            self.resume_hint.setToolTip(previous["output"])
        else:
            self.resume_hint.clear()
        self.resume_hint.setVisible(previous is not None)
        if update_estimate:
            self.update_estimates()

    def update_stage_progress(self, result, *, historical=False):
        result = result or {}
        steps = completed_steps(result)
        active = result.get("active_step")
        workflow_number = result.get("active_workflow_step")
        entries = result.get("workflow", [])
        workflow = {entry["number"]: entry for entry in entries}
        if entries and result.get("schema") != 6:
            workflow = {k: v for k, v in workflow.items() if k <= 8}
            workflow_number = None
        status = result.get("status")
        if "active_step" not in result and status in {"fault", "no_result", "manual_stop", "running"}:
            active = len(steps) + 1
        if historical and status == "running":
            status = "manual_stop"
        self.step_clock = None
        for index, (state_label, time_label) in enumerate(zip(self.stage_states, self.stage_times), 1):
            elapsed = None
            if index == 5 and workflow.get(9, {}).get("status") == "skipped":
                state, message = "", "已跳过"
            elif index <= len(steps):
                stage = steps[index-1]
                state, message = "completed", "✓ 沿用" if stage.get("source_run") else "✓ 完成"
                elapsed = stage.get("elapsed")
            elif index == active:
                state, message = {"running": ("running", "运行中"), "manual_stop": ("", "已停止")}.get(status, ("fault", "未完成"))
                elapsed = result.get("step_elapsed")
                if status == "running":
                    self.step_clock = (time_label, monotonic() - (elapsed or 0))
            else:
                state, message = "", "待运行"
            state_label.setText(message)
            state_label.setProperty("state", state)
            state_label.style().unpolish(state_label)
            state_label.style().polish(state_label)
            time_label.setText(duration_text(elapsed) if type(elapsed) in (float, int) and isfinite(elapsed) else "—")
        labels = {"completed": "✓ 完成", "reused": "✓ 沿用", "running": "运行中", "stopped": "已停止",
                  "pending_addressing": "待寻址", "deferred": "暂缓", "skipped": "已跳过",
                  "controls_failed": "对照未通过"}
        for number, (_, state_label, time_label) in self.workflow_rows.items():
            entry = workflow.get(number, {})
            flag = entry.get("status")
            if number == workflow_number and flag is None:
                flag = "running" if status == "running" else "stopped"
            state_label.setText(labels.get(flag, "待运行"))
            state_label.setProperty("state", ("fault" if flag == "controls_failed" else flag) or "")
            state_label.style().unpolish(state_label)
            state_label.style().polish(state_label)
            elapsed = entry.get("elapsed")
            if flag == "running":
                self.step_clock = (time_label, monotonic() - (result.get("step_elapsed") or 0))
            time_label.setText(duration_text(elapsed) if type(elapsed) in (float, int) else "—")

    def show_status(self, text, state=""):
        self.run_status.setProperty("state", state)
        style = self.run_status.style()
        style.unpolish(self.run_status)
        style.polish(self.run_status)
        self.run_status.setText(text)

    def arm_mode_changed(self):
        selected = self.arm_mode_picker.currentData() == 190
        extra = MODE190_EXTRA_PLOT_PAGES
        self.plot_pages = (PLOT_PAGES[:4] + (extra[2], extra[4], extra[3], PLOT_PAGES[4],
                                            extra[0], extra[1], extra[5], extra[6]) if selected else PLOT_PAGES)
        self.show_plot_page(min(self.plot_index, len(self.plot_pages) - 1))
        for widget in (self.psk_repeat_field, self.auto_scan, self.auto_basic, self.force_full,
                       self.echo_settings, self.bo_settings, self.echo_phase_settings, self.rerun_steps_row,
                       self.bell_settings, self.rb_settings):
            widget.setVisible(selected)
        self.legacy_scan.setVisible(not selected)
        self.arm_summary.setText("ARM 190 · 5 ms、5 ms、五次 1 ms、5 ms" if selected
                                 else "ARM 999 · 三次 5 ms 外态读出")
        self.count_check_button.setVisible(selected)
        for widgets in self.workflow_rows.values():
            for widget in widgets:
                widget.setVisible(selected)
        for index, (caption, (name, _)) in enumerate(zip(self.stage_captions, PLOT_PAGES), 1):
            caption.setText(f"{(12 if index == 5 else index+4) if selected else index}  {name}")
        self.refresh_resume()

    def update_estimates(self):
        if not hasattr(self, "mode"):
            return
        if self.thread is None:
            try:
                options = self.calibration_options()
                options.validate()
                local = False
                title = f"共振扫频  {options.resonance_start/100:g}–{options.resonance_stop/100:g} MHz"
                if options.arm_mode == 190:
                    from .resonance import cache_key, cache_file, history
                    from .hardware import HardwareConfig
                    mode = self.mode.currentData()
                    config = HardwareConfig(**self.hardware_values(resolve_paths=True)) if mode == "hardware" else None
                    key = cache_key(options, mode, config)
                    cached = history(cache_file(self.run_path(), key), key, options.history_hours)
                    local = cached is not None and not self.force_full.isChecked()
                    title = f"共振局部扫 · {cached/100:.2f} MHz 附近" if local else "共振全搜 100–120 MHz → 局部扫"
                    times = [duration_text(scan_seconds(options, self.cycle_seconds, self.point_overhead, only))
                             for only in (False, True)]
                    self.scan_time.setText(f"全搜加精扫约 {times[0]}　·　直接精扫约 {times[1]}")
                self.range_summary.setText(title+f"\nPSK  {options.phases[0]}–{options.phases[-1]}°，步长 {options.phase_step}°")
                rerun_steps = self.requested_rerun_steps()
                if rerun_steps:
                    mode190_plan(self.previous_calibration, rerun_steps=rerun_steps)
                seconds = estimate_seconds(options, self.cycle_seconds, self.point_overhead,
                                           self.start_step_picker.currentData() or 1, rerun_steps, local)
            except (ValueError, OSError):
                seconds = None
            self.remaining.setText("—")
            self.total.setText(duration_text(seconds))
            self.time_basis.setText("预计时间不含扩边与异常复测。")

    def set_busy(self, busy):
        self.start_button.setEnabled(not busy)
        self.start_step_picker.setEnabled(not busy)
        self.force_full.setEnabled(not busy)
        self.rerun_steps_edit.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self.count_check_button.setEnabled(not busy)
        self.settings_page.setEnabled(not busy)


    def start(self, action):
        if self.thread is not None:
            return
        try:
            settings = self.reference_settings()
            options = self.calibration_options() if action in ("calibrate", "check") else None
            hardware = self.mode.currentData() == "hardware"
            if options is None:
                settings.validate()
            else:
                options.validate(require_thresholds=hardware and action == "calibrate")
            output = self.run_path()
            rerun_steps = self.requested_rerun_steps() if action == "calibrate" else ()
            start_step = (self.start_step_picker.currentData() or 1) if action == "calibrate" and not rerun_steps else 1
            previous = (latest_calibration(output, self.mode.currentData(), options.arm_mode)
                        if start_step > 1 or rerun_steps else None)
            if options and options.arm_mode == 190 and action == "calibrate":
                plan = mode190_plan(previous, start_step, rerun_steps)
                prefix = [saved for number, saved in plan if number in (5, 6, 7, 8, 12) and saved is not None]
            else:
                prefix = resume_steps(previous, start_step, self.mode.currentData())
            self.save_settings(settings)
            configuration = None
            if hardware:
                from .hardware import HardwareConfig
                configuration = HardwareConfig(**self.hardware_values(resolve_paths=True),
                                               arm_mode=options.arm_mode if options else self.arm_mode_picker.currentData())
        except (ImportError, ValueError, TypeError, OSError) as exc:
            QMessageBox.warning(self, "检查实验设置", str(exc))
            return
        self.active_settings = settings
        self.active_options = options
        self.active_start_step = start_step
        self.active_rerun_steps = rerun_steps
        self.active_output = None
        self.last_estimated_total = None
        self.estimate_sample = None
        self.open_output.setEnabled(False)
        self.records.setRowCount(0)
        self.chart.clear()
        self.plot_file = None
        self.plot_nav.setVisible(action == "calibrate")
        self.follow_characterization_plots = action == "calibrate" and options.arm_mode == 190
        if action == "calibrate":
            self.update_stage_progress({"steps": [] if rerun_steps else
                                        [{**item, "source_run": previous["output"]} for item in prefix]})
            first = next(number for number, saved in plan if saved is None) if options.arm_mode == 190 else start_step
            if options.arm_mode == 190:
                first = {4: 3, 14: 10}.get(first, first-5)
            else:
                first -= 1
            self.show_plot_page(first)
        else:
            self.plot_caption.setText("回捕率")
            self.chart_views.setCurrentWidget(self.chart)
        self.active_point.setText("等待首个测量")
        self.result_title.setText("运行结果")
        self.result_params.setText("完成测量后显示结果")
        self.result_details.hide()
        self.message.clear()
        self.kpi_single.setText("—")
        self.kpi_pair.setText("—")
        self.show_status("正在准备模拟运行" if configuration is None else "正在连接实验设备")
        self.set_busy(True)
        self.menu.setCurrentRow(0)
        self.stop_event = Event()
        self.thread = QThread(self)
        self.worker = ExperimentWorker(settings, configuration, output, self.stop_event, action, options,
                                       start_step=start_step, previous=previous, rerun_steps=rerun_steps)
        self.worker.force_full = self.force_full.isChecked()
        self.worker.scan_started.connect(self.consume_scan)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.execute)
        self.worker.ready.connect(self.backend_ready)
        self.worker.run_path.connect(self.set_output)
        self.worker.checkpoint.connect(self.show_calibration)
        self.worker.progress.connect(self.on_progress)
        self.worker.outcome.connect(self.on_outcome)
        self.worker.finished.connect(self.thread.quit)
        self.thread.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.on_thread_finished)
        self.thread.finished.connect(self.thread.deleteLater)
        self.estimate_timer.start()
        self.thread.start()

    @Slot()
    def consume_scan(self):
        self.force_full.setChecked(False)

    def request_stop(self):
        if self.stop_event is not None:
            self.stop_event.set()
            self.stop_button.setEnabled(False)
            self.estimate_sample = None
            self.remaining.setText("正在收尾")
            self.run_status.setText("正在安全收尾，保存已完成的测量")

    @Slot(float, float)
    def backend_ready(self, cycle, overhead):
        self.cycle_seconds = cycle
        self.point_overhead = overhead
        self.update_estimates()
        if self.active_options is not None:
            self.last_estimated_total = estimate_seconds(self.active_options, cycle, overhead, self.active_start_step,
                                                         self.active_rerun_steps)
            self.total.setText(duration_text(self.last_estimated_total))
            self.time_basis.setText("预计时间包含采集和每块封存开销。")
            return
        self.last_estimated_total = self.active_settings.shots * cycle + overhead
        self.total.setText(duration_text(self.last_estimated_total))
        self.time_basis.setText("参考点预计单块用时，含采集与封存。")

    def add_measurement(self, stage, measurement):
        self.chart.add(measurement)
        self.active_point.setText(point_text(measurement.point))
        self.kpi_single.setText(rate_text(measurement.single))
        self.kpi_pair.setText(rate_text(measurement.pair))
        row = self.records.rowCount()
        self.records.insertRow(row)
        stage_names = {"coarse": "粗扫", "fine": "细扫", "confirm": "复测",
                       "reference": "参考点", "single": "参考点试测"}
        for column, value in enumerate((
            stage_names.get(stage, stage), point_text(measurement.point), measurement.shots,
            f"{measurement.pair.success}/{measurement.pair.total}",
            f"{measurement.single.success}/{measurement.single.total}", measurement.source,
        )):
            self.records.setItem(row, column, QTableWidgetItem(str(value)))
        self.records.scrollToBottom()

    def refresh_remaining(self):
        if self.step_clock is not None:
            time_label, started = self.step_clock
            time_label.setText(duration_text(monotonic() - started))
        if self.estimate_sample is not None:
            marked_at, remaining = self.estimate_sample
            self.remaining.setText(duration_text(max(0., remaining - (monotonic() - marked_at))))

    @Slot(object)
    def on_progress(self, update):
        if not self.stop_event.is_set():
            self.run_status.setText("模拟运行中" if self.mode.currentData() == "simulation" else "实验运行中")
        self.message.setText(update.message)
        if self.active_options is not None:
            self.active_point.setText(update.message)
        if not self.stop_event.is_set():
            self.estimate_sample = (monotonic(), update.remaining)
            self.remaining.setText(duration_text(update.remaining))
        if self.last_estimated_total is None or (self.mode.currentData() != "simulation" and update.remaining > 0):
            self.last_estimated_total = update.estimated_total
        self.total.setText(duration_text(self.last_estimated_total))

    @Slot(str, object)
    def on_outcome(self, action, result):
        self.estimate_sample = None
        if action == "error":
            self.show_status("运行异常", "fault")
            self.message.setText(result)
            self.remaining.setText("—")
            return
        if action == "check":
            self.show_status("计数检查记录")
            self.remaining.setText("—")
            self.active_point.setText("第 3 步 · 计数观察")
            summary = [f"完整装载组数 {result.get('groups', 0)} · 目标每组 8 行 × 24 列"]
            if "observed_rows" in result:
                summary.append(f"实收 {result['observed_rows']} 行 · 计划 {result.get('expected_rows', '—')} 行")
            summary.extend(f"{pair['pair'][0]:02}–{pair['pair'][1]:02} · 双装载 {pair['loaded']} · 末次 {pair['retained']}"
                           for pair in result.get("pairs", []))
            diagnostics = result.get("diagnostics") or []
            summary.extend(diagnostics if isinstance(diagnostics, list) else [str(diagnostics)])
            self.message.setText("\n".join(summary))
            self.set_output(result.get("output"))
            return
        if action == "calibrate":
            status = result["status"]
            titles = {"completed": "本次实验完成" if result.get("arm_mode") == 190 else "五步校准完成",
                      "manual_stop": "手动停止",
                      "fault": "运行异常", "no_result": "校准未完成"}
            self.show_status(titles.get(status, "运行结束"), status)
            self.remaining.setText("已完成" if status == "completed" else "已停止")
            self.message.setText(f"{result['reason']}\n实际用时 {duration_text(result['elapsed'])}")
            self.active_point.setText(titles.get(status, "运行结束"))
            self.set_output(result["output"])
            self.show_calibration(result)
            return
        if action == "single":
            if result is None:
                self.show_status("手动停止", "manual_stop")
                self.remaining.setText("已停止")
                return
            self.add_measurement("single", result)
            self.show_status("参考点试测完成", "completed")
            self.remaining.setText("已完成")
            self.show_measurement("参考点测量", result)
            self.set_output(result.source)
            return
    def navigate_plot(self, move):
        self.follow_characterization_plots = False
        self.show_plot_page(self.plot_index + move)

    def show_plot_page(self, index, *, reload=False):
        if not 0 <= index < len(self.plot_pages):
            return
        self.plot_index = index
        title, filename = self.plot_pages[index]
        self.plot_caption.setText(f"{index + 1} / {len(self.plot_pages)}  ·  {title}")
        self.plot_prev.setEnabled(index > 0)
        self.plot_next.setEnabled(index + 1 < len(self.plot_pages))
        path = self.active_output / filename if self.active_output else None
        if path is not None and path.is_file():
            if reload or path != self.plot_file:
                self.plot.load(str(path))
                self.plot.renderer().setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)
            if self.plot.renderer().isValid():
                self.plot_file = path
                self.chart_views.setCurrentWidget(self.plot)
                return
        self.plot_file = None
        self.chart_views.setCurrentWidget(self.plot_blank)

    @Slot(object)
    def show_calibration(self, result):
        self.update_stage_progress(result)
        echo = result.get("echo", {})
        echo_phase = result.get("echo_phase")
        plot_index = self.plot_index
        if self.follow_characterization_plots:
            number = result.get("active_workflow_step")
            if number in MODE190_STARTS:
                plot_index = 10 if number == 14 else number-5
            elif result.get("rb"):
                plot_index = 11
            elif result.get("bell"):
                plot_index = 8
            elif echo_phase:
                plot_index = 6
            elif echo.get("rows"):
                plot_index = 4
        self.show_plot_page(plot_index, reload=True)
        steps = {item["name"]: item for item in result["steps"]}
        if not steps:
            return
        details = []
        if "f0_mhz" in result:
            details.append(f"共振 f₀ {result['f0_mhz']:.2f} MHz")
        if "Rabi" in steps:
            rabi = steps["Rabi"]
            details.append(f"集体 Rabi 周期 {rabi['T2_ns']:.1f} ns · 首次回升 {rabi['first_return_ns']:.1f} ns")
            if "decay_ns" in rabi:
                details.append(f"振幅衰减时间 τ {rabi['decay_ns']:.1f} ns")
        if "相位" in steps:
            phase = steps["相位"]
            repeat = phase.get("psk_repeats", 1)
            repeat_note = f" · 连续 PSK {repeat} 次" if repeat > 1 else ""
            details.append(f"方差最低 f₂ {phase['f2_mhz']:.2f} MHz · 平均 P00 {phase['p00_mean']:.1%}{repeat_note}")
        if "pulse_ns" in result and "脉宽" in steps:
            self.result_title.setText("锁定工作点" if (result.get("optimization") or {}).get("locked") else "初始工作点")
            self.result_params.setText(f"{result['f2_mhz']:.2f} MHz  /  {result['phase_deg']}°  /  每段 {result['pulse_ns']} ns")
            details.append(f"t_PSK {result['pulse_ns']} ns · t_420 {result['t_420_ns']} ns")
            for key, target in (("single", self.kpi_single), ("pair", self.kpi_pair)):
                k, n = steps["脉宽"][key]
                target.setText(f"{k/n:.1%}\n{k}/{n}" if n else "—")
        if "Z 补偿" in steps:
            z = steps["Z 补偿"]
            population, population_total = z.get("even", z["odd"])
            keep, total = z["no_blow_pair"]
            readout = "内态偶态" if "even" in z else "吹飞奇态"
            details.append(f"Z 补偿 t_ramsey {z['z_ns']} ns · {readout} {population}/{population_total} · 对照留存 {keep}/{total}")
        if "readout" in result:
            details.append(f"内态校准 {len(result['readout']['thresholds'])} 通道")
        if "bell" in result:
            bell = result["bell"]["overall"]
            details.insert(0, f"Bell 态保真度 {bell['fidelity']:.1%}（直接判态）· 留存 {bell['retention']:.1%}")
            corrected = result["bell"].get("readout_corrected") or {}
            corrected_fidelity = corrected.get("overall", {}).get("fidelity")
            if corrected_fidelity is not None:
                details.insert(0, f"Bell 态保真度 {corrected_fidelity:.1%}（读出校正估计）")
        if echo_phase:
            details.append(f"回波相位偏差 {echo_phase['offset_deg']:+.1f}° · {echo_phase['direction']}")
        returns = [f"{row['depth']} 次 {row['success_rate']:.1%}" for row in echo.get("rows", ())
                   if row.get("depth", 0) and not row.get("no_cz") and row.get("success_rate") is not None]
        if returns:
            details.append("回波返回率 · " + " / ".join(returns))
        if echo.get("reason"):
            details.append(echo["reason"])
        opt = result.get("optimization") or {}
        if opt.get("decision"):
            lo, hi = opt["delta_ci"]
            details.insert(0, f"{opt['decision']} · ΔJ 95% 区间 [{lo:+.1%}, {hi:+.1%}]")
        if result.get("rb", {}).get("summary"):
            depth = result["rb"]["summary"][-1]
            details.insert(0, f"RB {depth['layers']} 层 · 含损失返回 {depth['success']:.1%} · 留存 {depth['retention']:.1%}")
        rb = result.get("rb") or {}
        if "seed_start" in rb:
            policy = "独立验收" if rb["independent"] else "固定种子"
            details.insert(0, f"RB {policy} · 起点 {rb['seed_start']} · 每层 {rb['circuits_per_depth']} 条")
        if details:
            self.result_details.setText("\n".join(details))
            self.result_details.show()

    @Slot(object)
    def set_output(self, location):
        self.active_output = Path(location) if location else None
        self.open_output.setEnabled(self.active_output is not None and self.active_output.is_dir())

    def show_measurement(self, title, measurement):
        self.result_title.setText(title)
        self.result_params.setText(point_text(measurement.point))
        self.kpi_single.setText(rate_text(measurement.single))
        self.kpi_pair.setText(rate_text(measurement.pair))
        details = [
            f"双原子存活  {describe_count(measurement.pair, measurement.shots)}",
            f"单原子 reload  {describe_count(measurement.single, measurement.shots)}",
        ]
        self.result_details.setText("\n".join(details))
        self.result_details.show()

    @Slot()
    def on_thread_finished(self):
        self.estimate_timer.stop()
        # finished can be emitted before Qt completes the worker thread's deferred deletion.
        self.thread.wait()
        self.thread = self.worker = self.stop_event = None
        self.set_busy(False)
        self.refresh_resume(update_estimate=False)
        if self.close_pending:
            self.close()

    def open_run_folder(self):
        if self.active_output and self.active_output.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.active_output)))

    def closeEvent(self, event):
        if self.thread is not None:
            self.close_pending = True
            self.request_stop()
            event.ignore()
        else:
            event.accept()


def main() -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("CZ 门优化")
    app.setOrganizationName("CZ Experiment")
    app.setStyle("Fusion")
    if "Microsoft YaHei UI" in QFontDatabase.families():
        app.setFont(QFont("Microsoft YaHei UI", 10))
    window = MainWindow()
    window.show()
    return app.exec()

import os
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QPushButton
from PySide6.QtCore import QEventLoop, QTimer

from cz_optimizer.gui import MainWindow, duration_text
from cz_optimizer.calibration import SimulatedCalibration
from cz_optimizer.core import ReferenceSettings


class DesktopWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["CZ interface test"])

    def test_settings_keep_calibration_parameters_and_reference_controls_separate(self):
        with TemporaryDirectory() as directory:
            window = MainWindow(config_path=Path(directory) / "settings.json")
            try:
                window.fields["reference_pulse"].setValue(185)
                window.fields["reference_frequency"].setValue(110.72)
                window.fields["reference_phase"].setValue(60)
                settings = window.reference_settings()
                self.assertEqual((settings.point.pulse_ns, settings.point.frequency_step, settings.point.phase_deg),
                                 (185, 11072, 60))
                tabs = window.settings_tabs
                self.assertEqual([tabs.tabText(i) for i in range(tabs.count())],
                                 ["实验设置", "基础设置", "参考点测试"])
                self.assertTrue(tabs.widget(0).isAncestorOf(window.calibration_fields["rabi_shots"][0]))
                self.assertTrue(tabs.widget(1).isAncestorOf(window.mode))
                self.assertTrue(tabs.widget(1).isAncestorOf(window.hardware_fields["variables"]))
                self.assertTrue(tabs.widget(2).isAncestorOf(window.fields["reference_pulse"]))
                self.assertEqual(window.calibration_fields["rabi_step"][0].value(), 25)
                self.assertEqual(window.calibration_fields["resonance_pulse_ns"][0].value(), 120)
                window.calibration_fields["resonance_pulse_ns"][0].setValue(0)
                window.hardware_fields["excitation_sequence"].setText("my-rydberg.fseq")
                self.assertEqual(window.calibration_options().resonance_pulse_ns, 0)
                self.assertEqual(window.hardware_values(resolve_paths=True)["excitation_sequence"],
                                 str(window.config_path.parent / "my-rydberg.fseq"))
                self.assertFalse(tabs.isAncestorOf(window.save_button))
                self.assertFalse(tabs.isAncestorOf(window.single_button))
                self.assertTrue(window.single_button.isHidden())
                tabs.setCurrentIndex(2)
                self.assertFalse(window.single_button.isHidden())
                tabs.setCurrentIndex(1)
                self.assertTrue(window.single_button.isHidden())
                window.hardware_fields["output"].setText(str(Path(directory) / "runs"))
                window.save_button.click()
                self.assertTrue(window.config_path.is_file())
                self.assertTrue(window.run_page.isAncestorOf(window.remaining))
                self.assertTrue(window.run_page.isAncestorOf(window.total))
            finally:
                window.close()

    def test_visible_step_buttons_change_counts_and_respect_limits(self):
        with TemporaryDirectory() as directory:
            window = MainWindow(config_path=Path(directory) / "settings.json")
            try:
                window.settings_tabs.setCurrentIndex(2)
                field = window.fields["reference_shots"]
                buttons = {button.accessibleName(): button for button in window.findChildren(QPushButton)}
                down, up = (buttons[f"{action}参考点采样次数"] for action in ("减少", "增加"))
                self.assertEqual((down.text(), up.text()), ("−", "+"))
                self.assertGreaterEqual(up.minimumWidth(), 26)
                up.click()
                self.assertEqual(field.value(), ReferenceSettings().shots + 1)
                down.click()
                self.assertEqual(field.value(), ReferenceSettings().shots)
                field.setValue(field.minimum())
                self.assertFalse(down.isEnabled())
                window.set_busy(True)
                self.assertFalse(up.isEnabled())
            finally:
                window.close()

    def test_duration_display(self):
        self.assertEqual(duration_text(31), "31 秒")
        self.assertEqual(duration_text(92.45), "1 分 32 秒")
        self.assertEqual(duration_text(3666), "1 小时 1 分 6 秒")

    def test_old_phase_endpoints_and_reference_settings_load_into_current_fields(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(json.dumps({
                "search": {"reference_frequency": 11072, "reference_shots": 24, "coarse_shots": 99},
                "calibration": {"phase_frequency_start": 10, "phase_frequency_step": 5,
                                "phase_frequency_stop": 25, "phase_stop": 90},
            }), encoding="utf-8")
            window = MainWindow(config_path=path)
            try:
                options = window.calibration_options()
                self.assertEqual(options.phase_frequency_offsets, (10, 15, 20, 25))
                self.assertEqual(options.phases, tuple(range(0, 91, 15)))
                settings = window.reference_settings()
                self.assertEqual((settings.point.frequency_step, settings.shots), (11072, 24))
                window.hardware_fields["output"].setText(str(Path(directory) / "runs"))
                window.save_settings(settings)
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(saved["calibration"]["phase_frequency_points"], 4)
                self.assertEqual(saved["reference"]["reference_shots"], 24)
                self.assertNotIn("search", saved)
            finally:
                window.close()

    def test_new_portable_folder_restores_settings_from_experiment_data(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "runs"
            paths = [root / name / "settings.json" for name in ("first", "replacement")]
            for path in paths:
                path.parent.mkdir()
                path.write_text(json.dumps({"hardware": {"output": str(output)}}), encoding="utf-8")
            window = MainWindow(config_path=paths[0])
            try:
                window.hardware_fields["variables"].setText(str(root / "today.fvars.json"))
                window.calibration_fields["rabi_shots"][0].setValue(37)
                window.calibration_fields["rb_seeds"][0].setValue(5)
                window.save_on_request()
                saved = json.loads((output / "cz-optimizer-settings.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["calibration"]["rabi_shots"], 37)
                self.assertEqual(saved["hardware"]["variables"], str(root / "today.fvars.json"))
            finally:
                window.close()
            window = MainWindow(config_path=paths[1])
            try:
                self.assertEqual(window.calibration_options().rabi_shots, 37)
                self.assertEqual(window.calibration_options().rb_seeds, 5)
                self.assertEqual(window.hardware_fields["variables"].text(), str(root / "today.fvars.json"))
            finally:
                window.close()

    def test_portable_device_config_resolves_after_moving_the_app_folder(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "settings.json"
            config.write_text(json.dumps({"hardware": {"lab_devices": "lab-devices.json",
                                                        "frequency_device": "1013", "phase_channel": 2}}), encoding="utf-8")
            window = MainWindow(config_path=config)
            try:
                self.assertEqual(window.hardware_values()["frequency_device"], "1013")
                self.assertEqual(window.hardware_values()["lab_devices"], "lab-devices.json")
                self.assertEqual(window.hardware_values(resolve_paths=True)["lab_devices"], str(root / "lab-devices.json"))
                window.save_settings(window.reference_settings())
                self.assertEqual(json.loads(config.read_text(encoding="utf-8"))["hardware"]["lab_devices"],
                                 "lab-devices.json")
            finally:
                window.close()

    def test_start_button_runs_all_five_steps_directly(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "settings.json"
            config.write_text(json.dumps({"mode": "simulation", "hardware": {"output": str(root / "runs")}}),
                              encoding="utf-8")
            window = MainWindow(config_path=config)
            try:
                self.assertFalse(hasattr(window, "threshold_button"))
                self.assertFalse(hasattr(window, "check_panel"))
                for _ in range(4):
                    window.plot_next.click()
                self.assertIn("Z 补偿", window.plot_caption.text())
                self.assertIsNone(window.plot_file)
                self.assertFalse(window.plot_next.isEnabled())

                window.start_button.click()
                self.wait_for_run(window)
                completed = json.loads((window.active_output / "calibration.json").read_text(encoding="utf-8"))
                self.assertEqual(completed["status"], "completed", completed)
                self.assertRegex(window.active_output.name, r"^\d{8}_\d{6}(?:_\d+)?$")
                expected = ("resonance.svg", "rabi.svg", "phase.svg", "pulse-width.svg", "z-compensation.svg")
                for index, filename in enumerate(expected):
                    self.assertEqual(window.plot_file.name, filename)
                    self.assertTrue(window.plot.renderer().isValid())
                    if index < len(expected) - 1:
                        window.plot_next.click()
                window.plot_prev.click()
                self.assertEqual(window.plot_file.name, "pulse-width.svg")
                self.assertIn("Z 补偿 t_ramsey", window.result_details.text())
            finally:
                window.close()

    def test_mode190_count_check_and_calibration_have_separate_results(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "settings.json"
            config.write_text(json.dumps({"mode": "simulation", "calibration": {"arm_mode": 190,
                                                                                "bo_initial": 3, "bo_steps": 1, "bo_extensions": 0, "rb_seeds": 1, "z_compensation_enabled": False},
                                          "hardware": {"output": str(root / "runs")}}), encoding="utf-8")
            window = MainWindow(config_path=config)
            try:
                self.assertEqual(window.arm_mode_picker.currentData(), 190)
                window.count_check_button.click()
                self.wait_for_run(window)
                check = window.active_output
                diagnostics = json.loads((check / "arm-check.json").read_text(encoding="utf-8"))
                self.assertEqual(diagnostics["rows_per_group"], 8)
                self.assertTrue(window.start_button.isEnabled())

                window.start_button.click()
                self.wait_for_run(window)
                self.assertNotEqual(window.active_output, check)
                report = json.loads((window.active_output / "calibration.json").read_text(encoding="utf-8"))
                self.assertEqual(report["status"], "completed", report)
                self.assertEqual(report["workflow"][-1]["number"], 15)
                self.assertEqual(window.stage_states[4].text(), "✓ 完成")
                self.assertEqual(window.workflow_rows[13][1].text(), "✓ 完成")
                self.assertEqual(window.workflow_rows[14][1].text(), "✓ 完成")
                self.assertIn("Bell", window.result_details.text())
                self.assertIn("回波", window.result_details.text())
                expected = ("cz-echo.svg", "search.svg", "cz-echo-phase.svg", "z-compensation.svg", "bell-population.svg", "bell-parity.svg", "rb-retention.svg", "rb.svg")
                for index, filename in enumerate(expected, 4):
                    window.show_plot_page(index)
                    self.assertEqual(window.plot_file.name, filename)
                    self.assertTrue(window.plot.renderer().isValid())
                self.assertFalse(window.plot_next.isEnabled())
                picker = window.start_step_picker
                self.assertEqual(picker.count(), 10)
                self.assertIn("第 10 步", picker.itemText(picker.findData(6)))
                picker.setCurrentIndex(picker.findData(7))
                self.assertEqual(window.start_button.text(), "从第 11 步开始")
                window.start_button.click()
                self.wait_for_run(window)
                folder = window.active_output
                calls = [json.loads(line)["task"] for line in (folder / "calibration-measurements.jsonl").read_text(
                    encoding="utf-8").splitlines()]
                self.assertEqual(calls[:4], ["cz_echo"] * 4)
                self.assertEqual(calls[-6:], ["rb"]*6)
                self.assertEqual(window.workflow_rows[10][1].text(), "✓ 沿用")
                window.rerun_steps_edit.setText("10,5,6")
                self.assertEqual(window.start_button.text(), "按指定步骤重做")
                window.start_button.click()
                self.wait_for_run(window)
                report = json.loads((window.active_output / "calibration.json").read_text(encoding="utf-8"))
                self.assertEqual(report["rerun_steps"], [5, 6, 10])
                self.assertEqual(report["status"], "completed", report)
            finally:
                window.close()

    def test_mode190_settings_and_plot_navigation_preserve_mode999(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "settings.json"
            config.write_text(json.dumps({"mode": "simulation", "calibration": {"arm_mode": 190},
                                          "hardware": {"output": str(root / "runs")}}), encoding="utf-8")
            window = MainWindow(config_path=config)
            try:
                self.assertIn("1 / 12", window.plot_caption.text())
                self.assertTrue(window.calibration_fields["z_coarse_shots"][0].isEnabled())
                window.calibration_fields["psk_repeats"][0].setValue(3)
                window.calibration_fields["echo_shots"][0].setValue(24)
                window.save_settings(window.reference_settings())
                saved = json.loads(config.read_text(encoding="utf-8"))["calibration"]
                self.assertNotIn("z_compensation_enabled", saved)
                self.assertEqual((saved["psk_repeats"], saved["echo_shots"]), (3, 24))
                window.show_plot_page(4)
                self.assertIn("双 CZ 回波", window.plot_caption.text())

                window.arm_mode_picker.setCurrentIndex(window.arm_mode_picker.findData(999))
                self.assertIn("5 / 5", window.plot_caption.text())
                self.assertTrue(window.auto_scan.isHidden())
                self.assertTrue(window.calibration_fields["z_coarse_shots"][0].isEnabled())
                self.assertFalse(window.plot_next.isEnabled())
                window.arm_mode_picker.setCurrentIndex(window.arm_mode_picker.findData(190))
                self.assertFalse(window.auto_scan.isHidden())
                self.assertTrue(window.plot_next.isEnabled())
            finally:
                window.close()

    def test_reopened_window_offers_only_the_valid_resume_steps(self):
        class PhaseFault(SimulatedCalibration):
            def capture_calibration(self, kind, **request):
                if kind == "相位扫描":
                    raise RuntimeError("NI 实收 0")
                return super().capture_calibration(kind, **request)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "settings.json"
            config.write_text(json.dumps({"mode": "simulation", "hardware": {"output": str(root / "runs")}}),
                              encoding="utf-8")
            window = MainWindow(config)
            try:
                with patch("cz_optimizer.gui.SimulatedCalibration", PhaseFault):
                    window.start_button.click()
                    self.wait_for_run(window)
                first = window.active_output
                self.assertEqual(window.stage_states[1].text(), "✓ 完成")
                self.assertEqual(window.stage_states[2].text(), "未完成")
                self.assertIn("秒", window.stage_times[1].text())
                self.assertEqual(window.remaining.text(), "已停止")
            finally:
                window.close()
            window = MainWindow(config)
            try:
                picker = window.start_step_picker
                self.assertEqual([picker.itemData(i) for i in range(picker.count())], [1, 2, 3])
                self.assertEqual(picker.currentData(), 1)
                picker.setCurrentIndex(picker.findData(3))
                self.assertEqual(window.start_button.text(), "从第 3 步开始")
                window.start_button.click()
                self.wait_for_run(window)
                self.assertNotEqual(window.active_output, first)
                self.assertEqual(window.stage_states[0].text(), "✓ 沿用")
                self.assertEqual(window.stage_states[1].text(), "✓ 沿用")
                self.assertEqual(window.stage_states[2].text(), "✓ 完成")
                self.assertEqual(picker.count(), 5)
                self.assertEqual(window.remaining.text(), "已完成")
            finally:
                window.close()

    def wait_for_run(self, window):
        self.assertIsNotNone(window.thread)
        loop, timer = QEventLoop(), QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        window.thread.finished.connect(loop.quit)
        timer.start(60000)
        loop.exec()
        self.assertIsNone(window.thread, "模拟运行超过 60 秒")

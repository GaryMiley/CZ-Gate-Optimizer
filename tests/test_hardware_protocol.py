
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cz_optimizer._experiment_worker import _verified_setting, _verified_archive, _pool_counts


class HardwareProtocolTests(unittest.TestCase):
    def test_lab_devices_work_without_an_external_command(self):
        from cz_optimizer.hardware import HardwareConfig, _validate
        from cz_optimizer._experiment_worker import _instrument

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdk_roots = {}
            for key, module in (("fpga_root", "fpga_python_control"),
                                ("capture_root", "serial_data_acquisition"),
                                ("analysis_root", "experiment_data_processing")):
                sdk = root / module
                for path in (sdk / "runtime/python/python.exe", sdk / "src" / module / "__init__.py"):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                sdk_roots[key] = str(sdk)
            (Path(sdk_roots["capture_root"]) / "integration.json").touch()
            files = {key: str(root / name) for key, name in
                     (("project", "project.json"), ("sequence", "CZ.fseq"), ("variables", "ARMTEST.fvars.json"))}
            for path in files.values():
                Path(path).touch()
            devices = root / "devices.json"
            devices.write_text(json.dumps({"schema_version": 1, "devices": [
                {"name": "420", "kind": "dg4000", "resource": "USB0::RIGOL::INSTR"},
                {"name": "1013", "kind": "siglent_ssg", "resource": "USB0::SIGLENT::INSTR"},
            ]}), encoding="utf-8")
            data = _validate(HardwareConfig(**sdk_roots, **files, fpga_port="COM12", counter_port="COM14",
                                            output=str(root / "runs"), lab_devices=str(devices),
                                            phase_device="420", phase_channel=2))
            self.assertNotIn("argv", data)
            self.assertEqual(data["frequency_setup"], {"resource": "USB0::SIGLENT::INSTR"})
            with patch("cz_optimizer.phase_control.set_or_read_frequency", return_value=11050) as frequency, \
                    patch("cz_optimizer.phase_control.set_or_read_phase", return_value=73) as phase, \
                    patch("cz_optimizer._experiment_worker.subprocess.run") as run:
                self.assertEqual(_instrument(data, {"frequency_step": 11050, "phase_deg": 73}),
                                 {"frequency_mhz": 110.5, "phase_deg": 73, "settled": True})
                frequency.assert_called_once_with(data["frequency_setup"], 11050)
                phase.assert_called_once_with(data["phase_setup"], 73)
                run.assert_not_called()

    def test_siglent_sets_only_frequency_and_requires_a_matching_readback(self):
        from cz_optimizer.phase_control import read_frequency

        class Instrument:
            settings = {"*IDN?": "Siglent Technologies,SSG3021X,TEST,3.1.21",
                        ":SWEep:STATe?": "OFF", ":OUTPut?": "1", ":FREQuency?": "1.105E+08", "*ESR?": "0"}

            def __init__(self):
                self.writes = []

            def write(self, command):
                self.writes.append(command)

            def query(self, command):
                return self.settings[command]

        instrument = Instrument()
        self.assertEqual(read_frequency(instrument), 11050)
        self.assertEqual(instrument.writes, [])
        self.assertEqual(read_frequency(instrument, 11050), 11050)
        self.assertEqual(instrument.writes, [":FREQuency 110500000"])
        with self.assertRaisesRegex(ValueError, "读回"):
            read_frequency(instrument, 11051)
        instrument.settings[":SWEep:STATe?"] = "FREQUENCY"
        with self.assertRaisesRegex(ValueError, "扫描"):
            read_frequency(instrument, 11050)
        self.assertEqual(instrument.writes, [":FREQuency 110500000", ":FREQuency 110510000"])

    def test_lab_phase_mode_tells_existing_command_to_set_frequency_only(self):
        from cz_optimizer._experiment_worker import _instrument

        with patch("cz_optimizer.phase_control.set_or_read_phase", return_value=73) as phase, \
                patch("cz_optimizer._experiment_worker.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = '{"frequency_mhz":110.5,"settled":true}'
            setup = {"resource": "USB0::TEST::INSTR", "channel": 2}
            self.assertEqual(_instrument({"phase_setup": setup, "argv": ["frequency.exe"]},
                                         {"frequency_step": 11050, "phase_deg": 73}),
                             {"frequency_mhz": 110.5, "settled": True, "phase_deg": 73})
            phase.assert_called_once_with(setup, 73)
            self.assertEqual(json.loads(run.call_args.kwargs["input"]),
                             {"operation": "set_and_readback", "frequency_mhz": 110.5})

    def test_zero_and_180_readbacks_are_distinct(self):
        with self.assertRaises(ValueError):
            _verified_setting({"frequency_mhz": 110.50, "phase_deg": 0, "settled": True}, (11050, 180))
        self.assertEqual(_verified_setting(
            {"frequency_mhz": 110.50, "phase_deg": 180, "settled": True}, (11050, 180)), (11050, 180))

    def test_lab_phase_alias_resolves_and_only_psk_angle_is_written(self):
        from cz_optimizer.phase_control import resolve_phase_device, read_phase

        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "lab.json"
            config.write_text(json.dumps({
                "format": "rigol-control-configuration", "schema_version": 1,
                "files": {"devices.json": {"schema_version": 1, "devices": [
                    {"name": "420 相位", "kind": "dg4000", "resource": "USB0::1::2::TEST::INSTR"}
                ]}},
            }, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(resolve_phase_device(config, "420相位"), "USB0::1::2::TEST::INSTR")

        class FakeRigol:
            def __init__(self):
                self.writes = []
            def write(self, command):
                self.writes.append(command)
            def query(self, command):
                return {"*IDN?": "RIGOL TECHNOLOGIES,DG4162,TEST,1.0", ":COUP:STAT?": "FREQ:OFF,PHASE:OFF,AMPL:OFF",
                        ":SOUR2:MOD?": "1", ":SOUR2:MOD:TYPE?": "PSK", ":SOUR2:MOD:PSK:SOUR?": "EXT",
                        "*OPC?": "1", ":SOUR2:MOD:PSK:PHAS?": "+1.800000E+02"}[command]
        instrument = FakeRigol()
        self.assertEqual(read_phase(instrument, 2, 180), 180)
        self.assertEqual(instrument.writes, [":SOUR2:MOD:PSK:PHAS 180"])
        with self.assertRaises(ValueError):
            read_phase(instrument, 2, 0)

    def test_readback_must_match_both_parameters_and_be_settled(self):
        expected = (11050, 45)
        self.assertEqual(_verified_setting(
            {"frequency_mhz": "110.50", "phase_deg": 45, "settled": True}, expected), expected)
        for reply in (
            {"frequency_mhz": 110.50, "phase_deg": 44, "settled": True},
            {"frequency_mhz": 110.51, "phase_deg": 45, "settled": True},
            {"frequency_mhz": 110.50, "phase_deg": 45, "settled": False},
            {"frequency_mhz": 110.501, "phase_deg": 45, "settled": True},
        ):
            with self.assertRaises(ValueError):
                _verified_setting(reply, expected)

    def test_archive_requires_fixed_snapshot_and_exact_raw_rows(self):
        report = {
            "automatic_mapping": True,
            "raw_rows": 30,
            "segments": [{"scan_enabled": False, "snapshot_id": "snap", "points": [{"index": 1}],
                          "per_point": 10, "extent_basis": "completed_plan"}],
            "evidence": {
                "experiment": {"run_id": "run", "end_reason": "completed"},
                "session": {"host_capture_complete": True},
                "snapshots": {"snap": {"project": {"shared_variables": {
                    "t_PSK": {"value": 265}, "t_420": {"value": 530}}}}},
            },
        }
        self.assertEqual(_verified_archive(report, "run", 265, 10, 3), 10)
        report["raw_rows"] = 29
        with self.assertRaises(ValueError):
            _verified_archive(report, "run", 265, 10, 3)

    def test_group_counts_are_pooled_with_their_eligible_denominators(self):
        class Curve:
            def __init__(self, successes, eligible):
                self.numerator, self.denominator = [successes], [eligible]

        self.assertEqual(_pool_counts([Curve(2, 2), Curve(3, 8)]), [5, 10])


if __name__ == "__main__":
    unittest.main()


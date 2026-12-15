from threading import Event
import json

import numpy as np

from cz_optimizer.calibration import CalibrationOptions, SimulatedCalibration, run_calibration


def test_mode190_workflow_measures_readout_after_width_and_bell_after_z(tmp_path):
    options = CalibrationOptions(arm_mode=190,
                                 external_frequency_sweep=True, ni_phase_sweep=True)
    report = run_calibration(options, SimulatedCalibration(), tmp_path, Event())
    assert report["status"] == "completed", report
    assert report["arm_mode"] == 190
    assert [step["number"] for step in report["workflow"]] == [5, 6, 7, 8, 4, 9, 10, 11, 12, 13, 14, 15]
    assert report["selection"] == "right_valley_lorentzian"
    assert abs(report["f0_mhz"] - 110.2) < .08
    assert report["readout"]["thresholds"]
    assert report["bell"]["overall"]
    assert all((tmp_path / name).is_file() for name in ("bell-population.svg", "bell-parity.svg", "cz-echo.svg"))
    rows = report["echo"]["rows"]
    assert [(row["depth"], row["no_cz"], row["target"]) for row in rows] == [
        (0, True, "11"), (2, True, "00"), (2, False, "11"),
        (4, False, "11"), (6, False, "11"), (8, False, "11"), (10, False, "11"),
    ]
    assert all(row["success_rate"] <= row["retention"] for row in rows)


def test_right_valley_fit_ignores_low_frequency_neighbor():
    from cz_optimizer.calibration import fit_right_valley

    frequencies = range(10750, 11251, 10)
    left = .75 / (1 + ((np.array(frequencies) - 10748) / 19) ** 2)
    right = .76 / (1 + ((np.array(frequencies) - 11021) / 28) ** 2)
    rows = [{"pair": [round(1000 * (0.97 - l - r)), 1000]} for l, r in zip(left, right)]
    result = fit_right_valley(frequencies, rows)
    assert abs(result["f0_mhz"] - 110.21) <= .03
    assert result["fit_start_mhz"] > 107.5


def test_mode190_count_check_without_thresholds_does_not_claim_occupancy(tmp_path):
    from cz_optimizer.mode190 import check_readout

    options = CalibrationOptions(arm_mode=190, diagnostic_shots=5)
    report = check_readout(options, SimulatedCalibration(), 11000, 90, tmp_path, Event())
    assert report["groups"] == 5
    assert report["rows_per_group"] == 8
    assert "pairs" not in report
    assert "status" not in report
    assert (tmp_path / "arm-check.json").is_file()
    assert not (tmp_path / "calibration.json").exists()


def test_mode190_mandatory_z_and_repeated_psk_change_acquisition(tmp_path):
    class RecordingRig(SimulatedCalibration):
        def __init__(self):
            self.requests = []

        def capture_calibration(self, kind, **kwargs):
            self.requests.append((kind, kwargs))
            return super().capture_calibration(kind, **kwargs)

    options = CalibrationOptions(arm_mode=190, external_frequency_sweep=True, ni_phase_sweep=True,
                                 psk_repeats=3, bo_initial=3, bo_steps=1, bo_extensions=0, rb_seeds=1)
    rig = RecordingRig()
    report = run_calibration(options, rig, tmp_path, Event())
    assert report["status"] == "completed", report
    assert report["z_ns"] > 0
    assert {step["number"]: step["status"] for step in report["workflow"]}[12] == "completed"
    assert (tmp_path / "z-compensation.svg").exists()
    tasks = [request.get("task") for _, request in rig.requests]
    assert "z" in tasks and "local" not in tasks
    assert [request["parameters"]["t_ramsey"] for _, request in rig.requests
            if request.get("task") in ("bell_population", "bell_parity")] == [report["z_ns"]]*2
    scans = [request for kind, request in rig.requests if kind == "相位扫描"]
    assert len(scans) == options.phase_frequency_points
    assert all(request["task"] == "phase_repeat" and request["parameters"]["psk_repeats"] == 3
               and request["axis"] == "cz_psk_deg" for request in scans)
    assert report["phase_repeat_control"]["pair"][1] > 0


def test_mode190_failed_echo_reference_archives_counts_and_skips_deeper_circuits(tmp_path):
    class BadMicrowaveReference(SimulatedCalibration):
        def capture_calibration(self, kind, **kwargs):
            block = super().capture_calibration(kind, **kwargs)
            if kwargs.get("task") == "cz_echo":
                assert kwargs["parameters"] == {"echo_blocks": 0, "no_cz": True}
                for cycle in block["raw_counts"]:
                    cycle[2:7] = [[2] * 24 for _ in range(5)]
            return block

    options = CalibrationOptions(arm_mode=190, external_frequency_sweep=True, ni_phase_sweep=True)
    report = run_calibration(options, BadMicrowaveReference(), tmp_path, Event())
    assert report["status"] == "no_result", report
    assert report["echo"]["status"] == "controls_failed"
    assert len(report["echo"]["rows"]) == 1
    assert report["echo"]["rows"][0]["conditional_success"] == 0
    assert (tmp_path / "cz-characterization.json").is_file()
    assert not (tmp_path / "bell-parity.svg").is_file()


def test_mode190_resume_bell_and_echo_reuses_the_saved_workpoint(tmp_path):
    options = CalibrationOptions(arm_mode=190, external_frequency_sweep=True, ni_phase_sweep=True,
                                 bo_initial=3, bo_steps=1, bo_extensions=0, rb_seeds=1)
    previous = run_calibration(options, SimulatedCalibration(), tmp_path / "original", Event())
    assert previous["status"] == "completed"
    for step, expected in ((9, ["bell_population", "bell_parity"]+["rb"]*6), (10, ["rb"]*6)):
        folder = tmp_path / str(step)
        report = run_calibration(options, SimulatedCalibration(), folder, Event(),
                                 start_step=step, previous=previous)
        assert report["status"] == "completed", report.get("reason")
        calls = [json.loads(line)["task"] for line in (folder / "calibration-measurements.jsonl").read_text(
            encoding="utf-8").splitlines()]
        assert calls == expected
        assert report["readout"] == previous["readout"]
        assert report["rb"]["seed_start"] == previous["rb"]["seed_start"] + 1000*(step-8)
        assert report["rb"]["seed_digest"] != previous["rb"]["seed_digest"]
        assert "P(11|留存)" in (folder/"rb.svg").read_text("utf-8")
        assert "P(11|留存)" in report["rb"]["metrics"]["conditional"]
        assert (folder / "bell-parity.svg").is_file()


def test_mode190_can_rerun_selected_steps_in_workflow_order(tmp_path):
    options = CalibrationOptions(arm_mode=190, external_frequency_sweep=True, ni_phase_sweep=True,
                                 bo_initial=3, bo_steps=1, bo_extensions=0, rb_seeds=1)
    previous = run_calibration(options, SimulatedCalibration(), tmp_path / "original", Event())
    folder = tmp_path / "selected"
    report = run_calibration(options, SimulatedCalibration(), folder, Event(),
                             previous=previous, rerun_steps=(10, 6, 5))
    assert report["status"] == "completed", report.get("reason")
    assert [entry["number"] for entry in report["workflow"] if entry["status"] == "completed"] == [5, 6, 10, 15]
    assert report["echo"] == previous["echo"]
    assert (folder / "cz-echo.svg").is_file()
    requests = [json.loads(line).get("task") for line in (folder / "calibration-measurements.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert "bell_population" not in requests
    assert "cz_echo" in requests
    assert "z_ns" not in report
    opt = report["optimization"]
    assert all([r["blocks"] for r in sample["rows"]] == [1,3,5] for sample in opt["samples"][1:])
    assert [v["x"] for v in opt["validation"]] == [opt["initial"], opt["candidate"], opt["candidate"], opt["initial"]]
    assert all(len(v["rows"]) == 5 for v in opt["validation"])


def test_mode190_echo_phase_recovers_sign_and_runs_after_echo(tmp_path):
    options = CalibrationOptions(arm_mode=190, external_frequency_sweep=True, ni_phase_sweep=True,
                                 bo_initial=3, bo_steps=1, bo_extensions=0, rb_seeds=1, echo_phase_shots=300)
    report = run_calibration(options, SimulatedCalibration(), tmp_path, Event())
    assert report["status"] == "completed", report.get("reason")
    steps = [entry["number"] for entry in report["workflow"]]
    assert steps[-5:] == [11, 12, 13, 14, 15]
    phase = report["echo_phase"]
    assert phase["offset_deg"] > 0
    assert phase["rows"][0]["no_cz"] and not phase["rows"][-1]["no_cz"]
    assert (tmp_path / "cz-echo-phase.svg").is_file()

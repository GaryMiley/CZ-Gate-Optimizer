from threading import Event

import numpy as np

from cz_optimizer.calibration import CalibrationOptions, SimulatedCalibration, run_calibration


def test_mode190_workflow_measures_readout_after_width_and_bell_after_z(tmp_path):
    options = CalibrationOptions(arm_mode=190, resonance_start=10750,
                                 resonance_stop=11250, resonance_step=10,
                                 external_frequency_sweep=True, ni_phase_sweep=True)
    report = run_calibration(options, SimulatedCalibration(), tmp_path, Event())
    assert report["status"] == "completed", report
    assert report["arm_mode"] == 190
    assert [step["number"] for step in report["workflow"]] == [5, 6, 7, 8, 4, 9, 10, 11, 12, 13]
    assert report["selection"] == "right_valley_lorentzian"
    assert abs(report["f0_mhz"] - 110.2) < .08
    assert report["readout"]["thresholds"]
    assert report["bell"]["overall"]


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


def test_mode190_pending_addressing_preserves_bell_and_saves_local_plans(tmp_path):
    import json

    class NoVerifiedAddressing(SimulatedCalibration):
        simulation = False

    options = CalibrationOptions(arm_mode=190, external_frequency_sweep=True, ni_phase_sweep=True)
    report = run_calibration(options, NoVerifiedAddressing(), tmp_path, Event())
    assert report["status"] == "completed"
    assert report["bell"]["overall"]["fidelity"] > .8
    assert report["conditional_ramsey"]["status"] == "pending_addressing"
    assert report["hofmann"]["status"] == "pending_addressing"
    plans = json.loads((tmp_path / "local-gate-plans.json").read_text(encoding="utf-8"))
    assert len(plans["11"]) == 4 * options.local_phase_points
    assert len(plans["12"]) == 8
    assert all(sum(op["gate"] == "CZ" for op in trial["operations"]) == 1 for trial in plans["12"])

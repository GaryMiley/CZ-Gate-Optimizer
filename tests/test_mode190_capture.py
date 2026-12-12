import pytest

from cz_optimizer._experiment_worker import _calibration_counts


def test_mode190_analysis_uses_last_external_row_and_preserves_raw_short_windows():
    recipe = {"kind": "Z 补偿", "axis": None, "values": [], "task": "z"}
    config = {
        "arm_mode": 190,
        "rows_per_cycle": 8,
        "run_id": "run",
        "shots": 2,
        "calibration": recipe,
        "single_channels": [15, 20],
        "pair_channels": [[0, 1]],
        "manual_thresholds": {f"{channel}:{row}": 12 for channel in (0, 1, 15, 20) for row in (1, 7)},
    }
    report = {
        "automatic_mapping": True,
        "evidence": {
            "experiment": {"run_id": "run", "end_reason": "completed"},
            "session": {"host_capture_complete": True},
        },
        "segments": [{"extent_basis": "completed_plan", "scan_enabled": False, "per_point": 2}],
    }
    loaded = [20] * 24
    dark = [0] * 24
    lost = [0] + [20] * 23
    rows = [dark, loaded, dark, dark, dark, dark, dark, lost,
            dark, loaded, dark, dark, dark, dark, dark, loaded]
    lines = [",".join(map(str, row)) for row in rows]

    result = _calibration_counts(lines, 24, report, config)

    assert result["counts"][0]["pair"] == [1, 2]
    assert result["counts"][0]["single"] == [4, 4]
    assert result["raw_counts"] == [rows[:8], rows[8:]]
    assert result["external_thresholds"] == config["manual_thresholds"]
    with pytest.raises(ValueError, match="ARM 190 应收到 16 行"):
        _calibration_counts(lines[:-1], 24, report, config)

    config["calibration"]["task"] = "cz_echo"
    echo = _calibration_counts(lines, 24, report, config)
    assert echo["raw_counts"] == result["raw_counts"]
    assert echo["counts"] == result["counts"]

    config["calibration"]["task"] = "phase_repeat"
    repeat = _calibration_counts(lines, 24, report, config)
    assert repeat["counts"] == result["counts"]
    assert "raw_counts" not in repeat

    config["calibration"]["task"] = "check"
    config["manual_thresholds"] = {}
    diagnostic = _calibration_counts(lines, 24, report, config)
    assert diagnostic["counts"] == []
    assert diagnostic["raw_counts"] == [rows[:8], rows[8:]]
    assert not diagnostic["diagnostics"]

    diagnostic = _calibration_counts(lines[:-1], 24, report, config)
    assert diagnostic["counts"] == []
    assert diagnostic["observed_rows"] == 15
    assert diagnostic["expected_rows"] == 16
    assert diagnostic["diagnostics"]

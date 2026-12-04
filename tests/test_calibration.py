from threading import Event
from zipfile import ZipFile
import json

import pytest

from cz_optimizer._experiment_worker import _calibration_counts
from cz_optimizer.calibration import CalibrationOptions, SimulatedCalibration, run_calibration
from cz_optimizer.hardware import calibration_templates


@pytest.mark.parametrize("native", [False, True])
def test_start_runs_five_steps_and_plots_every_frequency(tmp_path, native):
    rig = SimulatedCalibration()
    options = CalibrationOptions(external_frequency_sweep=native, ni_phase_sweep=native)
    result = run_calibration(options, rig, tmp_path, Event())
    assert result["status"] == "completed", result
    assert [step["name"] for step in result["steps"]] == ["共振", "Rabi", "相位", "脉宽", "Z 补偿"]
    phase = result["steps"][2]
    f1 = round(result["steps"][1]["f1_mhz"] * 100)
    frequencies = [f1 + offset for offset in (5, 10, 15, 20, 25, 30)]
    assert phase["frequencies"] == frequencies
    assert phase["p00_variance"] == min(item["p00_variance"] for item in phase["frequency_statistics"])
    chart = (tmp_path / "phase.svg").read_text(encoding="utf-8")
    assert all(f"{f/100:.2f} MHz" in chart for f in frequencies)
    assert "选中" in chart
    assert result["pulse_ns"] % 5 == 0
    assert result["t_420_ns"] == 2 * result["pulse_ns"]
    assert 110.0 <= result["f0_mhz"] < 110.5
    assert result["z_ns"] % 5 == 0
    assert 110 <= result["z_ns"] <= 160
    expected = {"resonance.svg", "rabi.svg", "phase.svg", "pulse-width.svg", "z-compensation.svg"}
    assert {file.name for file in tmp_path.glob("*.svg")} == expected
    blocks = [json.loads(line) for line in (tmp_path / "calibration-measurements.jsonl").read_text(encoding="utf-8").splitlines()]
    assert blocks[0]["kind"] == "共振粗扫"
    assert {block["kind"] for block in blocks}.isdisjoint({"检查阈值"})
    assert "checks" not in result
    resonance = [block for block in blocks if block["kind"].startswith("共振")]
    if native:
        assert [len(block["values"]) for block in resonance] == [21, 25]
        assert all(block["axis"] == "cz_1013_rf_10khz" for block in resonance)
        sweeps = [block for block in blocks if block["kind"] == "相位扫描"]
        assert [block["frequency"] for block in sweeps] == frequencies
        assert all(block["axis"] == "cz_psk_deg" and block["values"] == list(options.phases)
                   and block["shots"] == options.phase_scan_shots == 50 for block in sweeps)
    assert all(block["pulse"] == 80 for block in resonance)
    assert {b["shots"] for b in resonance if b["kind"] == "共振粗扫"} == {16}
    assert {b["shots"] for b in resonance if b["kind"] == "共振细扫"} == {25}
    rabi = next(b for b in blocks if b["kind"] == "Rabi 扫宽")
    assert rabi["shots"] == 20
    assert rabi["values"] == list(range(5, 506, 25))
    assert result["selection"] == "p00_minimum"
    assert "T1_ns" not in result["steps"][1]


@pytest.mark.parametrize("cutoffs", [(), (13,) * 23, (13,) * 23 + (-1,)])
def test_hardware_requires_valid_fixed_count_cutoffs(cutoffs):
    with pytest.raises(ValueError, match="固定计数阈值"):
        CalibrationOptions(manual_thresholds=cutoffs).validate(require_thresholds=True)
    CalibrationOptions(manual_thresholds=(13,) * 24).validate(require_thresholds=True)


def test_descending_frequency_and_phase_points_keep_the_requested_order(tmp_path):
    options = CalibrationOptions(phase_frequency_start=30, phase_frequency_step=-5,
                                 phase_start=165, phase_step=-15, ni_phase_sweep=True)
    result = run_calibration(options, SimulatedCalibration(), tmp_path, Event())
    assert result["status"] == "completed", result
    f1 = round(result["steps"][1]["f1_mhz"] * 100)
    assert result["steps"][2]["frequencies"] == [f1 + offset for offset in (30, 25, 20, 15, 10, 5)]
    blocks = [json.loads(line) for line in (tmp_path / "calibration-measurements.jsonl").read_text(encoding="utf-8").splitlines()]
    sweeps = [block for block in blocks if block["axis"] == "cz_psk_deg"]
    assert [block["frequency"] for block in sweeps] == result["steps"][2]["frequencies"]
    assert all(block["values"] == list(range(165, -1, -15)) for block in sweeps)


def test_z_package_has_independent_microwaves_and_three_triggers():
    templates = calibration_templates()
    with ZipFile(templates["z"]) as z:
        project = json.loads(z.read("manifest.json"))["sequence"]
    enabled = {stage["name"]: stage for stage in project["stages"] if stage["enabled"]}
    assert enabled["MW1"]["shared_bindings"]["duration_ns"] == "t_microwave_quarter"
    assert enabled["MW2"]["shared_bindings"]["duration_ns"] == "t_microwave_1_4pi"
    assert enabled["PHASE"]["shared_bindings"]["duration_ns"] == "t_ramsey"
    assert "BLOW_AWAY" in enabled
    assert [name for name in enabled if name.startswith("DETECT_")] == ["DETECT_1", "DETECT_2", "DETECT_3"]
    assert not any(block["enabled"] for block in project["repeat_blocks"])


def test_stop_is_archived_without_claiming_work_point(tmp_path):
    stop = Event()
    stop.set()
    result = run_calibration(CalibrationOptions(), SimulatedCalibration(), tmp_path, stop)
    assert result["status"] == "manual_stop"
    assert "pulse_ns" not in result
    assert (tmp_path / "calibration.json").is_file()


def test_only_measured_stages_have_plots_after_stop(tmp_path):
    stop = Event()

    def after_step(result):
        if len(result["steps"]) == 2:
            stop.set()

    result = run_calibration(CalibrationOptions(), SimulatedCalibration(), tmp_path, stop, checkpoint=after_step)
    assert result["status"] == "manual_stop"
    assert {file.name for file in tmp_path.glob("*.svg")} == {"resonance.svg", "rabi.svg"}


def test_resume_reuses_only_the_completed_prefix(tmp_path):
    class FailingPhase(SimulatedCalibration):
        def capture_calibration(self, kind, **request):
            if kind == "相位扫描":
                raise RuntimeError("NI 未收到触发")
            return super().capture_calibration(kind, **request)

    options = CalibrationOptions(ni_phase_sweep=True)
    first = tmp_path / "first"
    failed = run_calibration(options, FailingPhase(), first, Event())
    assert failed["status"] == "fault" and failed["active_step"] == 3
    assert failed["step_elapsed"] >= 0
    assert all(step["elapsed"] >= 0 for step in failed["steps"])
    previous = json.loads((first / "calibration.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="第 3 步.*结果"):
        run_calibration(options, SimulatedCalibration(), tmp_path / "skip", Event(),
                        start_step=4, previous=previous)
    assert not (tmp_path / "skip").exists()
    resumed_dir = tmp_path / "resumed"
    resumed = run_calibration(options, SimulatedCalibration(), resumed_dir, Event(),
                              start_step=3, previous=previous)
    assert resumed["status"] == "completed", resumed
    assert resumed["steps"][0]["source_run"] == str(first)
    assert resumed["steps"][1]["elapsed"] == previous["steps"][1]["elapsed"]
    assert (resumed_dir / "rabi.svg").read_bytes() == (first / "rabi.svg").read_bytes()
    raw = (resumed_dir / "calibration-measurements.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(raw[0])["kind"] == "相位扫描"
    assert all(not json.loads(line)["kind"].startswith(("Rabi", "共振")) for line in raw)
    assert json.loads((first / "calibration.json").read_text(encoding="utf-8")) == previous

    def unavailable():
        raise RuntimeError("串口未连接")

    retry = run_calibration(options, unavailable, tmp_path / "retry", Event(), start_step=2, previous=resumed)
    assert retry["status"] == "fault" and retry["active_step"] == 2
    assert [s["name"] for s in retry["steps"]] == ["共振"]
    assert retry["steps"][0]["source_run"] == str(first)


def test_phase_without_valid_single_atom_result_cannot_be_reused(tmp_path):
    class MissingSingles(SimulatedCalibration):
        def capture_calibration(self, kind, **request):
            response = super().capture_calibration(kind, **request)
            if kind == "相位扫描":
                for row in response["counts"]:
                    row["single"] = [0, 0]
            return response

    result = run_calibration(CalibrationOptions(), MissingSingles(), tmp_path, Event())
    assert result["status"] == "no_result"
    assert len(result["steps"]) == 2
    assert (tmp_path / "phase.svg").is_file()


@pytest.mark.parametrize("configured,expected", [(125, 125), (0, 85)])
def test_resonance_uses_override_or_shared_width(tmp_path, configured, expected):
    rig = SimulatedCalibration()
    rig.resonance_pulse_ns = 85
    options = CalibrationOptions(resonance_pulse_ns=configured)
    run_calibration(options, rig, tmp_path, Event())
    raw = (tmp_path / "calibration-measurements.jsonl").read_text(encoding="utf-8").splitlines()
    blocks = [json.loads(line) for line in raw]
    assert {b["pulse"] for b in blocks if b["kind"].startswith("共振")} == {expected}


def test_bundled_excitation_sequence_uses_archived_psk_addr():
    path = calibration_templates()["excitation"]
    with ZipFile(path) as bundle:
        sequence = json.loads(bundle.read("manifest.json"))["sequence"]
    enabled = {s["name"]: s for s in sequence["stages"] if s["enabled"]}
    stage = enabled["PSK_addr"]
    assert "PSK" not in enabled
    assert stage["template_params"]["outputs"]["Rydberg_addr"] == "Rydberg_addr"
    assert sequence["shared_variables"]["t_420"]["value"] == 80


def test_native_scan_determines_counts_from_sealed_round_order():
    target = "shared_variables.t_ramsey.value"
    points = [{"index": i, "values": {target: value}} for i, value in enumerate((5, 25), 1)]
    report = {"automatic_mapping": True,
              "evidence": {"experiment": {"run_id": "z", "end_reason": "completed"},
                           "session": {"host_capture_complete": True}},
              "segments": [{"extent_basis": "completed_plan", "scan_enabled": True,
                            "per_point": 1, "table_repeats": 2, "points": points}]}
    config = {"run_id": "z", "shots": 2, "calibration": {"values": [5, 25], "axis": "t_ramsey", "kind": "Z 补偿"},
              "single_channels": [15, 20], "pair_channels": [[0, 1]],
              "manual_thresholds": {f"{ch}:{row}": 12 for ch in (0, 1, 15, 20) for row in (1, 2)}}
    both = ",".join(["20"] * 24)
    odd = ",".join(["0"] + ["20"] * 23)
    lines = [both, both, odd, both, both, both] * 2
    buckets = _calibration_counts(lines, 24, report, config)["counts"]
    assert [b["odd"] for b in buckets] == [[2, 2], [0, 2]]
    assert [b["pair"] for b in buckets] == [[0, 2], [2, 2]]
    config["pair_channels"] += [[5, 6], [10, 11]]
    config["manual_thresholds"].update({f"{ch}:{r}": 12 for ch in (5, 6, 10, 11) for r in (1, 2)})
    buckets = _calibration_counts(lines, 24, report, config)["counts"]
    assert [b["pair"] for b in buckets] == [[4, 6], [6, 6]]
    assert [p["pair"] for p in buckets[0]["pairs"]] == [[0, 2], [2, 2], [2, 2]]
    with pytest.raises(ValueError, match="应收到 12 行"):
        _calibration_counts(lines[:-1], 24, report, config)

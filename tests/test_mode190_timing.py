"""Offline checks against the installed FPGA SDK and bundled MODE 190 templates."""
from pathlib import Path

import pytest

from cz_optimizer._experiment_worker import _prepare_control


ROOT = Path(__file__).resolve().parents[1]
SDK_SOURCE = ROOT / "local-setup/vendor/FPGA_python_control_v0.3.50/src"
PROJECT = ROOT / "local-setup/stages/ARMTEST-201147-project.json"
VARIABLES = ROOT / "local-setup/stages/ARMTEST.fvars.json"


@pytest.fixture
def compile_recipe(monkeypatch):
    if not (SDK_SOURCE.is_dir() and PROJECT.is_file() and VARIABLES.is_file()):
        pytest.skip("offline FPGA SDK and example project are not available")
    monkeypatch.syspath_prepend(str(SDK_SOURCE))

    def compile_one(sequence, task, parameters, axis=None, values=None):
        config = {
            "project": str(PROJECT), "sequence": str(ROOT / "cz_optimizer/sequences" / sequence),
            "variables": str(VARIABLES), "arm_mode": 190,
            "calibration": {"kind": "相位扫描", "blow": False, "axis": axis,
                            "values": values or [], "task": task, "parameters": parameters},
        }
        control, _ = _prepare_control(config, 190, 3)
        _, cycle = control.preview_cycle()
        return control.snapshot(), cycle

    return compile_one


def active_intervals(cycle, channel):
    from fpga_python_control.constants import TICK_NS
    from fpga_python_control.waveform_timeline import InstructionTimeline

    timeline = InstructionTimeline(cycle)
    bit = 1 << cycle.ttl_bit_assignments[channel]
    intervals = []
    for start, end, mask, _ in timeline.spans(0, timeline.root.ticks):
        if mask & bit:
            if intervals and intervals[-1][1] == start * TICK_NS:
                intervals[-1] = (intervals[-1][0], end * TICK_NS)
            else:
                intervals.append((start * TICK_NS, end * TICK_NS))
    return intervals


def after_load_intervals(cycle, channel):
    # Preserve the original loading preamble and check the coherent body only.
    readouts = active_intervals(cycle, "BZ_trigger")
    return [(start, end) for start, end in active_intervals(cycle, channel)
            if readouts[1][1] <= start and end <= readouts[-1][0]]


def test_phase_repeat_keeps_only_one_instrument_trigger_and_matches_dark_control(compile_recipe):
    file = "CZ190_P00_5short.fseq"
    for axis, values in ((None, []), ("cz_psk_deg", [30, 45])):
        _, driven = compile_recipe(file, "phase_repeat", {"psk_repeats": 3}, axis=axis, values=values)
        _, dark = compile_recipe(file, "phase_repeat", {"psk_repeats": 3, "no_cz": True}, axis=axis, values=values)
        assert len(after_load_intervals(driven, "Rydberg_420")) == 6
        assert len(after_load_intervals(driven, "Rydberg_1013")) == 3
        assert not after_load_intervals(dark, "Rydberg_420")
        assert not after_load_intervals(dark, "Rydberg_1013")
        assert active_intervals(driven, "dipole") == active_intervals(dark, "dipole")
        assert active_intervals(driven, "Rydberg_420_PSK") == active_intervals(dark, "Rydberg_420_PSK")
        assert active_intervals(driven, "frequency_scan") == active_intervals(dark, "frequency_scan")
        assert len(active_intervals(driven, "frequency_scan")) == bool(axis)


def test_cz_echo_keeps_five_preparations_and_day_microwave_widths(compile_recipe):
    file = "CZ190_BELL_POPULATION_5short.fseq"
    for depth in (0, 1, 3, 5):
        model, driven = compile_recipe(file, "cz_echo", {"echo_blocks": depth})
        variables = model.shared_variables
        expected_widths = [variables["t_microwave_3_2pi"].value,
                           *([variables["t_microwave_half"].value] * depth),
                           variables["t_microwave_quarter"].value]
        microwaves = active_intervals(driven, "microwave")
        assert [end - start for start, end in microwaves] == expected_widths * 5
        assert len(after_load_intervals(driven, "Rydberg_420")) == 2 * 2 * depth * 5
        assert len(after_load_intervals(driven, "Rydberg_1013")) == 2 * depth * 5
        assert not active_intervals(driven, "frequency_scan")
        trap = active_intervals(driven, "dipole")
        assert all(any(a <= start and end <= b for a, b in trap) for start, end in microwaves)

    _, driven = compile_recipe(file, "cz_echo", {"echo_blocks": 1})
    _, dark = compile_recipe(file, "cz_echo", {"echo_blocks": 1, "no_cz": True})
    assert not after_load_intervals(dark, "Rydberg_420")
    assert not after_load_intervals(dark, "Rydberg_1013")
    for channel in ("dipole", "microwave", "BZ_trigger"):
        assert active_intervals(dark, channel) == active_intervals(driven, channel)


def test_echo_phase_analyzers_keep_equal_cycle_and_use_global_420_only(compile_recipe):
    file = "CZ190_BELL_POPULATION_5short.fseq"
    params = {"echo_blocks": 1, "analysis_z_ns": 165}
    project, plus = compile_recipe(file, "cz_echo", {**params, "analysis_axis": "plus"})
    _, minus = compile_recipe(file, "cz_echo", {**params, "analysis_axis": "minus"})
    _, dark = compile_recipe(file, "cz_echo", {**params, "analysis_axis": "plus", "no_cz": True})
    assert len(after_load_intervals(plus, "Rydberg_420")) == 25
    assert [end-start for start, end in after_load_intervals(dark, "Rydberg_420")] == [165] * 5
    assert not after_load_intervals(dark, "Rydberg_1013")
    widths = [project.shared_variables[key].value for key in ("t_microwave_1_4pi", "t_microwave_quarter")]
    for circuit, duration in ((plus, widths[0]), (minus, sum(widths))):
        pulses = active_intervals(circuit, "microwave")
        assert [end-start for start, end in pulses[2::3]] == [duration] * 5
    assert active_intervals(plus, "BZ_trigger") == active_intervals(minus, "BZ_trigger")


def test_bell_requires_z_and_keeps_parity_analysis(compile_recipe):
    file = "CZ190_BELL_PARITY_5short.fseq"
    for params in ({}, {"t_ramsey": 0}):
        with pytest.raises(ValueError, match="t_ramsey"):
            compile_recipe(file, "bell_parity", params, axis="Z_phi_scan", values=[725])
    _, compiled = compile_recipe(file, "bell_parity", {"t_ramsey": 220}, axis="Z_phi_scan", values=[725])
    pulses = after_load_intervals(compiled, "Rydberg_420")
    assert len(pulses) == 4 * 5
    assert sum(end - start == 725 for start, end in pulses) == 5
    assert sum(end - start == 220 for start, end in pulses) == 5


@pytest.mark.parametrize("d", range(6))
def test_global_rb(compile_recipe, d):
    from cz_optimizer.rb import circuit
    p = circuit(d, 195000+d*100)
    _, cycle = compile_recipe("CZ190_BELL_POPULATION_5short.fseq", "rb",
                              dict(gates=p["gates"], layers=d, t_ramsey=350))
    assert len(after_load_intervals(cycle, "microwave")) == 22*5
    assert len(after_load_intervals(cycle, "Rydberg_1013")) == 5*p["n"]
    assert len(after_load_intervals(cycle, "Rydberg_420")) == 5*(
        sum(bool(t) for r in p["gates"] for t in r["z_ns"])+3*p["n"])
    assert not active_intervals(cycle, "frequency_scan")

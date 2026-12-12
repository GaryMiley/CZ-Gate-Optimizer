import numpy as np
import pytest

from cz_optimizer.characterization import (
    bell_result,
    conditional_ramsey_result,
    conditional_ramsey_settings,
    fit_readout_thresholds,
    hofmann_result,
    hofmann_settings,
    logical_counts,
)


def frame(inner, *, alive=True):
    counts = np.zeros((8, 24), dtype=int)
    counts[1, :2] = 100
    counts[2:7, :2] = inner
    counts[7, :2] = 100 if alive else 0
    return counts


def test_calibration_thresholds_and_interleaved_population_with_loss():
    external = [20] * 24
    bright = [frame([12, 18]), frame([16, 22])]
    dark = [frame([1, 2]), frame([3, 4]), frame([17, 22], alive=False)]
    thresholds = fit_readout_thresholds(bright, dark, external, [0, 1])
    assert 3 <= thresholds[0] < 12
    assert 4 <= thresholds[1] < 18
    points = logical_counts(
        [frame([1, 20]), frame([20, 0]), frame([0, 0], alive=False), frame([20, 20])],
        [(0, 1)],
        external,
        thresholds,
        points=2,
    )
    assert points[0]["population"] == [0, 5, 0, 0]
    assert (points[0]["loaded"], points[0]["retained"], points[0]["readouts"]) == (2, 1, 5)
    assert points[1]["population"] == [0, 0, 5, 5]
    assert points[1]["per_pair"][0]["pair"] == [0, 1]


def test_calibration_does_not_guess_missing_or_inverted_states():
    with pytest.raises(ValueError, match="0"):
        fit_readout_thresholds([frame([0, 1])], [frame([5, 6])], [20] * 24, [0])


def gate_matrix(operation):
    i = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1, -1])
    gate = operation["gate"]
    if gate == "CZ":
        return np.diag([1, 1, 1, -1])
    if gate == "CZ_IDLE":
        return np.eye(4)
    angle = np.deg2rad(operation["angle_deg"])
    rotation = np.cos(angle / 2) * i - 1j * np.sin(angle / 2) * (x if gate == "X" else z)
    if gate == "X":
        return np.kron(rotation, rotation)
    return np.kron(rotation, i) if operation["site"] == "A" else np.kron(i, rotation)


def simulate(operations):
    state = np.eye(4, dtype=complex)[3]
    for operation in operations:
        state = gate_matrix(operation) @ state
    return np.abs(state) ** 2


def test_all_eight_single_cz_hofmann_settings_match_ideal_measurement():
    settings = hofmann_settings()
    assert {setting["basis"] for setting in settings} == {"ZX", "XZ"}
    assert len(settings) == 8
    for setting in settings:
        operations = setting["operations"]
        assert sum(op["gate"] == "CZ" for op in operations) == 1
        assert simulate(operations)[setting["expected"]] == pytest.approx(1)
    results = {}
    for setting in settings:
        population = [0] * 4
        population[setting["expected"]] = 5
        results[setting["id"]] = {"population": population, "readouts": 5, "loaded": 2, "retained": 1}
    result = hofmann_result(results)
    assert result["conditional_truth"]["ZX"] == 1
    assert result["truth"]["ZX"] == 0.5
    assert result["process_fidelity_bounds"] == [0.0, 0.5]


def test_ramsey_branches_wrap_cz_once_and_show_half_period_shift():
    settings = conditional_ramsey_settings([0, 180])
    assert len(settings) == 8
    probabilities = {}
    for setting in settings:
        pop = simulate(setting["operations"])
        assert sum(pop[2 * setting["control"]:2 * setting["control"] + 2]) == pytest.approx(1)
        probabilities[(setting["control"], setting["with_cz"], setting["phase_deg"])] = pop[1] + pop[3]
    assert probabilities[0, False, 0] == pytest.approx(probabilities[0, True, 0])
    assert abs(probabilities[1, False, 0] - probabilities[1, True, 0]) == pytest.approx(1)


def test_ramsey_fit_subtracts_each_configuration_matched_reference():
    phases = [0, 45, 90, 135, 180, 225, 270, 315]
    points = {}
    for setting in conditional_ramsey_settings(phases):
        probability = simulate(setting["operations"])
        points[setting["id"]] = {
            "population": (probability * 10000).round().astype(int).tolist(),
            "loaded": 20, "retained": 20,
        }
    result = conditional_ramsey_result(points, phases)
    assert abs(result["conditional_phase_deg"]) == pytest.approx(180)
    assert result["distance_from_pi_deg"] == pytest.approx(0)
    assert result["curves"]["0:0"]["contrast"] == pytest.approx(1, abs=1e-4)


def test_bell_reports_target_phase_not_just_contrast():
    phases = [0, 45, 90, 135]
    population = {"population": [50, 0, 0, 50], "retained": 20, "loaded": 25}
    parity = [{"population": row} for row in ([0, 50, 50, 0], [25] * 4, [50, 0, 0, 50], [25] * 4)]
    actual = bell_result(population, parity, phases)
    assert actual["fidelity"] == pytest.approx(1)
    assert actual["retention"] == 0.8
    inverted = bell_result(population, parity[2:] + parity[:2], phases)
    assert inverted["fidelity"] == pytest.approx(0)
    assert inverted["contrast"] == pytest.approx(1)


@pytest.mark.parametrize("bright_state", [0, 1])
def test_bell_readout_estimate_corrects_each_pair_before_pooling(bright_state):
    from cz_optimizer.characterization import bell_readout_correction

    phases = [0, 45, 90, 135]
    pairs = [(0, 1), (2, 3)]
    error_rates = [(0.10, 0.20), (0.15, 0.05), (0.22, 0.12), (0.08, 0.10)]
    responses = [np.array([[1 - up, down], [up, 1 - down]]) for up, down in error_rates]
    channels = {
        str(channel): dict(zip(("false_bright_rate", "false_dark_rate"),
                               (up, down) if bright_state else (down, up), strict=True))
        for channel, (up, down) in enumerate(error_rates)
    }

    def counts(population):
        per_pair = []
        for (first, second), trials in zip(pairs, [20000, 60000], strict=True):
            detected = np.kron(responses[first], responses[second]) @ population
            per_pair.append({"pair": [first, second], "population": np.rint(detected * trials).astype(int).tolist(),
                             "loaded": trials // 4, "retained": trials // 5})
        return {"population": np.sum([row["population"] for row in per_pair], axis=0).tolist(),
                "loaded": sum(row["loaded"] for row in per_pair), "retained": sum(row["retained"] for row in per_pair),
                "per_pair": per_pair}

    population = counts([0.5, 0, 0, 0.5])
    parity = [counts(values) for values in ([0, .5, .5, 0], [.25] * 4, [.5, 0, 0, .5], [.25] * 4)]
    direct = bell_result(population, parity, phases)
    corrected = bell_readout_correction(population, parity, phases,
                                        {"bright_state": bright_state, "channels": channels})
    assert corrected["assessment"] == "factorized_readout_estimate"
    assert direct["fidelity"] < .8
    assert corrected["overall"]["population"] == pytest.approx([.5, 0, 0, .5], abs=1e-4)
    assert corrected["overall"]["fidelity"] == pytest.approx(1, abs=1e-4)
    assert corrected["overall"]["retention"] == direct["retention"] == .8
    assert [row["pair"] for row in corrected["per_pair"]] == [list(pair) for pair in pairs]

    channels.pop("2")
    assert bell_readout_correction(population, parity, phases,
                                   {"bright_state": bright_state, "channels": channels}) is None


def test_bell_and_echo_plots_render_separate_axes(tmp_path):
    from xml.etree import ElementTree

    from cz_optimizer.calibration_plot import MODE190_EXTRA_PLOT_PAGES, PLOT_PAGES, bell_plots, echo_phase_plot, echo_plot

    phases = [0, 45, 90, 135]
    population = {"population": [45, 5, 5, 45], "retained": 20, "loaded": 25}
    parity = [{"population": row} for row in ([5, 45, 45, 5], [25] * 4, [45, 5, 5, 45], [25] * 4)]
    direct = bell_result(population, parity, phases)
    correction = dict(direct, population=[.49, .01, .01, .49], even_population=.98)
    bell_plots(tmp_path, direct, phases, correction=correction,
               pop_intervals=[[.40, .50], [.01, .09], [.01, .09], [.4, .5]],
               parity_intervals=[[-.9, -.7], None, [.7, .9], None])
    echo_plot(tmp_path / "cz-echo.svg",
              [{"depth": 0, "no_cz": True, "success_rate": .95, "retention": .99},
               {"depth": 2, "success_rate": .83, "retention": .94, "success_interval": [.79, .87]},
               {"depth": 2, "no_cz": True, "success_rate": .90, "retention": .97}])
    echo_phase_plot(tmp_path / "cz-echo-phase.svg",
                    {"offset_deg": 4.0, "interval_deg": [1.0, 7.0], "direction": "高于 180°",
                     "rows": [{"no_cz": flag, "parity": value, "parity_interval": None}
                              for flag, value in ((True, 0.), (True, 0.), (False, -.07), (False, .07))]})

    assert len(PLOT_PAGES) == 5
    paths = {title: tmp_path / name for title, name in MODE190_EXTRA_PLOT_PAGES[:4]}
    text = {title: " ".join(ElementTree.parse(path).getroot().itertext()) for title, path in paths.items()}
    assert "|00⟩" in text["Bell 布居"] and "读出校正" in text["Bell 布居"]
    assert "-100%" in text["Bell 宇称"] and "读出校正" in text["Bell 宇称"]
    assert "误差条按实验循环重采样" in text["Bell 宇称"]
    assert "双原子留存" in text["双 CZ 回波"] and "总 CZ 次数" in text["双 CZ 回波"]
    assert "无激发对照留存" in text["双 CZ 回波"]
    assert "Z+X" in text["回波相位诊断"] and "+4.0°" in text["回波相位诊断"]

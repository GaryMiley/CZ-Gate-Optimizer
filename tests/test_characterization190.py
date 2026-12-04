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

"""Analysis and logical circuits for the eight-row MODE 190 protocol."""

from math import atan2, degrees, hypot

import numpy as np
from scipy.optimize import minimize


def _raw_counts(raw):
    frames = np.asarray(raw)
    if frames.ndim != 3 or frames.shape[1:] != (8, 24):
        raise ValueError("MODE 190 数据须为每次装载 8 行、每行 24 通道")
    if not frames.size or frames.dtype.kind not in "iu" or np.any(frames < 0):
        raise ValueError("MODE 190 数据须包含完整的非负整数计数")
    return frames


def _threshold(thresholds, channel):
    try:
        value = thresholds[channel]
    except KeyError:
        value = thresholds.get(str(channel))
    except IndexError:
        value = None
    if value is None or not np.isfinite(value) or value < 0 or int(value) != value:
        raise ValueError(f"通道 {channel:02d} 缺少有效的计数阈值")
    return int(value)


def _channel(channel):
    if int(channel) != channel or not 0 <= channel < 24:
        raise ValueError(f"无效的计数通道 {channel}")
    return int(channel)


def _surviving_channel(frames, threshold, channel):
    loaded = frames[:, 1, channel] > threshold
    retained = loaded & (frames[:, 7, channel] > threshold)
    return frames[retained, 2:7, channel].ravel(), int(loaded.sum()), int(retained.sum())


def readout_calibration(bright, dark, external_thresholds, channels):
    """Fit per-site cuts using labelled preparations with a surviving atom."""
    bright_frames, dark_frames = _raw_counts(bright), _raw_counts(dark)
    channels = [_channel(channel) for channel in channels]
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("内态校准须指定互不重复的目标通道")
    thresholds, diagnostics = {}, {}
    for channel in channels:
        external = _threshold(external_thresholds, channel)
        bright_data, bright_loaded, bright_n = _surviving_channel(bright_frames, external, channel)
        dark_data, dark_loaded, dark_n = _surviving_channel(dark_frames, external, channel)
        if not bright_n or not dark_n:
            raise ValueError(f"通道 {channel:02d} 缺少亮态或暗态的有效装载参考")
        bright_data.sort()
        dark_data.sort()
        bright_mid, dark_mid = np.median(bright_data), np.median(dark_data)
        if bright_mid <= dark_mid:
            raise ValueError(f"通道 {channel:02d} 的亮暗态计数顺序异常")
        midpoint = int((bright_mid + dark_mid) // 2)
        cuts = np.union1d(np.union1d(bright_data, dark_data), [midpoint])
        false_dark = np.searchsorted(bright_data, cuts, side="right")
        false_bright = dark_data.size - np.searchsorted(dark_data, cuts, side="right")
        errors = false_dark * dark_data.size + false_bright * bright_data.size
        best = np.flatnonzero(errors == errors.min())
        index = best[np.argmin(np.abs(cuts[best] - midpoint))]
        thresholds[channel] = int(cuts[index])
        diagnostics[channel] = {
            "bright_loaded": bright_loaded, "bright_retained": bright_n,
            "dark_loaded": dark_loaded, "dark_retained": dark_n,
            "bright_readouts": int(bright_data.size), "dark_readouts": int(dark_data.size),
            "false_dark": int(false_dark[index]), "false_bright": int(false_bright[index]),
            "false_dark_rate": float(false_dark[index] / bright_data.size),
            "false_bright_rate": float(false_bright[index] / dark_data.size),
        }
    return {"thresholds": thresholds, "channels": diagnostics}


def fit_readout_thresholds(bright, dark, external_thresholds, channels):
    return readout_calibration(bright, dark, external_thresholds, channels)["thresholds"]


def logical_counts(raw_counts, pairs, external_thresholds, inner_thresholds, points=1, *, bright_state=1):
    """Assign states to the five short windows and keep physical loss separate."""
    frames = _raw_counts(raw_counts)
    if type(points) is not int or points < 1 or len(frames) % points:
        raise ValueError("内态采集组数与扫描点数不匹配")
    if bright_state not in (0, 1):
        raise ValueError("内态亮计数须映射到 0 或 1")
    pairs = [tuple(_channel(channel) for channel in pair) for pair in pairs]
    if not pairs or any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs):
        raise ValueError("内态分析须指定由两个不同通道组成的原子对")
    cuts = {
        pair: (
            [_threshold(external_thresholds, channel) for channel in pair],
            [_threshold(inner_thresholds, channel) for channel in pair],
        )
        for pair in pairs
    }
    output = []
    for point in range(points):
        samples = frames[point::points]
        per_pair = []
        for pair in pairs:
            external, inner = cuts[pair]
            loaded = (samples[:, 1][:, pair] > external).all(axis=1)
            retained = loaded & (samples[:, 7][:, pair] > external).all(axis=1)
            states = samples[retained, 2:7][:, :, pair] > inner
            if bright_state == 0:
                states = ~states
            codes = 2 * states[:, :, 0] + states[:, :, 1]
            population = np.bincount(codes.ravel(), minlength=4).tolist()
            per_pair.append({
                "pair": list(pair), "loaded": int(loaded.sum()), "retained": int(retained.sum()),
                "population": population, "readouts": sum(population),
            })
        output.append({
            "shots": len(samples), "per_pair": per_pair,
            "loaded": sum(pair["loaded"] for pair in per_pair),
            "retained": sum(pair["retained"] for pair in per_pair),
            "population": [sum(pair["population"][i] for pair in per_pair) for i in range(4)],
            "readouts": sum(pair["readouts"] for pair in per_pair),
        })
    return output


def _gx(angle):
    return {"gate": "X", "angle_deg": angle}


def _z(site, angle):
    return {"gate": "Z", "site": site, "angle_deg": angle}


def _local_x(site, angle):
    """Refocus the global X drive on the other member of the pair."""
    other = "B" if site == "A" else "A"
    phase_flip = _z(other, 180)
    return [_gx(angle / 2), phase_flip, _gx(angle / 2), phase_flip.copy()]


def _hadamard(site):
    return [_z(site, 90), *_local_x(site, 90), _z(site, 90)]


def conditional_ramsey_settings(phases_deg):
    """Four matched branches per analysis phase, from optical preparation |11>."""
    settings = []
    for control in (0, 1):
        for with_cz in (False, True):
            for phase in phases_deg:
                phase = float(phase)
                settings.append({
                    "id": f"{control}:{int(with_cz)}:{phase:g}",
                    "control": control, "with_cz": with_cz, "phase_deg": phase,
                    "operations": [
                        *([] if control else _local_x("A", 180)),
                        *_local_x("B", 90),
                        {"gate": "CZ" if with_cz else "CZ_IDLE"},
                        _z("B", phase), *_local_x("B", 90),
                    ],
                })
    return settings


def hofmann_settings():
    """Eight single-CZ trials from |11>, measured in complementary bases."""
    settings = []
    for basis in ("ZX", "XZ"):
        x_site = ("A", "B")[basis.index("X")]
        for first in (0, 1):
            for second in (0, 1):
                operations = []
                for bit, site in zip((first, second), ("A", "B"), strict=True):
                    if bit == 0:
                        operations.extend(_local_x(site, 180))
                operations.extend([*_hadamard(x_site), {"gate": "CZ"}, *_hadamard(x_site)])
                expected = 2 * first + (first ^ second) if basis == "ZX" else 2 * (first ^ second) + second
                settings.append({
                    "id": f"{basis}:{first}{second}", "basis": basis, "input": [first, second],
                    "expected": expected, "operations": operations,
                })
    return settings


def hofmann_result(points_by_id):
    """Count losses against the unconditional (loss-flagged) truth tables."""
    truth, conditional, retention, rows = {}, {}, {}, {}
    for setting in hofmann_settings():
        identity = setting["id"]
        point = points_by_id[identity]
        loaded, retained = point["loaded"], point["retained"]
        if not loaded or not 0 <= retained <= loaded:
            raise ValueError(f"真值表 {identity} 缺少双装载数据")
        measured = point["readouts"]
        succeeded = point["population"][setting["expected"]]
        conditional_rate = succeeded / measured if measured else None
        rows[identity] = {
            "conditional": conditional_rate,
            "unconditional": (conditional_rate or 0) * retained / loaded,
            "retention": retained / loaded,
            "loaded": loaded, "retained": retained, "readouts": measured, "correct": succeeded,
        }
    for basis in ("ZX", "XZ"):
        table = [row for name, row in rows.items() if name.startswith(basis)]
        truth[basis] = sum(row["unconditional"] for row in table) / 4
        retention[basis] = sum(row["retention"] for row in table) / 4
        conditional[basis] = (
            sum(row["conditional"] for row in table) / 4
            if all(row["conditional"] is not None for row in table) else None
        )
    a, b = truth["ZX"], truth["XZ"]
    return {
        "settings": rows, "truth": truth, "conditional_truth": conditional, "retention": retention,
        "process_fidelity_bounds": [max(0.0, a + b - 1.0), min(a, b)],
    }


def _fit_harmonic(phases_deg, levels, weights, harmonic):
    angles = np.deg2rad(np.asarray(phases_deg, dtype=float)) * harmonic
    weights = np.asarray(weights, dtype=float)
    levels = np.asarray(levels, dtype=float)
    finite = (weights > 0) & np.isfinite(angles) & np.isfinite(levels)
    if finite.sum() < 3:
        raise ValueError("至少需要三个有效的分析相位")
    x = np.column_stack((np.ones(finite.sum()), np.cos(angles[finite]), np.sin(angles[finite])))
    weight = np.sqrt(weights[finite])
    coefficients, _, rank, _ = np.linalg.lstsq(x * weight[:, None], levels[finite] * weight, rcond=None)
    if rank < 3:
        raise ValueError("分析相位覆盖不足，无法分辨相位和对比度")
    return [float(value) for value in coefficients]


def conditional_ramsey_result(points_by_id, phases_deg):
    """Fit all four branches and subtract the matched no-CZ phase drift."""
    phases = [float(phase) for phase in phases_deg]
    curves = {}
    for control in (0, 1):
        for with_cz in (False, True):
            branch = f"{control}:{int(with_cz)}"
            points = [points_by_id[f"{branch}:{phase:g}"] for phase in phases]
            weights = [sum(point["population"]) for point in points]
            levels = [
                (pop[1] + pop[3]) / count if count else float("nan")
                for pop, count in zip((point["population"] for point in points), weights, strict=True)
            ]
            offset, cosine, sine = _fit_harmonic(phases, levels, weights, harmonic=1)
            amplitude = hypot(cosine, sine)
            if amplitude < 1e-10:
                raise ValueError(f"Ramsey 分支 {branch} 近似平坦，无法确定相位")
            loaded = sum(point["loaded"] for point in points)
            retained = sum(point["retained"] for point in points)
            control_start = 2 * control
            expected_control = sum(sum(point["population"][control_start:control_start+2]) for point in points)
            curves[branch] = {
                "phase_deg": degrees(atan2(sine, cosine)), "contrast": 2 * amplitude, "offset": offset,
                "retention": retained / loaded if loaded else None,
                "control_match": expected_control / sum(weights),
                "loaded": loaded, "retained": retained, "readouts": sum(weights),
                "levels": [value if np.isfinite(value) else None for value in levels],
            }

    def wrap(phase):
        return (phase + 180) % 360 - 180

    phase_a0 = wrap(curves["0:1"]["phase_deg"] - curves["0:0"]["phase_deg"])
    phase_a1 = wrap(curves["1:1"]["phase_deg"] - curves["1:0"]["phase_deg"])
    conditional = wrap(phase_a1 - phase_a0)
    return {
        "phases_deg": phases, "curves": curves, "a0_phase_deg": phase_a0, "a1_phase_deg": phase_a1,
        "conditional_phase_deg": conditional, "distance_from_pi_deg": 180 - abs(conditional),
    }


def bell_result(population_point, parity_points, phases_deg):
    """Return phase-referenced Phi+ fidelity and measured double retention.

    This convention assumes a common Z(phi) before the final global X(pi/2).
    The ideal Phi+ has parity -cos(2 phi).
    """
    if len(parity_points) != len(phases_deg):
        raise ValueError("宇称数据与分析相位不匹配")
    population = population_point["population"]
    total = sum(population)
    loaded = population_point["loaded"]
    if not total or not loaded:
        raise ValueError("Bell 人口测量缺少有效的双原子读出")
    weights = [sum(point["population"]) for point in parity_points]
    parity = [
        (pop[0] - pop[1] - pop[2] + pop[3]) / n if n else float("nan")
        for pop, n in zip((point["population"] for point in parity_points), weights, strict=True)
    ]
    offset, cosine, sine = _fit_harmonic(phases_deg, parity, weights, harmonic=2)
    even_population = (population[0] + population[3]) / total
    return {
        "population": [value / total for value in population],
        "even_population": even_population, "parity": [value if np.isfinite(value) else None for value in parity],
        "parity_offset": offset, "parity_cosine": cosine, "parity_sine": sine,
        "contrast": hypot(cosine, sine), "fidelity": (even_population - cosine) / 2,
        "phase_optimal_fidelity": (even_population + hypot(cosine, sine)) / 2,
        "parity_phase_deg": degrees(atan2(sine, -cosine)), "retention": population_point["retained"] / loaded,
        "loaded": loaded, "retained": population_point["retained"],
    }


def _readout_matrix(calibration, channel, bright_state):
    diagnostic = calibration.get(channel, calibration.get(str(channel), {}))
    false_dark = diagnostic.get("false_dark_rate")
    false_bright = diagnostic.get("false_bright_rate")
    if any(not isinstance(rate, (int, float)) or not 0 <= rate <= 1
           for rate in (false_dark, false_bright)):
        return None
    if false_dark + false_bright >= 1 - 1e-8:
        return None
    up, down = (false_bright, false_dark) if bright_state == 1 else (false_dark, false_bright)
    return np.array([[1 - up, down], [up, 1 - down]])


def _correct_probabilities(counts, response):
    measured = np.asarray(counts, dtype=float) / sum(counts)
    initial = np.clip(np.linalg.lstsq(response, measured, rcond=None)[0], 0, 1)
    initial /= initial.sum()

    def objective(probabilities):
        residual = response @ probabilities - measured
        return float(residual @ residual), 2 * response.T @ residual

    fit = minimize(objective, initial, jac=True, method="SLSQP", bounds=[(0, 1)] * 4,
                   constraints={"type": "eq", "fun": lambda p: p.sum() - 1,
                                "jac": lambda p: np.ones(p.size)},
                   options={"ftol": 1e-13})
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    probabilities = np.clip(fit.x, 0, 1)
    return probabilities / probabilities.sum()


def bell_readout_correction(population_point, parity_points, phases_deg, readout):
    """Estimate surviving-pair populations using independent per-site 00/11 diagnostics.

    The calibration includes state-preparation errors. Physical retention remains measured.
    """
    bright_state = readout.get("bright_state")
    calibration = readout.get("channels", {})
    if bright_state not in (0, 1) or not calibration:
        return None

    responses = {}
    corrected_points = []
    for point in (population_point, *parity_points):
        corrected_pairs = {}
        for pair_counts in point.get("per_pair", ()):
            counts = pair_counts["population"]
            total = sum(counts)
            if not total:
                continue
            pair = tuple(pair_counts["pair"])
            if pair not in responses:
                first, second = (_readout_matrix(calibration, site, bright_state) for site in pair)
                if first is None or second is None:
                    return None
                responses[pair] = np.kron(first, second)
            probabilities = _correct_probabilities(counts, responses[pair])
            if probabilities is None:
                return None
            corrected_pairs[pair] = {**pair_counts, "population": (probabilities * total).tolist(),
                                     "readouts": total}
        if sum(item["readouts"] for item in corrected_pairs.values()) != sum(point["population"]):
            return None
        pooled = [sum(item["population"][state] for item in corrected_pairs.values()) for state in range(4)]
        corrected_points.append(({**point, "population": pooled}, corrected_pairs))
    (population, population_pairs), *parity_rows = corrected_points
    overall = bell_result(population, [point for point, _ in parity_rows], phases_deg)
    per_pair = [
        {**bell_result(point, [pairs[pair] for _, pairs in parity_rows], phases_deg), "pair": list(pair)}
        for pair, point in population_pairs.items() if all(pair in pairs for _, pairs in parity_rows)
    ]
    return {"assessment": "factorized_readout_estimate", "overall": overall, "per_pair": per_pair}

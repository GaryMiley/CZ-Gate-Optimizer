"""Schedule MODE 190 readout calibration and gate characterization."""
import json
from time import monotonic

import numpy as np

from .calibration_plot import bell_plots, echo_phase_plot, echo_plot, z_plot
from .characterization import (
    bell_readout_correction, bell_result,
    logical_counts, readout_calibration,
)

PAIR_DEFAULTS = [[0, 1], [5, 6], [10, 11]]


def _thresholds(options):
    return options.manual_thresholds or (12,) * 24


def _pairs(response):
    return response.get("pair_channels", PAIR_DEFAULTS)


def _write_report(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def check_readout(options, rig, frequency, phase, output, stop):
    response = rig.capture_calibration("检查计数", frequency=frequency, phase=phase,
                                       pulse=80, shots=options.diagnostic_shots, axis=None,
                                       values=[], blow=False, stop=stop, task="check", parameters={})
    response = response or {}
    data = response.get("raw_counts", [])
    report = {key: value for key, value in response.items() if key != "raw_counts"}
    report.update(output=str(output), groups=len(data), rows_per_group=8, columns=24)
    if data and options.manual_thresholds:
        data = np.asarray(data)
        limits = np.asarray(options.manual_thresholds)
        present = data[:, 1, :] > limits
        survived = data[:, 7, :] > limits
        report["pairs"] = [{"pair": pair, "loaded": int(present[:, pair].all(axis=1).sum()),
                            "retained": int((present[:, pair].all(axis=1) &
                                             survived[:, pair].all(axis=1)).sum())}
                           for pair in _pairs(response)]
    _write_report(output / "arm-check.json", report)
    return report


def acquire_readout(options, take, result):
    frequency = round(result["f2_mhz"] * 100)
    responses = [take(f"内态校准 |{state}{state}⟩", frequency, shots=options.readout_shots,
                      task="readout", parameters={"flip": state == 0, "cz190_readout_x_ns": options.readout_pi_ns})
                 for state in (0, 1)]
    channels = sorted({site for pair in _pairs(responses[0]) for site in pair})
    for channel in responses[0].get("single_channels", [15, 20]):
        if channel not in channels:
            channels.append(channel)
    ext = _thresholds(options)
    raw = [np.asarray(response["raw_counts"]) for response in responses]
    contrast = []
    for channel in channels:
        known = [a[(a[:, 1, channel] > ext[channel]) & (a[:, 7, channel] > ext[channel]),
                   2:7, channel] for a in raw]
        if all(values.size for values in known):
            contrast.append(float(np.median(known[1]) - np.median(known[0])))
    if not contrast or not np.median(contrast):
        raise ValueError("已知态亮暗分布未分开，请检查全局 X(π) 与内态探测")
    bright_state = int(np.median(contrast) > 0)
    if any(delta * (2 * bright_state - 1) <= 0 for delta in contrast):
        raise ValueError("部分通道的已知态亮暗顺序不一致，请检查制备和读出")
    calibration = readout_calibration(raw[bright_state], raw[1-bright_state], ext, channels)
    return {**calibration, "bright_state": bright_state, "x_pi_ns": options.readout_pi_ns,
            "independent_loads_per_state": options.readout_shots}


def _read(options, readout, response, n=1, pairs=None):
    return logical_counts(response["raw_counts"], _pairs(response) if pairs is None else pairs,
                          _thresholds(options), readout["thresholds"], points=n,
                          bright_state=readout["bright_state"])


def _resample_cycles(options, readout, response, points=1, *, rng=None):
    # Keep all five windows and all atom pairs of a given cycle together.
    cycles = []
    thresholds = _thresholds(options)
    for frame in response["raw_counts"]:
        point = logical_counts([frame], _pairs(response), thresholds, readout["thresholds"],
                               bright_state=readout["bright_state"])[0]
        cycles.append([*point["population"], point["loaded"], point["retained"]])
    cycles = np.asarray(cycles).reshape(-1, points, 6)
    if rng is None:
        rng = np.random.default_rng(190)
    samples = []
    for point in cycles.transpose(1, 0, 2):
        indices = rng.integers(len(point), size=(800, len(point)))
        samples.append(point[indices].sum(axis=1))
    return np.stack(samples, axis=1)


def _interval(numerator, denominator):
    valid = denominator > 0
    if not valid.any():
        return None
    return np.quantile(numerator[valid] / denominator[valid], [.025, .975]).tolist()


def z_compensation(options, take, result, chart, frequency, phase, pulse, *, first_peak, local_peak, error):
    def scan(values, shots, kind, no_cz=False):
        block = take(kind, frequency, phase, pulse, shots, axis="t_ramsey", values=values,
                     task="z", parameters={"no_cz": no_cz})
        rows = _read(options, result["readout"], block, len(values))
        return [{"odd": [p["population"][1] + p["population"][2], p["readouts"]],
                 "even": [p["population"][0] + p["population"][3], p["readouts"]],
                 "pair": [p["retained"], p["loaded"]], "statistics": p} for p in rows]

    coarse_values = list(range(5, 306, 20))
    coarse = scan(coarse_values, options.z_coarse_shots, "Z 补偿内态粗扫")
    z_plot(chart, coarse_values, coarse, population="even")
    peak = first_peak(coarse_values, coarse, "even")
    if peak is None:
        extension = list(range(325, 706, 20))
        coarse += scan(extension, options.z_coarse_shots, "Z 补偿内态扩扫")
        coarse_values += extension
        z_plot(chart, coarse_values, coarse, population="even")
        peak = first_peak(coarse_values, coarse, "even")
    if peak is None:
        raise error("第 12 步未找到可复测的首个偶态回升峰")
    fine_values = list(range(max(5, peak-20), peak+21, 5))
    fine = scan(fine_values, options.z_fine_shots, "Z 补偿内态细扫")
    z, even = local_peak(fine_values, fine, "even")
    selected = fine[fine_values.index(z)]
    reference = scan([z], options.z_control_shots, "Z 补偿无 CZ 对照", no_cz=True)[0]
    if not reference["pair"][1]:
        raise error("第 12 步无 CZ 对照缺少双装载事件")
    z_plot(chart, coarse_values, coarse, fine_values, fine, selected=(z, even, reference["pair"]),
           population="even")
    return {"z_ns": z, "odd": selected["odd"], "even": even, "no_blow_pair": reference["pair"],
            "with_cz": selected["statistics"], "no_cz": reference["statistics"]}


def _echo_measurement(options, take, readout, frequency, phase, pulse, blocks, no_cz, *, shots=None, tag="第 9 步"):
    # Without excitation, an odd number of global X(pi) operations flips both bits.
    target = 0 if no_cz and blocks % 2 else 3
    label = "微波基准" if blocks == 0 else "无激发对照" if no_cz else "双 CZ 回波"
    capture = take(f"{tag} {label} · {2 * blocks} 门深", frequency, phase, pulse, shots or options.echo_shots,
                   task="cz_echo", parameters={"echo_blocks": blocks, "no_cz": no_cz})
    point = _read(options, readout, capture)[0]
    loaded, retained = point["loaded"], point["retained"]
    readouts = point["readouts"]
    correct = point["population"][target]
    retention = retained / loaded if loaded else None
    conditional = correct / readouts if readouts else None
    samples = _resample_cycles(options, readout, capture)[:, 0, :]
    cycles = []
    for frame in capture["raw_counts"]:
        cycle = _read(options, readout, {**capture, "raw_counts": [frame]})[0]
        cycles.append([[p["loaded"], p["retained"], p["population"][target]] for p in cycle["per_pair"]])
    return {"cycles": cycles, "depth": 2 * blocks, "blocks": blocks, "no_cz": no_cz, "target": f"{target:02b}",
            "success_rate": retention * (conditional or 0) if retention is not None else None,
            "retention": retention, "conditional_success": conditional,
            "success_interval": _interval(samples[:, target], 5 * samples[:, 4]),
            "retention_interval": _interval(samples[:, 5], samples[:, 4]),
            "loaded": loaded, "retained": retained, "readouts": readouts, "correct": correct,
            "population": point["population"], "per_pair": point["per_pair"]}


def measure_bell(options, take, result, output):
    frequency, phase, pulse = round(result["f2_mhz"]*100), result["phase_deg"], result["pulse_ns"]
    readout, z = result["readout"], result["z_ns"]

    population = take("Bell 人口", frequency, phase, pulse, options.bell_population_shots,
                      task="bell_population", parameters={"t_ramsey": z})
    phase_choices = [options.bell_phase_start+i*options.bell_phase_step for i in range(options.bell_phase_points)]
    times = [max(5, 5 * round(options.bell_z_quarter_ns * angle / 450)) for angle in phase_choices]
    if len(set(times)) != len(times):
        raise ValueError("Bell 分析相位映射到重复的 5 ns 时长，请减小相位点数")
    actual_phases = [90 * time / options.bell_z_quarter_ns for time in times]
    parity = take("Bell 宇称", frequency, phase, pulse, options.bell_phase_shots,
                  axis="Z_phi_scan", values=times, task="bell_parity", parameters={"t_ramsey": z,
                                                                                   "phase_deg": actual_phases})
    pop = _read(options, readout, population)[0]
    parity_rows = _read(options, readout, parity, len(times))
    result["bell"] = {
        "overall": bell_result(pop, parity_rows, actual_phases),
        "per_pair": [{**bell_result(pair, [row["per_pair"][i] for row in parity_rows], actual_phases),
                      "pair": pair["pair"]} for i, pair in enumerate(pop["per_pair"]) if pair["readouts"]
                     and all(row["per_pair"][i]["readouts"] for row in parity_rows)],
        "phases_deg": actual_phases,
        "analysis_z_ns": times,
        "z_compensation_applied": z > 0,
    }
    correction = bell_readout_correction(pop, parity_rows, actual_phases, readout)
    if correction:
        result["bell"]["readout_corrected"] = correction
    population_samples = _resample_cycles(options, readout, population)[:, 0, :4]
    parity_samples = _resample_cycles(options, readout, parity, len(times))[:, :, :4]
    population_total = population_samples.sum(axis=1)
    pop_intervals = [_interval(population_samples[:, index], population_total) for index in range(4)]
    parity_intervals = [_interval(samples @ [1, -1, -1, 1], samples.sum(axis=1))
                        for samples in parity_samples.transpose(1, 0, 2)]
    result["bell"]["population_intervals"] = pop_intervals
    result["bell"]["parity_intervals"] = parity_intervals
    bell_plots(output, result["bell"]["overall"], actual_phases,
               correction=correction["overall"] if correction else None,
               pop_intervals=pop_intervals, parity_intervals=parity_intervals)
    return result["bell"]

def measure_echo(options, take, result, output, record):
    frequency, phase, pulse = round(result["f2_mhz"]*100), result["phase_deg"], result["pulse_ns"]
    readout = result["readout"]
    rows = []
    echo = {"status": "running", "rows": rows}
    result["echo"] = echo
    record()
    for blocks, no_cz in [(0, True), (1, True)] + [(m, False) for m in range(1, 6)]:
        row = _echo_measurement(options, take, readout, frequency, phase, pulse, blocks, no_cz)
        rows.append(row)
        echo_plot(output / "cz-echo.svg", rows)
        record()
        if no_cz and (row["conditional_success"] is None or row["conditional_success"] <= .5):
            echo.update(status="controls_failed", reason=f"回波对照未确认 |{row['target']}⟩ 为主态")
            break
        if not row["loaded"]:
            echo.update(status="controls_failed", reason="回波缺少有效双装载")
            break
    if echo["status"] == "running":
        echo["status"] = "completed"
    return echo


def measure_echo_phase(options, take, result, output):
    frequency, phase, pulse = round(result["f2_mhz"]*100), result["phase_deg"], result["pulse_ns"]
    readout = result["readout"]
    parity_weights = np.array([1, -1, -1, 1])
    rng = np.random.default_rng(190)
    rows, resampled = [], []
    m = options.echo_phase_blocks
    for no_cz in (True, False):
        for axis in ("plus", "minus"):
            label = "Z+X" if axis == "plus" else "Z−X"
            capture = take(f"回波相位 {'对照' if no_cz else '有 CZ'} · {label}",
                           frequency, phase, pulse, options.echo_phase_shots, task="cz_echo",
                           parameters={"echo_blocks": m, "analysis_axis": axis,
                                       "analysis_z_ns": options.bell_z_quarter_ns, "no_cz": no_cz})
            counts = _read(options, readout, capture)[0]
            if not counts["readouts"]:
                raise ValueError(f"回波相位 {label} 缺少有效双原子读出")
            samples = _resample_cycles(options, readout, capture, rng=rng)[:, 0, :4]
            n = samples.sum(axis=1)
            numerator = samples @ parity_weights
            resampled.append(np.divide(numerator, n, out=np.full(n.shape, np.nan), where=n > 0))
            rows.append({"axis": axis, "no_cz": no_cz,
                         "parity": float(np.asarray(counts["population"]) @ parity_weights) / counts["readouts"],
                         "parity_interval": _interval(numerator, n), **counts})
    ref_plus, ref_minus, on_plus, on_minus = (row["parity"] for row in rows)
    signal = ((on_plus-on_minus) - (ref_plus-ref_minus))/2
    rp, rm, ap, am = resampled
    bootstrap_signal = ((ap-am) - (rp-rm))/2
    interval = np.nanquantile(bootstrap_signal, [.025, .975])
    # With the positive global Z convention the signed signal is -sin(m*(theta-pi)).
    offset = float(-np.rad2deg(np.arcsin(np.clip(signal, -1, 1))) / m)
    bounds = (-np.rad2deg(np.arcsin(np.clip(interval[::-1], -1, 1))) / m).tolist()
    direction = ("未分辨偏向" if bounds[0] <= 0 <= bounds[1] else
                 "高于 180°" if offset > 0 else "低于 180°")
    report = {"blocks": m, "depth": 2*m, "analysis_z_ns": options.bell_z_quarter_ns, "rows": rows,
              "signal": signal, "offset_deg": offset, "interval_deg": bounds, "direction": direction,
              "unambiguous_offset_deg": 90/m, "phase_convention": "positive_global_z"}
    echo_phase_plot(output / "cz-echo-phase.svg", report)
    return report


def archive_characterization(options, result, output):
    started = monotonic()
    _write_report(output / "cz-characterization.json", {
        "arm_mode": 190, "frequency_mhz": result.get("f2_mhz"), "phase_deg": result.get("phase_deg"),
        "pulse_ns": result.get("pulse_ns"), "z_ns": result.get("z_ns"),
        **{key: result.get(key) for key in ("bell", "echo", "optimization", "echo_phase", "rb", "workflow")},
    })
    result["workflow"].append({"number": 15, "status": "completed", "elapsed": monotonic() - started})


def simulated_block(task, parameters, values, shots):
    """Deterministic, distinct MODE 190 simulated raw count blocks."""
    axis = list(values) or [0]
    raw = np.zeros((shots * len(axis), 8, 24), dtype=int)
    raw[:, (0, 1, 7), :] = 30
    rng = np.random.default_rng(parameters.get("seed", 190))
    for point, value in enumerate(axis):
        if task == "readout":
            probability = [1 if parameters.get("flip") else 0, 0, 0, 0 if parameters.get("flip") else 1]
        elif task == "z":
            even = .54 + .39 * np.cos(2*np.pi*(value-220)/360)
            probability = [even/2, (1-even)/2, (1-even)/2, even/2]
        elif task == "bell_population":
            probability = [.48, .02, .02, .48] if parameters.get("t_ramsey") else [.49, .04, .04, .43]
        elif task == "bell_parity":
            phase = parameters["phase_deg"][point]
            adjusted = 2 * phase + (0 if parameters.get("t_ramsey") else 35)
            even = (1 - .9*np.cos(np.deg2rad(adjusted)))/2
            probability = [even/2, (1-even)/2, (1-even)/2, even/2]
        elif task == "rb":
            success = .96 * .975**(parameters["layers"]+3 if parameters["layers"] else 0)
            probability = [0., (1-success)/2, (1-success)/2, success]
        elif task == "cz_echo":
            depth = parameters["echo_blocks"] * 2
            if parameters.get("analysis_axis"):
                sign = 1 if parameters["analysis_axis"] == "plus" else -1
                parity = 0. if parameters.get("no_cz") else -.8*sign*np.sin(np.deg2rad(8*depth/2))
                even = (1+parity)/2
                probability = [even/2, (1-even)/2, (1-even)/2, even/2]
            elif parameters.get("no_cz"):
                probability = [.96, .01, .01, .02] if depth % 4 else [.02, .01, .01, .96]
            else:
                success = parameters.get("quality", .97)**depth
                probability = [0., (1-success)/2, (1-success)/2, success]
        elif task == "local" and "expected" in parameters:
            probability = np.eye(4)[parameters["expected"]]
        elif task == "local":
            control = parameters["control"]
            flip = control and parameters["with_cz"]
            p1 = (1 - (-1 if flip else 1)*.9*np.cos(np.deg2rad(parameters["phase_deg"])))/2
            probability = [0., 0., 0., 0.]
            probability[2*control:2*control+2] = [1-p1, p1]
        else:
            probability = [0., 0., 0., 1.]
        outcome = rng.choice(4, size=shots, p=probability)
        rows = raw[point::len(axis)]
        rows[:, 2:7, :] = np.where((outcome % 2)[:, None, None], 20, 2)
        for a, b in PAIR_DEFAULTS:
            rows[:, 2:7, a] = np.where(outcome >= 2, 20, 2)[:, None]
            rows[:, 2:7, b] = np.where(outcome % 2, 20, 2)[:, None]
    return {"raw_counts": raw.tolist(), "pair_channels": PAIR_DEFAULTS, "single_channels": [15, 20]}

"""Schedule MODE 190 readout calibration and gate characterization."""
import json
from time import monotonic

import numpy as np

from .calibration_plot import z_plot
from .characterization import (
    bell_result, conditional_ramsey_settings, hofmann_result, hofmann_settings,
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
        raise error("第 9 步未找到可复测的首个偶态回升峰")
    fine_values = list(range(max(5, peak-20), peak+21, 5))
    fine = scan(fine_values, options.z_fine_shots, "Z 补偿内态细扫")
    z, even = local_peak(fine_values, fine, "even")
    selected = fine[fine_values.index(z)]
    reference = scan([z], options.z_control_shots, "Z 补偿无 CZ 对照", no_cz=True)[0]
    if not reference["pair"][1]:
        raise error("第 9 步无 CZ 对照缺少双装载事件")
    z_plot(chart, coarse_values, coarse, fine_values, fine, selected=(z, even, reference["pair"]),
           population="even")
    return {"z_ns": z, "odd": selected["odd"], "even": even, "no_blow_pair": reference["pair"],
            "with_cz": selected["statistics"], "no_cz": reference["statistics"]}


def characterize(options, rig, take, result, output, record):
    from .characterization import conditional_ramsey_result

    frequency, phase, pulse = round(result["f2_mhz"]*100), result["phase_deg"], result["pulse_ns"]
    readout, z = result["readout"], result["z_ns"]

    def store_step(number, started, status="completed"):
        result["workflow"].append({"number": number, "status": status, "elapsed": monotonic() - started})
        record()

    addressing = getattr(rig, "addressing", None)
    simulated = getattr(rig, "simulation", False)
    result["active_workflow_step"] = 10
    started = monotonic()
    record()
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
    }
    store_step(10, started)

    plans = {11: conditional_ramsey_settings([options.local_phase_start+i*options.local_phase_step
                                             for i in range(options.local_phase_points)]),
             12: hofmann_settings()}
    _write_report(output / "local-gate-plans.json", plans)
    for number, key, reducer, shots in (
        (11, "conditional_ramsey", conditional_ramsey_result, options.local_shots),
        (12, "hofmann", hofmann_result, options.truth_shots),
    ):
        result["active_workflow_step"] = number
        started = monotonic()
        record()
        if not addressing and not simulated:
            result[key] = {"status": "pending_addressing"}
            store_step(number, started, "pending_addressing")
            continue
        selected_pair = addressing["pair"] if addressing else PAIR_DEFAULTS[0]
        points = {}
        for setting in plans[number]:
            parameters = {**setting, "addressing": addressing, "t_ramsey": z}
            block = take(f"第 {number} 步 {setting['id']}", frequency, phase, pulse, shots,
                         task="local", parameters=parameters)
            points[setting["id"]] = _read(options, readout, block, pairs=[selected_pair])[0]
        if number == 11:
            phases = [options.local_phase_start+i*options.local_phase_step
                      for i in range(options.local_phase_points)]
            result[key] = reducer(points, phases)
        else:
            result[key] = reducer(points)
        result[key]["pair"] = selected_pair
        store_step(number, started)

    started = monotonic()
    result["active_workflow_step"] = 13
    _write_report(output / "cz-characterization.json", {
        "arm_mode": 190, "frequency_mhz": frequency/100, "phase_deg": phase, "pulse_ns": pulse,
        "z_ns": z, "bell": result["bell"], "conditional_ramsey": result["conditional_ramsey"],
        "hofmann": result["hofmann"],
    })
    store_step(13, started)


def simulated_block(task, parameters, values, shots):
    """Deterministic, distinct MODE 190 simulated raw count blocks."""
    axis = list(values) or [0]
    raw = np.zeros((shots * len(axis), 8, 24), dtype=int)
    raw[:, (0, 1, 7), :] = 30
    rng = np.random.default_rng(190)
    for point, value in enumerate(axis):
        if task == "readout":
            probability = [1 if parameters.get("flip") else 0, 0, 0, 0 if parameters.get("flip") else 1]
        elif task == "z":
            even = .54 + .39 * np.cos(2*np.pi*(value-220)/360)
            probability = [even/2, (1-even)/2, (1-even)/2, even/2]
        elif task == "bell_population":
            probability = [.48, .02, .02, .48]
        elif task == "bell_parity":
            phase = parameters["phase_deg"][point]
            even = (1 - .9*np.cos(np.deg2rad(2*phase)))/2
            probability = [even/2, (1-even)/2, (1-even)/2, even/2]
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

"""Global CZ calibration and characterization."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from math import floor, isfinite
from shutil import copyfile
from statistics import mean, pvariance
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks

from .calibration_plot import PLOT_PAGES, phase_plot, resonance_plot, rabi_plot, width_plot, z_plot
from .core import Progress
from .resonance import NoCalibration, cache_file, cache_key, fit_right_valley, history, measure as auto_resonance


STEP_NAMES = ("共振", "Rabi", "相位", "脉宽", "Z 补偿")
MODE190_STEPS = (5, 6, 7, 8, 4, 9, 10, 11, 12, 13, 14)
MODE190_STARTS = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
MODE190_RESULT_KEYS = {4: "readout", 9: "echo", 10: "optimization", 11: "echo_phase", 13: "bell", 14: "rb"}
MODE190_EXTRA_PLOTS = {9: ("cz-echo.svg",), 10: ("search.svg",), 11: ("cz-echo-phase.svg",),
                       13: ("bell-population.svg", "bell-parity.svg"), 14: ("rb.svg", "rb-retention.svg", "rb-circuits.json")}


@dataclass(frozen=True)
class CalibrationOptions:
    resonance_start: int = 10700
    resonance_stop: int = 11300
    resonance_step: int = 30
    resonance_pulse_ns: int | None = None
    full_step: int = 50
    full_shots: int = 8
    fine_step: int = 20
    fine_shots: int = 20
    fine_half: int = 200
    valley_threshold: float = .30
    history_hours: int = 24
    resonance_coarse_shots: int = 16
    resonance_fine_shots: int = 25
    rabi_points: int = 21
    rabi_step: int = 25
    rabi_shots: int = 20
    width_shots: int = 12
    width_verify_shots: int = 24
    z_coarse_shots: int = 12
    z_fine_shots: int = 24
    z_control_shots: int = 24
    detuning_coefficient: float = .377371
    phase_frequency_start: int | None = None
    phase_frequency_step: int = 5
    phase_frequency_points: int | None = None
    phase_start: int = 0
    phase_step: int = 15
    phase_points: int = 12
    phase_scan_shots: int = 50
    psk_repeats: int = 1
    pair_floor: float = .85
    manual_thresholds: tuple[int, ...] = ()
    external_frequency_sweep: bool = False
    ni_phase_sweep: bool = False
    arm_mode: int = 999
    diagnostic_shots: int = 20
    readout_shots: int = 100
    readout_pi_ns: int = 22800
    bell_population_shots: int = 50
    bell_phase_start: int = 0
    bell_phase_step: int = 15
    bell_phase_points: int = 12
    bell_phase_shots: int = 30
    bell_z_quarter_ns: int = 165
    echo_shots: int = 30
    bo_freq: int = 10
    bo_phase: int = 15
    bo_width: int = 15
    bo_initial: int = 8
    bo_steps: int = 12
    bo_extensions: int = 2
    bo_extra: int = 5
    verify_shots: int = 50
    rb_shots: int = 20
    rb_independent: bool = True
    rb_seed: int = 195000
    rb_seeds: int = 8
    echo_phase_blocks: int = 1
    echo_phase_shots: int = 50
    local_phase_start: int = 0
    local_phase_step: int = 45
    local_phase_points: int = 8
    local_shots: int = 25
    truth_shots: int = 50

    def __post_init__(self):
        for key, default in (("resonance_pulse_ns", 120 if self.arm_mode == 190 else 80),
                             ("phase_frequency_start", 15 if self.arm_mode == 190 else 5),
                             ("phase_frequency_points", 3 if self.arm_mode == 190 else 6)):
            if getattr(self, key) is None:
                object.__setattr__(self, key, default)

    def validate(self, *, require_thresholds=False):
        if self.arm_mode not in (190, 999):
            raise ValueError("ARM 模式须为 190 或 999")
        if self.arm_mode == 190:
            if not (1 <= self.full_step <= 100 and 2000 % self.full_step == 0
                    and 1 <= self.fine_step <= 50 and self.fine_half % self.fine_step == 0
                    and 3*self.fine_step <= self.fine_half <= 1000
                    and 0 < self.valley_threshold < 1 and 1 <= self.history_hours <= 720):
                raise ValueError("粗扫步长须整除 20 MHz，精扫步长须整除半宽且单侧至少 3 步")
            if not (1 <= self.bo_freq <= 30 and 5 <= self.bo_phase <= 30 and 5 <= self.bo_width <= 30
                    and self.bo_phase % 5 == self.bo_width % 5 == 0
                    and 2 <= self.bo_initial <= 32 and 1 <= self.bo_steps <= 64
                    and 0 <= self.bo_extensions <= 4 and 1 <= self.bo_extra <= 20
                    and type(self.rb_independent) is bool
                    and type(self.rb_seed) is int and type(self.rb_seeds) is int
                    and 1 <= self.rb_seeds <= 99 and 0 <= self.rb_seed <= 1000000000):
                raise ValueError("请检查搜索范围、5 ns / 5° 步进、预算和 RB 种子")
            shots = (self.full_shots, self.fine_shots, self.verify_shots, self.rb_shots, self.diagnostic_shots, self.readout_shots,
                     self.bell_population_shots, self.bell_phase_shots, self.echo_shots, self.echo_phase_shots)
            if any(type(n) is not int or not 3 <= n <= 1000 for n in shots):
                raise ValueError("MODE 190 每点轮数须在 3–1000 之间")
            if type(self.psk_repeats) is not int or not 1 <= self.psk_repeats <= 9:
                raise ValueError("第 7 步每轮 PSK 次数须在 1–9 之间")
            if type(self.echo_phase_blocks) is not int or not 1 <= self.echo_phase_blocks <= 10:
                raise ValueError("第 11 步回波块数须为 1–10")
            if not _width(self.readout_pi_ns) or not _width(self.bell_z_quarter_ns):
                raise ValueError("微波 π 和分析 Z π/2 时长须是正的 5 ns 倍数")
            for name, first, stride, points in (
                ("Bell", self.bell_phase_start, self.bell_phase_step, self.bell_phase_points),
                ("条件 Ramsey", self.local_phase_start, self.local_phase_step, self.local_phase_points),
            ):
                last = first + stride * (points - 1)
                if not (5 <= points <= 181 and stride > 0 and 0 <= first < last <= 360):
                    raise ValueError(f"{name} 分析相位须在 0–360°，且至少有五个点")
        if not 0 <= self.resonance_pulse_ns <= 5000 or self.resonance_pulse_ns % 5:
            raise ValueError("共振 420 脉宽须为 5 ns 的倍数，0 表示用共享变量表")
        if any(not 3 <= shots <= 1000 for shots in (self.rabi_shots, self.width_shots, self.width_verify_shots,
                                                    self.z_coarse_shots, self.z_fine_shots, self.z_control_shots)):
            raise ValueError("每点采集轮数须在 3–1000 之间")
        if not (10 <= self.rabi_points <= 200 and 5 <= self.rabi_step <= 1000 and self.rabi_step % 5 == 0):
            raise ValueError("集体 Rabi 须有 10–200 个点，脉宽步长须为 5 ns 的倍数")
        span = self.resonance_stop - self.resonance_start
        if not (10000 <= self.resonance_start < self.resonance_stop <= 12000
                and 1 <= self.resonance_step <= span // 2 and span % self.resonance_step == 0
                and 3 <= self.resonance_coarse_shots <= 1000 and 3 <= self.resonance_fine_shots <= 1000):
            raise ValueError("请检查共振范围和轮数。范围须在 100–120 MHz 内，步长须整除范围且至少有 3 个频点")
        if require_thresholds or self.manual_thresholds:
            if len(self.manual_thresholds) != 24 or any(
                type(v) is not int or not 0 <= v <= 16777215 for v in self.manual_thresholds
            ):
                raise ValueError("固定计数阈值请按 00–23 输入 24 个整数，范围为 0–16777215")
        last_offset = self.phase_frequency_start + self.phase_frequency_step * (self.phase_frequency_points - 1)
        if not (1 <= self.phase_frequency_points <= 601 and self.phase_frequency_step != 0
                and -300 <= self.phase_frequency_start <= 300 and -300 <= last_offset <= 300):
            raise ValueError("第三步频率步长须非零，首末频点须在相对 f₁ 的 ±3 MHz 内")
        last_angle = self.phase_start + self.phase_step * (self.phase_points - 1)
        if not (2 <= self.phase_points <= 181 and self.phase_step != 0
                and 0 <= self.phase_start <= 180 and 0 <= last_angle <= 180):
            raise ValueError("第三步相位至少有两个点，步长须非零，首末相位须在 0–180° 内")
        if not (1 <= self.phase_scan_shots <= 100000
                and isfinite(self.detuning_coefficient) and self.detuning_coefficient > 0
                and 0 < self.pair_floor <= 1):
            raise ValueError("请检查校准范围、采样次数和回捕率设置")

    @property
    def phases(self):
        return tuple(self.phase_start + i * self.phase_step for i in range(self.phase_points))

    @property
    def phase_frequency_offsets(self):
        return tuple(self.phase_frequency_start + i * self.phase_frequency_step
                     for i in range(self.phase_frequency_points))

    @property
    def rabi_widths(self):
        return range(5, 5 + self.rabi_points * self.rabi_step, self.rabi_step)

    @property
    def resonance_frequencies(self):
        return list(range(self.resonance_start, self.resonance_stop + 1, self.resonance_step))


def scan_seconds(o, cycle, overhead, local=False):
    fine = 2*o.fine_half//o.fine_step+1
    full = 0 if local else 2000//o.full_step+1
    blocks = (1+bool(full)) if o.external_frequency_sweep else full+fine
    return (full*o.full_shots+fine*o.fine_shots)*cycle + blocks*overhead


def estimate_seconds(options, cycle, overhead, start_step=1, rerun_steps=(), local=False):
    fs = options.phase_frequency_points
    phase_points = fs * options.phase_points
    resonance_points = len(options.resonance_frequencies)
    resonance_blocks = 2 if options.external_frequency_sweep else resonance_points + 25
    phase_blocks = fs if options.ni_phase_sweep else phase_points
    rounds = (resonance_points * options.resonance_coarse_shots + 25 * options.resonance_fine_shots,
              options.rabi_points * options.rabi_shots, phase_points * options.phase_scan_shots,
              13 * options.width_shots + 3 * options.width_verify_shots,
              16 * options.z_coarse_shots + 9 * options.z_fine_shots + options.z_control_shots)
    blocks = (resonance_blocks, 1, phase_blocks, 4, 3)
    if options.arm_mode == 190:
        repeated = options.psk_repeats > 1
        budget = options.bo_initial + options.bo_steps
        search = 3*(budget-1+budget//5)
        rb = 6*options.rb_seeds
        rounds = (0, rounds[1], rounds[2]+repeated*options.phase_scan_shots, rounds[3],
                  2*options.readout_shots, 7*options.echo_shots,
                  search*options.echo_shots + 20*options.verify_shots, 4*options.echo_phase_shots,
                  rounds[4], options.bell_population_shots + options.bell_phase_points*options.bell_phase_shots,
                  rb*options.rb_shots)
        blocks = (0, 1, phase_blocks+repeated, 4, 2, 7, search+20, 4, 3, 2, rb)
        selected = set(rerun_steps or MODE190_STEPS[MODE190_STEPS.index(MODE190_STARTS[start_step-1]):])
        if not rerun_steps and start_step == 5:
            selected.add(4)
        scan = scan_seconds(options, cycle, overhead, local) if 5 in selected else 0
        return scan + sum(n * cycle + b * overhead for number, n, b in zip(MODE190_STEPS, rounds, blocks, strict=True)
                   if number in selected)
    return sum(rounds[start_step-1:]) * cycle + sum(blocks[start_step-1:]) * overhead


class Stopped(Exception):
    pass


def _rate(count):
    return count[0] / count[1] if count[1] else None


def _pool(counts):
    return [sum(v[0] for v in counts), sum(v[1] for v in counts)]


def _grid(time_ns):
    return max(5, 5 * floor(time_ns / 5 + .5))


def lowest_p00(frequencies, rows, near):
    points = [(f, row["pair"]) for f, row in zip(frequencies, rows, strict=True) if row["pair"][1]]
    if len(points) < 2:
        raise NoCalibration("有效双装载频点不足，无法比较 P00")
    if len({_rate(count) for _, count in points}) == 1:
        raise NoCalibration("各频点 P00 相同，无法选定最低点")
    return min(points, key=lambda item: (_rate(item[1]), -item[1][1], abs(item[0] - near)))


def fit_rabi(widths, rows, key, period_hint, *, with_decay=False):
    x = np.asarray(widths, dtype=float)
    successes, totals = np.array([v[key] for v in rows]).T
    mask = totals > 0
    if mask.sum() < 10:
        raise NoCalibration("Rabi 扫宽的有效点不足")
    x, n, k = x[mask], totals[mask], successes[mask]
    def curve(t, amp, period, origin, base, decay):
        return base + amp * np.exp(-t/decay) * np.cos(2*np.pi*(t-origin)/period)
    fits = []
    for guess in (period_hint * .78, period_hint, period_hint * 1.23):
        try:
            fit, _ = curve_fit(curve, x, k/n, sigma=1/np.sqrt(n),
                               p0=[.37, guess, 20., .53, 2000.],
                               bounds=([0., 95., -60., .1, 125.], [.7, 390., 85., .9, 50000.]))
            fits.append((np.sum(n*(curve(x, *fit)-k/n)**2), fit))
        except (RuntimeError, ValueError):
            continue
    if not fits:
        raise NoCalibration("Rabi 振荡无法拟合")
    _, best_fit = min(fits, key=lambda item: item[0])
    amp, period, origin, _, decay = best_fit
    if amp < .13 or period <= 97 or period >= 388:
        raise NoCalibration("Rabi 振荡对比度不足或拟合周期贴近边界")
    omega = 2*np.pi/period
    first_return = origin + period - np.arctan(1 / (omega * decay)) / omega
    grid = np.linspace(min(widths), max(widths), 240)
    fitted = tuple(zip(grid, curve(grid, *best_fit), strict=True))
    return (float(period), float(first_return), fitted) + ((float(decay),) if with_decay else ())


def _first_peak(widths, rows, metric):
    rates = [_rate(row[metric]) for row in rows]
    if any(rate is None for rate in rates):
        raise NoCalibration("峰值扫描存在没有有效组数的点")
    peaks, _ = find_peaks(np.convolve(rates, [.25, .50, .25], mode="valid"), prominence=.055)
    return widths[int(peaks[0])+1] if len(peaks) else None


def _local_peak(widths, rows, metric):
    rates = [_rate(row[metric]) for row in rows]
    if any(rate is None for rate in rates):
        raise NoCalibration("精扫存在没有有效组数的点")
    near = np.convolve(rates, [.25, .50, .25], mode="valid")
    top = np.flatnonzero(near >= max(near)-1e-10)
    index = int(top[len(top)//2])+1
    if max(near) < max(rates[0], rates[-1])-.08:
        raise NoCalibration("峰值落在扫描边缘，需要扩大范围")
    return widths[index], rows[index][metric]


def _write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _bounded(value, lower, upper):
    return type(value) in (int, float) and isfinite(value) and lower <= value <= upper


def _angle(value):
    return type(value) is int and 0 <= value <= 180


def _width(value):
    return type(value) is int and value > 0 and value % 5 == 0


def _counts(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2 and
            all(type(v) is int for v in value) and 0 <= value[0] <= value[1] and value[1] > 0)


def completed_steps(saved):
    """Return the usable consecutive outputs, including archives written by older versions."""
    if not saved:
        return []
    settings = saved.get("settings")
    if not isinstance(settings, dict):
        settings = {}
    steps = []
    for name, item in zip(STEP_NAMES, saved.get("steps", ())):
        if not isinstance(item, dict) or item.get("name") != name:
            break
        item = dict(item)
        if name == "共振":
            valid = _bounded(item.get("f0_mhz"), 100, 120)
        elif name == "Rabi":
            valid = (_bounded(item.get("T2_ns"), 1, 1e9) and _bounded(item.get("first_return_ns"), 1, 1e9)
                     and _bounded(item.get("f1_mhz"), 0, 120))
        elif name == "相位":
            if "phase_bounds" not in item:
                first, stride = settings.get("phase_start", 0), settings.get("phase_step", 15)
                count = settings.get("phase_points")
                if type(first) is not int or type(stride) is not int or (count is not None and type(count) is not int):
                    break
                last = first + stride * (count - 1) if count is not None else settings.get("phase_stop", 165)
                if type(last) is not int:
                    break
                item["phase_bounds"] = [min(first, last), max(first, last)]
            if not isinstance(item["phase_bounds"], (tuple, list)) or len(item["phase_bounds"]) != 2:
                break
            lo, hi = item["phase_bounds"]
            valid = (_bounded(item.get("f2_mhz"), 100, 120) and _angle(item.get("phase_deg"))
                     and _angle(lo) and _angle(hi) and lo <= item["phase_deg"] <= hi
                     and _bounded(item.get("p00_mean"), 0, 1))
        elif name == "脉宽":
            item.setdefault("phase_deg", saved.get("phase_deg"))
            valid = (_angle(item.get("phase_deg")) and _width(item.get("pulse_ns"))
                     and _counts(item.get("pair")) and _counts(item.get("single")))
        else:
            valid = (_width(item.get("z_ns")) and _counts(item.get("odd")) and _counts(item.get("no_blow_pair")))
        if not valid:
            break
        steps.append(item)
    return steps


def resume_steps(previous, start_step, mode):
    if not 1 <= start_step <= len(STEP_NAMES):
        raise ValueError("校准起点必须为第 1–5 步")
    if start_step == 1:
        return []
    if previous and previous.get("mode", mode) != mode:
        raise ValueError("请选择同一运行方式的校准记录")
    prefix = completed_steps(previous)
    if len(prefix) < start_step - 1:
        raise ValueError(f"第 {len(prefix)+1} 步缺少有效结果，无法从第 {start_step} 步开始")
    return prefix[:start_step-1]


def mode190_plan(previous, start_step=1, rerun_steps=()):
    """Validate dependencies using semantic results, never recycled numeric IDs."""
    if not 1 <= start_step <= len(MODE190_STARTS):
        raise ValueError("MODE 190 起点须为第 5–14 步")
    first = 4 if start_step == 5 else MODE190_STARTS[start_step-1]
    requested = set(rerun_steps or MODE190_STEPS[MODE190_STEPS.index(first):])
    if not requested.issubset(MODE190_STEPS):
        raise ValueError("仅重做步骤可填写 4–14")
    previous = previous or {}
    archived = dict(zip((5, 6, 7, 8, 12), completed_steps(previous)))
    readout = previous.get("readout") or {}
    if readout.get("thresholds") and readout.get("bright_state") in (0, 1):
        archived[4] = readout
    if previous.get("schema") == 6:
        for number, key in MODE190_RESULT_KEYS.items():
            data = previous.get(key) or {}
            if number != 4 and data and data.get("status", "completed") == "completed":
                archived[number] = data
    else:
        archived.pop(12, None)
    # Do not carry downstream validation across a changed workpoint or readout.
    if requested & {4, 7, 8}:
        for number in range(9, 15):
            archived.pop(number, None)
    if requested & {9, 10}:
        for number in range(11 if 10 in requested else 10, 15):
            archived.pop(number, None)
    if 12 in requested:
        archived.pop(13, None)
        archived.pop(14, None)
    last_required = max(MODE190_STEPS.index(number) for number in requested)
    plan = []
    for index, number in enumerate(MODE190_STEPS):
        if number in requested:
            plan.append((number, None))
        elif number in archived:
            plan.append((number, archived[number]))
        elif number in (11, 13) and rerun_steps:
            continue
        elif index < last_required:
            raise ValueError(f"第 {number} 步缺少可沿用结果，请把它也选为重做")
        else:
            break
    return plan


def _update_summary(result):
    steps = result["steps"]
    if steps:
        result.update({key: value for key, value in steps[0].items()
                       if key not in {"name", "elapsed", "source_run"}})
    if len(steps) >= 3:
        result["phase_statistics"] = steps[2].get("frequency_statistics", [])
    if len(steps) >= 4:
        width = steps[3]
        result.update(f2_mhz=steps[2]["f2_mhz"], pulse_ns=width["pulse_ns"],
                      t_420_ns=2*width["pulse_ns"], phase_deg=width["phase_deg"])
    if (result.get("optimization") or {}).get("locked"):
        f, phase, pulse = result["optimization"]["locked"]
        result.update(f2_mhz=f/100, phase_deg=phase, pulse_ns=pulse, t_420_ns=2*pulse)
    if len(steps) == 5:
        result["z_ns"] = steps[4]["z_ns"]


def run_calibration(options, rig, output, stop, notify=lambda update: None, *, checkpoint=None,
                    start_step=1, previous=None, mode="simulation", rerun_steps=(), force_full=False, on_scan=None):
    options.validate()
    output = Path(output)
    mode190 = options.arm_mode == 190
    if rerun_steps and not mode190:
        raise ValueError("指定重做步骤适用于 MODE 190")
    plan = mode190_plan(previous, start_step, rerun_steps) if mode190 else ()
    prefix = [] if mode190 else resume_steps(previous, start_step, mode)
    has_reuse = bool(prefix) or any(saved is not None for _, saved in plan)
    if has_reuse and (previous.get("arm_mode", 999) != options.arm_mode or previous.get("mode", mode) != mode):
        raise ValueError("续跑的运行方式和 ARM 模式须与归档一致")
    source = Path(previous["output"]) if has_reuse else None
    if source is not None and source.resolve() == output.resolve():
        raise ValueError("续跑须保存到新的实验目录")
    output.mkdir(parents=True, exist_ok=True)
    if source is not None:
        for item, (_, filename) in zip(prefix, PLOT_PAGES):
            item.setdefault("source_run", str(source))
            if (source / filename).is_file():
                copyfile(source / filename, output / filename)
    started = monotonic()
    step_started = started
    result = {"status": "running", "mode": mode, "steps": prefix, "settings": asdict(options),
              "output": str(output), "start_step": start_step, "active_step": start_step,
              "arm_mode": options.arm_mode}
    if mode190:
        result["schema"] = 6
        result["workflow"] = []
        result["active_step"] = None
        if rerun_steps:
            result["rerun_steps"] = [number for number, saved in plan if saved is None]
    if source is not None:
        result["resumed_from"] = str(source)
    _update_summary(result)
    acquisition = output/"calibration-measurements.jsonl"
    resonance_chart, rabi_chart, phase_chart, width_chart, z_chart = (
        output / filename for _, filename in PLOT_PAGES)

    def record():
        result["elapsed"] = monotonic()-started
        if result["status"] == "running" and (result["active_step"] is not None or result.get("active_workflow_step")):
            result["step_elapsed"] = monotonic()-step_started
        _write(output/"calibration.json", result)
        if checkpoint is not None:
            preview = dict(result)
            if "optimization" in preview:
                preview["optimization"] = {k: v for k, v in preview["optimization"].items()
                                           if k in ("status", "locked", "delta_ci", "decision")}
            checkpoint(deepcopy(preview))

    def take(kind, frequency, phase=0, pulse=150, shots=12, *, axis=None, values=(), blow=False,
             task=None, parameters=None):
        if stop.is_set():
            raise Stopped
        message = f"{kind} · {frequency/100:.2f} MHz · {phase}° · {pulse} ns"
        notify(Progress(max(0., estimate-monotonic()+started), estimate, message))
        requested = dict(frequency=frequency, phase=phase, pulse=pulse, shots=shots, axis=axis, values=list(values), blow=blow)
        if task is not None:
            requested.update(task=task, parameters=parameters or {})
        response = rig.capture_calibration(kind, stop=stop, **requested)
        if response is None or stop.is_set():
            raise Stopped
        with acquisition.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"kind": kind, **requested, **response}, ensure_ascii=False, allow_nan=False)+"\n")
        return response

    def resonance_scan(kind, frequencies, shots):
        pulse = options.resonance_pulse_ns or rig.resonance_pulse_ns
        if options.external_frequency_sweep and len(frequencies) > 1:
            return take(kind, frequencies[0], pulse=pulse, shots=shots,
                        axis="cz_1013_rf_10khz", values=frequencies)["counts"]
        return [take(kind, f, pulse=pulse, shots=shots)["counts"][0] for f in frequencies]

    def resonance():
        if mode190:
            if on_scan:
                on_scan()
            def fallback(reason):
                nonlocal estimate
                estimate += scan_seconds(options, rig.cycle_seconds, rig.point_overhead)
                notify(Progress(max(0., estimate-monotonic()+started), estimate, reason+" · 回退全搜"))
            fit = auto_resonance(options, resonance_scan, resonance_chart, cached, fallback)
            if stop.is_set():
                raise Stopped
            _write(cache, dict(config=key, finished=fit["finished"], f0_mhz=fit["f0_mhz"]))
            return fit
        coarse = options.resonance_frequencies
        coarse_rows = resonance_scan("共振粗扫", coarse, options.resonance_coarse_shots)
        resonance_plot(resonance_chart, coarse, coarse_rows)
        seed, coarse_count = lowest_p00(coarse, coarse_rows, (coarse[0] + coarse[-1]) / 2)
        fine = list(range(max(10000,seed-240), min(12000,seed+240)+1,20))
        fine_rows = resonance_scan("共振细扫", fine, options.resonance_fine_shots)
        resonance_plot(resonance_chart, coarse, coarse_rows, fine, fine_rows)
        f0, lowest = lowest_p00(fine, fine_rows, seed)
        fit = {"f0_mhz": f0/100, "lowest_mhz": f0/100, "lowest_count": lowest,
               "coarse_min_mhz": seed/100, "coarse_min_count": coarse_count, "selection": "p00_minimum"}
        resonance_plot(resonance_chart, coarse, coarse_rows, fine, fine_rows, fit)
        return fit

    def rabi():
        f0_mhz = result["steps"][0]["f0_mhz"]
        f0 = round(f0_mhz * 100)
        widths = list(options.rabi_widths)
        rows = take("Rabi 扫宽", f0, shots=options.rabi_shots, axis="t_420", values=widths)["counts"]
        rabi_plot(rabi_chart, widths, rows)
        pair_fit = fit_rabi(widths, rows, "pair", 170, with_decay=True)
        rabi_plot(rabi_chart, widths, rows, pair_fit)
        t2, peak2, _, decay = pair_fit
        collective_mhz = 1000 / t2
        equivalent_mhz = collective_mhz / np.sqrt(2)
        f1 = round((f0_mhz - options.detuning_coefficient * equivalent_mhz / 2) * 100)
        return dict(decay_ns=decay, T2_ns=t2, first_return_ns=peak2, omega2_mhz=collective_mhz,
                    inferred_omega1_mhz=float(equivalent_mhz), f1_mhz=f1/100)

    def phase_scan():
        rabi_result = result["steps"][1]
        f1 = round(rabi_result["f1_mhz"] * 100)
        trial = _grid(rabi_result["first_return_ns"])
        frequencies = [f1 + offset for offset in options.phase_frequency_offsets]
        if min(frequencies) < 10000 or max(frequencies) > 12000:
            raise NoCalibration("第三步频率超出 100–120 MHz 控制范围")
        phases = options.phases
        phase_cache = {}
        phase_statistics = []
        repeats = options.psk_repeats if mode190 else 1
        repeated_scan = {}
        minimum_recovery = options.pair_floor ** repeats
        if repeats > 1:
            repeated_scan = dict(task="phase_repeat", parameters={"psk_repeats": repeats})
            control = take("相位无激发对照", frequencies[0], phases[0], trial, options.phase_scan_shots,
                           task="phase_repeat", parameters={"psk_repeats": repeats, "no_cz": True})
            result["phase_repeat_control"] = control["counts"][0]
            record()
        for f in frequencies:
            if options.ni_phase_sweep:
                rows = take("相位扫描", f, phases[0], trial, options.phase_scan_shots,
                            axis="cz_psk_deg", values=phases, **repeated_scan)["counts"]
            else:
                rows = [take("相位扫描", f, p, trial, options.phase_scan_shots, **repeated_scan)["counts"][0]
                        for p in phases]
            phase_cache[f] = rows
            rates = [rate for row in rows if (rate := _rate(row["pair"])) is not None]
            complete = len(rates) == len(phases)
            phase_statistics.append({"frequency_step": f, "valid_phases": len(rates),
                                     "p00_mean": mean(rates) if rates else None,
                                     "p00_min": min(rates) if rates else None,
                                     "p00_variance": pvariance(rates) if complete else None})
            result["phase_statistics"] = phase_statistics
            phase_plot(phase_chart, phase_cache, phases, f1, phase_statistics)
            record()
        eligible = [item for item in phase_statistics if item["p00_variance"] is not None]
        if not eligible:
            raise NoCalibration("相位扫描中每个频点都缺少至少一个相位的有效双装载数据")
        if mode190:
            eligible = [item for item in eligible if item["p00_mean"] >= minimum_recovery]
            if not eligible:
                raise NoCalibration(f"第 7 步各频点的平均双原子 P00 均低于回捕下限 {minimum_recovery:.1%}")
        selected = min(eligible, key=lambda item: (item["p00_variance"], -item["p00_mean"]))
        f2 = selected["frequency_step"]
        single = [(_rate(row["single"]), phase) for phase, row in zip(phases, phase_cache[f2], strict=True)
                  if row["single"][1]]
        phase2 = max(single, key=lambda item: item[0])[1] if single else None
        phase_plot(phase_chart, phase_cache, phases, f1, phase_statistics, selected=(f2, phase2))
        if phase2 is None:
            raise NoCalibration("方差最低频点缺少单原子有效数据，无法确定 PSK 相位")
        return dict(frequencies=frequencies, frequency_statistics=phase_statistics, phase_bounds=[min(phases), max(phases)],
                    psk_repeats=repeats, p00_minimum=minimum_recovery if mode190 else None,
                    f2_mhz=f2/100, phase_deg=phase2, p00_variance=selected["p00_variance"], p00_mean=selected["p00_mean"])

    def width_scan():
        resonance_result, rabi_result, phase_result = result["steps"][:3]
        t2, peak2 = rabi_result["T2_ns"], rabi_result["first_return_ns"]
        f2 = round(phase_result["f2_mhz"] * 100)
        phase2 = phase_result["phase_deg"]
        detuned_period = 1000/np.hypot(1000/t2, 2*(f2/100-resonance_result["f0_mhz"]))
        center_ns = _grid(peak2-t2+detuned_period)
        widths = list(range(max(5, center_ns-30), center_ns+31, 5))
        rows = take("脉宽精扫", f2, phase2, shots=options.width_shots, axis="t_420", values=widths)["counts"]
        width_plot(width_chart, widths, rows)
        pulse, pair = _local_peak(widths, rows, "pair")
        lo, hi = phase_result["phase_bounds"]
        angles = sorted({max(lo,phase2-15),phase2,min(hi,phase2+15)})
        verify = [take("双脉冲复核", f2, p, pulse, options.width_verify_shots)["counts"][0] for p in angles]
        candidates = [(p,row) for p,row in zip(angles,verify)
                      if row["pair"][1] and _rate(row["pair"]) >= options.pair_floor and row["single"][1]]
        if not candidates:
            raise NoCalibration("双脉冲复核未达到回捕下限")
        phase, verified = max(candidates,key=lambda item:_rate(item[1]["single"]))
        width_plot(width_chart, widths, rows, selected=(pulse, phase, verified))
        return dict(pulse_ns=pulse, phase_deg=phase, single=verified["single"], pair=verified["pair"], single_pulse_pair=pair)

    def z_compensation():
        f2, phase, pulse = round(result["f2_mhz"] * 100), result["phase_deg"], result["pulse_ns"]
        if mode190:
            from .mode190 import z_compensation as finish_z
            return finish_z(options, take, result, z_chart, f2, phase, pulse,
                            first_peak=_first_peak, local_peak=_local_peak, error=NoCalibration)
        coarse_values = list(range(5,306,20))
        coarse_z = take("Z 补偿粗扫", f2, phase, pulse, options.z_coarse_shots,
                        axis="t_ramsey", values=coarse_values, blow=True)["counts"]
        z_plot(z_chart, coarse_values, coarse_z)
        z_peak = _first_peak(coarse_values,coarse_z,"odd")
        if z_peak is None:
            extra = list(range(325,706,20))
            coarse_z += take("Z 补偿扩扫", f2, phase, pulse, options.z_coarse_shots,
                             axis="t_ramsey", values=extra, blow=True)["counts"]
            coarse_values += extra
            z_plot(z_chart, coarse_values, coarse_z)
            z_peak = _first_peak(coarse_values,coarse_z,"odd")
        if z_peak is None:
            raise NoCalibration("Z 补偿扫描未见可复测的第一处奇态峰")
        z_values = list(range(max(5,z_peak-20),z_peak+21,5))
        fine_z = take("Z 补偿细扫", f2, phase, pulse, options.z_fine_shots,
                      axis="t_ramsey", values=z_values, blow=True)["counts"]
        z_plot(z_chart, coarse_values, coarse_z, z_values, fine_z)
        z, odd = _local_peak(z_values,fine_z,"odd")
        control = take("Z 无吹飞对照", f2, phase, pulse, options.z_control_shots,
                       axis="t_ramsey", values=[z])["counts"][0]["pair"]
        if not control[1]:
            raise NoCalibration("Z 补偿的无吹飞对照缺少双装载事件")
        z_plot(z_chart, coarse_values, coarse_z, z_values, fine_z, selected=(z, odd, control))
        return dict(z_ns=z, odd=odd, no_blow_pair=control)

    operations = (resonance, rabi, phase_scan, width_scan, z_compensation)
    try:
        if callable(rig):
            record()
            if stop.is_set():
                raise Stopped
            rig = rig()
        key = cache_key(options, mode, getattr(rig, "config", None))
        root = output.parent.parent if output.parent.name.isdigit() and len(output.parent.name) == 8 else output.parent
        cache = cache_file(root, key)
        if mode190:
            result["config_key"] = key
            if has_reuse and previous.get("config_key", key) != key:
                raise NoCalibration("实验配置已变更，请从第 5 步重新校准")
        cached = None if force_full or not mode190 else history(cache, key, options.history_hours)
        estimate = estimate_seconds(options, rig.cycle_seconds, rig.point_overhead, start_step, rerun_steps,
                                    local=cached is not None)
        if mode190:
            from .mode190 import acquire_readout, archive_characterization, measure_bell, measure_echo, measure_echo_phase

            from .search import optimize
            from .rb import measure as measure_rb

            def extend(count, budget):
                nonlocal estimate
                circuits = 3*(count+1+(budget+count)//5-budget//5)
                estimate += circuits*(options.echo_shots*rig.cycle_seconds+rig.point_overhead)

            timings = {item["number"]: item for item in (previous or {}).get("workflow", [])}
            extra = {
                4: lambda: acquire_readout(options, take, result),
                9: lambda: measure_echo(options, take, result, output, record),
                10: lambda: optimize(options, take, result, output, record, extend),
                11: lambda: measure_echo_phase(options, take, result, output),
                13: lambda: measure_bell(options, take, result, output),
                14: lambda: measure_rb(options, take, result, output, record, stop, root),
            }
            reason = None
            for number, saved in plan:
                if number in (13, 14):
                    workpoint = [result["f2_mhz"], result["phase_deg"], result["pulse_ns"]]
                    if not result.get("z_ns") or result["steps"][4].get("workpoint") != workpoint:
                        raise NoCalibration("当前工作点缺少匹配的 Z 补偿，请重做第 12 步")
                result["active_workflow_step"] = number
                index = {5: 0, 6: 1, 7: 2, 8: 3, 12: 4}.get(number)
                result["active_step"] = index+1 if index is not None else None
                step_started = monotonic()
                if saved is None:
                    record()
                    data = operations[index]() if index is not None else extra[number]()
                    if number == 12:
                        data["workpoint"] = [result["f2_mhz"], result["phase_deg"], result["pulse_ns"]]
                    status = data.get("status", "completed")
                    elapsed = monotonic()-step_started
                    if number == 9:
                        reason = data.get("reason")
                else:
                    data = deepcopy(saved)
                    status = "reused"
                    elapsed = timings.get(number, {}).get("elapsed", data.get("elapsed"))
                    files = (PLOT_PAGES[index][1],) if index is not None else MODE190_EXTRA_PLOTS.get(number, ())
                    for filename in files:
                        if (source / filename).is_file():
                            copyfile(source / filename, output / filename)
                entry = {"number": number, "status": status, "elapsed": elapsed}
                if saved is not None:
                    entry["source_run"] = timings.get(number, {}).get("source_run", str(source))
                if index is not None:
                    step = {"name": STEP_NAMES[index], "elapsed": elapsed, **data}
                    if saved is not None:
                        step.setdefault("source_run", str(source))
                    result["steps"].append(step)
                else:
                    result[MODE190_RESULT_KEYS[number]] = data
                result["workflow"].append(entry)
                result.update(active_step=None, step_elapsed=None)
                _update_summary(result)
                record()
                notify(Progress(max(0., estimate-monotonic()+started), estimate, f"第 {number} 步已处理"))
                if reason:
                    break
            result["active_workflow_step"] = 15
            record()
            archive_characterization(options, result, output)
            result.pop("active_workflow_step", None)
            if reason:
                result.update(status="no_result", reason=f"{reason} · 已保存本轮数据")
            else:
                result.update(status="completed", reason="所选实验步骤和数据已保存")
        else:
            for index in range(start_step-1, len(operations)):
                result["active_step"] = index + 1
                step_started = monotonic()
                record()
                data = operations[index]()
                name = STEP_NAMES[index]
                result["steps"].append({"name": name, "elapsed": monotonic()-step_started, **data})
                result.update(active_step=None, step_elapsed=None)
                _update_summary(result)
                record()
                notify(Progress(max(0., estimate-monotonic()+started), estimate, f"{name}完成"))
            result.update(status="completed",reason="CZ 参数已校准 · Bell 态待验证")
    except Stopped:
        result.update(status="manual_stop",reason="已停止，结果保存至本次目录")
    except NoCalibration as error:
        result.update(status="no_result",reason=str(error))
    except Exception as error:
        result.update(status="fault",reason=str(error) or type(error).__name__)
    finally:
        if result["active_step"] is not None or result.get("active_workflow_step"):
            result["step_elapsed"] = monotonic()-step_started
        record()
    return result


class SimulatedCalibration:
    simulation = True
    cycle_seconds = .29
    point_overhead = 0.
    resonance_pulse_ns = 80

    def capture_calibration(self, kind, *, frequency, phase, pulse, shots, axis, values, blow, stop,
                            task=None, parameters=None):
        if stop.is_set():
            return None
        if task is not None and task != "phase_repeat":
            from .mode190 import simulated_block
            params = dict(parameters or {})
            if task == "cz_echo" and not params.get("analysis_axis") and not params.get("no_cz"):
                self.sim_index = getattr(self, "sim_index", 0) + 1
                params["seed"] = 190 + self.sim_index
                params["quality"] = .99 - min(.5, .0003*(frequency-10965)**2 +
                                              .0002*(phase-50)**2 + .00008*(pulse-185)**2)
            return simulated_block(task, params, values, shots)
        f = frequency/100
        result = []
        for value in values or [pulse]:
            if axis == "cz_1013_rf_10khz":
                f = value / 100
            elif axis == "cz_psk_deg":
                phase = value
            z = value if axis == "t_ramsey" else 0
            width = value if axis == "t_420" else pulse
            odd = .02
            if kind.startswith("共振"):
                single = .94-.82*np.exp(-.5*((f-110.2)/1.25)**2)-.33*np.exp(-.5*((f-104.)/1.2)**2)
                pair = .96-.75*np.exp(-.5*((f-110.2)/.65)**2)-.78*np.exp(-.5*((f-104.)/.85)**2)
            elif axis == "t_420":
                period = 170 if kind.startswith("Rabi") else 164
                pair = .52+.43*np.cos(2*np.pi*(width-22)/period)
                single = .53+.40*np.cos(2*np.pi*(width-22)/240)
            elif axis == "t_ramsey":
                single, pair = .94, .95
                odd = .52+.34*np.cos(2*np.pi*(z-135)/360)
            else:
                pair = .97-.105*((f-109.52)/.29)**2-.025*(phase/165)**2
                single = .37+.57*np.exp(-.5*((phase-45)/43)**2)
            if task == "phase_repeat":
                repeat = parameters["psk_repeats"]
                if parameters.get("no_cz"):
                    single, pair = .99, .98
                single = float(np.clip(single, 0, 1)) ** repeat
                pair = float(np.clip(pair, 0, 1)) ** repeat
            def count(p):
                return [int(np.clip(round(p*shots),0,shots)),shots]
            sites = [count(single-.01),count(single+.01)]
            result.append({"single":_pool(sites),"sites":sites,"pair":count(pair),"odd":count(odd)})
        return {"counts":result}

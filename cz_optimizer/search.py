"""Discrete Gaussian-process search on f (10 kHz), PSK (deg), pulse (ns)."""
from itertools import product
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc

from .calibration_plot import Curve, CYAN, GOLD, _plot
from .resonance import NoCalibration

SEARCH = (1, 3, 5)
VERIFY = (1, 2, 3, 4, 5)
STRIDE = (1, 5, 5)


def score(rows, depths):
    values = {r["blocks"]: r for r in rows if not r["no_cz"]}
    parts = [values[m] for m in depths]
    if any(not r["loaded"] for r in parts):
        raise NoCalibration("回波缺少有效双装载，不能评分")
    return float(np.mean([r["success_rate"] for r in parts]))


def posterior(points, grid):
    # Per-axis correlation lengths in hardware units. Integrate EI over uncertain measured values.
    observed = np.array([p["x"] for p in points])
    y = np.array([p["score"] for p in points])
    variance = np.array([p["variance"] for p in points])
    amplitude = max(.05, np.std(y))
    def kernel(x, z):
        diff = (x[:, None] - z) / [6, 10, 10]
        return amplitude**2 * np.exp(-.5*np.sum(diff**2, axis=2))
    cov = kernel(observed, observed)
    cross = kernel(grid, observed)
    weights = np.linalg.solve(cov+np.diag(variance), cross.T).T
    mu = y.mean() + weights @ (y-y.mean())
    sigma = np.sqrt(np.maximum(1e-12, amplitude**2-(weights*cross).sum(1)))
    # Joint posterior over the unknown latent values at previously observed points.
    k = cov + np.eye(len(y))*1e-10
    inverse = np.linalg.solve(k + np.diag(variance), k)
    latent = np.random.default_rng(190).multivariate_normal(
        y.mean()+inverse.T@(y-y.mean()), k-k@inverse, 96)
    projection = np.linalg.solve(k, cross.T).T
    s = np.sqrt(np.maximum(1e-12, amplitude**2-(projection*cross).sum(1)))[:, None]
    diff = y.mean()+projection@(latent-y.mean()).T-latent.max(axis=1)
    z = diff/s
    gain = np.mean(diff*ndtr(z)+s*np.exp(-z*z/2)/np.sqrt(2*np.pi), axis=1)
    return mu, sigma, gain


def summarize(rows, depths, rng):
    # Independent circuits at each depth. Resample complete cycles, keeping all pairs/windows together.
    tubes = []
    for m in depths:
        frames = np.array([c for r in rows if r["blocks"] == m for c in r["cycles"]])
        if not frames[:, :, 0].sum():
            raise NoCalibration("回波缺少有效装载")
        idx = rng.integers(len(frames), size=(600, len(frames)))
        samples = frames[idx].sum(1)
        loaded, retained, hit = samples.transpose(2, 0, 1)
        total = loaded.sum(1)
        with np.errstate(invalid="ignore"):
            tubes.append(np.column_stack([hit.sum(1)/(5*total), retained.sum(1)/total, hit/(5*loaded)]))
    return np.mean(tubes, axis=0)


def optimize(o, take, result, output, record, extend):
    from .mode190 import _echo_measurement
    a = [round(result["f2_mhz"]*100), result["phase_deg"], result["pulse_ns"]]
    rng = np.random.default_rng(190)
    samples, references, checks, expansions = [], [], [], []
    data = result["optimization"] = dict(initial=a, samples=samples, references=references,
                                         validation=checks, expansions=expansions, status="running")
    radius = np.array([o.bo_freq, o.bo_phase, o.bo_width])
    lower = np.array([10000, 0, 5])
    upper = np.array([12000, 180, 5000])
    lo, hi = np.maximum(a-radius, lower), np.minimum(a+radius, upper)

    def grid_points():
        return np.array(list(product(*(range(l, h+1, step) for l, h, step in zip(lo, hi, STRIDE)))))
    def observe(x, tag, rows=None, verify=False):
        depths = VERIFY if verify else SEARCH
        if rows is None:
            rows = [_echo_measurement(o, take, result["readout"], *x, m, False,
                                      shots=o.verify_shots if verify else o.echo_shots,
                                      tag="第 10 步 "+tag) for m in depths]
        draws = summarize(rows, depths, rng)
        return dict(x=x, rows=rows, score=score(rows, depths), role=tag,
                    variance=max(.000025, float(np.nanvar(draws[:, 0]))))

    def display():
        series = [(i, p["score"]) for i, p in enumerate(samples, 1)]
        refs = [(5*i, p["score"]) for i, p in enumerate(references, 1)]
        curves = [Curve("1、3、5 块平均 J", CYAN, tuple(series), dots=True)]
        if refs:
            curves.append(Curve("初始点复测", GOLD, tuple(refs), dots=True))
        _plot(output/"search.svg", "候选点序号", curves, data.get("decision", "计入损失 · 各深度等权"))
        record()

    samples.append(observe(a, "初始", [r for r in result["echo"]["rows"] if not r["no_cz"]]))
    grid = grid_points()
    if len(grid) < o.bo_initial+o.bo_steps:
        raise NoCalibration("可用格点少于搜索预算，请扩大范围")
    order = qmc.Sobol(3, scramble=True, seed=190).random_base2(8)
    proposed = [grid[np.argmin(np.sum(((grid-lo)/(hi-lo)-v)**2, axis=1))].tolist() for v in order]
    budget = o.bo_initial+o.bo_steps
    extension_start = None
    while True:
        while len(samples) < budget:
            seen = {tuple(p["x"]) for p in samples}
            available = [v for v in proposed if tuple(v) not in seen]
            if len(samples) < o.bo_initial and available:
                x = available[0]
            else:
                candidates = np.array([p for p in grid if tuple(p) not in seen])
                if extension_start == len(samples):
                    outside = np.any((candidates < old_lo) | (candidates > old_hi), axis=1)
                    if outside.any():
                        candidates = candidates[outside]
                if not len(candidates):
                    break
                _, _, gain = posterior(samples, candidates)
                x = candidates[gain.argmax()].tolist()
            samples.append(observe(x, f"搜索 {len(samples)+1}/{budget}"))
            if len(samples) % 5 == 0:
                ref = observe(a, "参考")
                references.append(ref)
                if abs(ref["score"]-samples[0]["score"]) > 3*np.sqrt(ref["variance"]+samples[0]["variance"]):
                    confirm = observe(a, "漂移复核")
                    data.setdefault("drift_checks", []).append(confirm)
                    if abs(confirm["score"]-samples[0]["score"]) > 3*np.sqrt(confirm["variance"]+samples[0]["variance"]):
                        display()
                        raise NoCalibration("初始点连续漂移，请复查共振与读出")
            display()
        measured = np.array([p["x"] for p in samples])
        mu, _, _ = posterior(samples, measured)
        best = measured[mu.argmax()]
        edge = (best == lo) | (best == hi)
        data.update(candidate=best.tolist(), boundary=bool(edge.any()), bounds=[lo.tolist(), hi.tolist()])
        if not edge.any() or len(expansions) >= o.bo_extensions:
            break
        extra = np.array([5, 10, 10])
        new_lo = np.maximum(lower, lo-extra*(best == lo))
        new_hi = np.minimum(upper, hi+extra*(best == hi))
        if np.array_equal(new_lo, lo) and np.array_equal(new_hi, hi):
            break
        confirm = observe(best.tolist(), "边界复核")
        data.setdefault("edge_checks", []).append(confirm)
        if confirm["score"]+2*np.sqrt(confirm["variance"]) < mu.max():
            break
        old_lo, old_hi = lo, hi
        extension_start = len(samples)
        lo, hi = new_lo, new_hi
        grid = grid_points()
        expansions.append([lo.tolist(), hi.tolist()])
        extend(o.bo_extra, budget)
        budget += o.bo_extra
    b = data["candidate"]
    for role, x in zip("ABBA", (a, b, b, a)):
        checks.append(observe(x, "交错复测 "+role, verify=True))
        record()
    def combine(i, j):
        return summarize(checks[i]["rows"]+checks[j]["rows"], VERIFY, rng)
    delta = combine(1, 2)-combine(0, 3)
    if not (np.isfinite(delta).mean(axis=0) >= .95).all():
        raise NoCalibration("交错复测缺少有效通道对，无法比较")
    ci = np.nanquantile(delta, [.025, .975], axis=0).T
    accept = bool(a != b and ci[0, 0] > 0 and np.all(ci[1:, 1] >= 0))
    decision = "采用 B" if accept else "未确认净改善，保留 A"
    if data["boundary"]:
        decision += " · 候选位于边界，尚未确认局部最优"
    data.update(status="completed", locked=b if accept else a, decision=decision,
                delta_ci=ci[0].tolist(), retention_ci=ci[1].tolist(), pair_ci=ci[2:].tolist())
    display()
    return data

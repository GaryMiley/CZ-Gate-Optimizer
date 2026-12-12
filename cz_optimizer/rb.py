"""Global symmetric RB. Random depth excludes state recovery."""
from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
CZ = np.diag([1, 1, 1, -1])
KET11 = np.eye(4, dtype=complex)[3]
Q = np.pi / 2


def g(u):
    return np.kron(u, u)


def r(theta, p=X):
    return np.cos(theta/2)*I - 1j*np.sin(theta/2)*p


def haar(rng):
    q = rng.normal(size=4)
    a, b, c, d = q / np.linalg.norm(q)
    return a*I - 1j*(b*X+c*Y+d*Z)


def decompose(u):
    # Chronological Z(a), X90, Z(b), X90, Z(c).
    arg_u, arg_v = np.angle(u[0])
    return np.array([arg_v-arg_u, 2*np.arctan2(abs(u[0, 0]), abs(u[0, 1])),
                     -np.pi-arg_u-arg_v]) % (2*np.pi)


def assemble(angles):
    a, b, c = angles
    return r(c, Z) @ r(Q) @ r(b, Z) @ r(Q) @ r(a, Z)


def recover(state, rng):
    def rotations(params):
        return [r(t, X*np.cos(p)+Y*np.sin(p)) for t, p in params.reshape(4, 2)]

    def residual(params):
        v = state
        for i, u in enumerate(rotations(params)):
            v = g(u) @ v
            if i < 3:
                v = CZ @ v
        return np.r_[v[:3].real, v[:3].imag]

    for _ in range(12):
        fit = least_squares(residual, rng.uniform(-np.pi, np.pi, 8), max_nfev=300,
                            gtol=1e-12, ftol=1e-12, xtol=1e-12)
        if np.linalg.norm(fit.fun) < 1e-8:
            return rotations(fit.x)
    raise ValueError("Recovery failed")


@lru_cache(maxsize=512)
def circuit(layers, seed, z90_ns=165):
    """Count random layers separately from the three CZs of recovery."""
    assert layers in range(6)
    n = layers + 3 if layers else 0
    rng = np.random.default_rng(seed)
    ops = []
    v = KET11.copy()
    if n:
        for j in range(layers):
            u = haar(rng)
            ops.append(("G"+str(j+1), u, True))
            v = CZ @ g(u) @ v
        for j, u in enumerate(recover(v, rng)):
            ops.append(("R"+str(j+1), u, j < 3))
    pad = I
    for j in range(10-len(ops)):
        u = haar(rng)
        pad = u @ pad
        ops.append(("P"+str(j+1), u, False))
    ops.append(("Inv", pad.conj().T, False))
    assert len(ops) == 11 and sum(op[2] for op in ops) == n
    assert sum(name.startswith("G") for name, _, _ in ops) == layers
    assert sum(name.startswith("R") and cz for name, _, cz in ops) == (3 if layers else 0)
    exact = quant = KET11.copy()
    gates = []
    for name, u, entangle in ops:
        angles = decompose(u)
        assert abs(abs(np.trace(u.conj().T @ assemble(angles)))/2 - 1) < 1e-12
        ticks = np.floor(angles / Q * z90_ns / 5 + .5).astype(int)
        exact = g(assemble(angles)) @ exact
        quant = g(assemble(ticks*5*Q/z90_ns)) @ quant
        if entangle:
            exact = CZ @ exact
            quant = CZ @ quant
        gates.append(dict(name=name, z_deg=np.rad2deg(angles).tolist(),
                          z_ns=(5*ticks).tolist(), cz_after=entangle))
    assert abs(1-abs(exact[3])**2) < 1e-10
    return dict(layers=layers, n=n, seed=seed, ideal=float(abs(exact[3])**2),
                rounded=float(abs(quant[3])**2), gates=gates)



def intervals(cycles, seed):
    # First sample circuits, then complete loads within each sampled circuit.
    rng = np.random.default_rng(seed)
    n, shots, _ = cycles.shape
    draws = []
    for _ in range(12):
        i = rng.integers(n, size=(50, n, 1))
        j = rng.integers(shots, size=(50, n, shots))
        loaded, kept, hits = cycles[i, j].sum(2).transpose(2, 0, 1)
        with np.errstate(invalid="ignore"):
            draws.append(np.stack([kept/loaded, hits/(5*loaded), hits/(5*kept)]).mean(2))
    metrics = {}
    for key, values in zip(("retention", "success", "conditional"), np.hstack(draws)):
        valid = values[np.isfinite(values)]
        metrics[key+"_ci"] = np.quantile(valid, [.025, .975]).tolist() if len(valid) >= 300 else None
    return metrics


def measure(o, take, result, output, record, stop):
    from .mode190 import _read, _write_report
    from .calibration import Stopped, NoCalibration
    from .calibration_plot import Curve, CYAN, GOLD, _plot
    z = result["z_ns"]
    plans = []
    for i in range(o.rb_seeds):
        # Interleave depths in a reproducible order to reduce time/depth correlation.
        for d in np.random.default_rng(o.rb_seed+i).permutation(6).tolist():
            if stop.is_set():
                raise Stopped
            plans.append(circuit(d, o.rb_seed+d*100+i, o.bell_z_quarter_ns))
    if any(p["ideal"] < .999999 or not np.isfinite(p["rounded"]) for p in plans):
        raise ValueError("RB 反演核验失败")
    _write_report(output/"rb-circuits.json", plans)
    rows, cycles = [], {d: [] for d in range(6)}
    report = result["rb"] = dict(status="running", rows=rows, z_ns=z,
                                 min_rounded=min(p["rounded"] for p in plans))
    for i, p in enumerate(plans, 1):
        args = dict(gates=p["gates"], layers=p["layers"], seed=p["seed"], t_ramsey=z)
        capture = take(f"第 14 步 RB {i}/{len(plans)} · {p['layers']} 层", round(result["f2_mhz"]*100),
                       result["phase_deg"], result["pulse_ns"], o.rb_shots, task="rb", parameters=args)
        row = _read(o, result["readout"], capture)[0]
        if not row["loaded"]:
            raise NoCalibration("RB 缺少有效双装载")
        frames = []
        for frame in capture["raw_counts"]:
            c = _read(o, result["readout"], {**capture, "raw_counts": [frame]})[0]
            frames.append([c["loaded"], c["retained"], c["population"][3]])
        cycles[p["layers"]].append(frames)
        rows.append(dict(**row, conditional=row["population"][3]/row["readouts"] if row["readouts"] else None, seed=p["seed"], layers=p["layers"], n=p["n"], rounded=p["rounded"],
                         success=row["population"][3]/(5*row["loaded"]), retention=row["retained"]/row["loaded"]))
        stats = []
        for d in range(6):
            group = [r for r in rows if r["layers"] == d]
            if group:
                metrics = {}
                for k in ("success", "retention", "conditional"):
                    v = [r[k] for r in group]
                    metrics[k] = float(np.mean(v)) if None not in v else None
                if i == len(plans):
                    metrics.update(intervals(np.asarray(cycles[d]), o.rb_seed+d))
                stats.append(dict(layers=d, circuits=len(group), **metrics))
        report["summary"] = stats
        for path, fields in (("rb-retention.svg", [("retention", "双原子留存", GOLD)]),
                             ("rb.svg", [("success", "含损失返回 J", CYAN), ("conditional", "条件返回 Q", GOLD)])):
            curves = []
            for k, label, color in fields:
                series = tuple((t["layers"], t[k]) for t in stats)
                bars = tuple(t.get(k+"_ci") for t in stats)
                curves.append(Curve(label, color, series, dots=True, intervals=bars))
            _plot(output/path, "随机层数（反演另计）", curves,
                  f"{i}/{len(plans)} 条 · 各线路等权 · 完成后显示 95% 区间 · 非单门保真度",
                  x_ticks=tuple(range(6)), x_limits=(0, 5))
        record()
    report["status"] = "completed"
    return report

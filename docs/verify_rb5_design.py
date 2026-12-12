"""Offline design check only. No instrument imports, no commands to the optimizer.
Run python docs/verify_rb5_design.py [--json] with NumPy and SciPy.
"""
import json
import sys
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


def verify_echo():
    for m in range(1, 6):
        for eps in np.linspace(-np.pi, np.pi, 37):
            u = np.diag(np.exp(1j*np.array([0, -.9, .4, -.5+np.pi+eps])))
            v = np.linalg.matrix_power(u @ g(r(np.pi)) @ u, m) @ g(r(3*Q)) @ KET11
            expected = np.cos(m*eps/2)**2
            assert abs(abs((g(r(Q)) @ v)[3])**2 - expected) < 1e-10
            vals = []
            for t in (Q/2, 3*Q/2):
                w = g(r(t) @ r(Q, Z)) @ v
                vals.append(np.vdot(w, g(Z) @ w).real)
            assert abs((vals[0]-vals[1])/2 + np.sin(m*eps)) < 1e-10


if __name__ == "__main__":
    verify_echo()
    rows = [circuit(d, 195000 + d*100+i) for d in range(6) for i in range(8)]
    if "--json" in sys.argv:
        print(json.dumps(rows, separators=(",", ":")))
    else:
        print("Echo and signed phase checked. Target |11>. Only Z time rounding modeled.")
        for d in range(6):
            values = [row["rounded"] for row in rows if row["layers"] == d]
            print(f"d={d}, CZ={d+3 if d else 0}, ideal 8/8, rounded mean {np.mean(values):.6%}, min {min(values):.6%}")

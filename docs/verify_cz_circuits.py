"""Check the ideal circuits in cz-circuit-study.html without lab hardware."""

import numpy as np
from scipy.optimize import least_squares


PAULI_X = np.array([[0, 1], [1, 0]])
PAULI_Y = np.array([[0, -1j], [1j, 0]])
PAULI_Z = np.diag([1, -1])
IDENTITY = np.eye(2)
CZ = np.diag([1, 1, 1, -1])
ZERO = np.eye(4)[:, 0].astype(complex)
ONE = np.eye(4)[:, 3].astype(complex)


def rotation(theta, phi=0):
    axis = np.cos(phi) * PAULI_X + np.sin(phi) * PAULI_Y
    return np.cos(theta / 2) * IDENTITY - 1j * np.sin(theta / 2) * axis


def global_gate(single):
    return np.kron(single, single)


def echo_probability(conditional_phase, blocks, local_a=0.4, local_b=-0.9):
    raw = np.diag(np.exp(1j * np.array([0, local_b, local_a, local_a + local_b + conditional_phase])))
    echo = raw @ global_gate(rotation(np.pi)) @ raw
    state = global_gate(rotation(-np.pi / 2)) @ ONE
    state = np.linalg.matrix_power(echo, blocks) @ state
    state = global_gate(rotation(np.pi / 2)) @ state
    return abs(state[3]) ** 2


def check_bell():
    bell = global_gate(rotation(np.pi / 4)) @ CZ @ global_gate(rotation(np.pi / 2)) @ ONE
    target = (ZERO + ONE) / np.sqrt(2)
    assert np.isclose(abs(np.vdot(target, bell)) ** 2, 1)
    for phi in np.linspace(0, np.pi, 13):
        z = np.diag(np.exp(-0.5j * phi * np.diag(PAULI_Z)))
        analyzed = global_gate(rotation(np.pi / 2)) @ global_gate(z) @ bell
        parity = np.vdot(analyzed, np.kron(PAULI_Z, PAULI_Z) @ analyzed).real
        assert np.isclose(parity, -np.cos(2 * phi))


def haar_su2(rng):
    a, b, c, d = rng.normal(size=4)
    norm = np.linalg.norm([a, b, c, d])
    return (a * IDENTITY - 1j * (b * PAULI_X + c * PAULI_Y + d * PAULI_Z)) / norm


def recovery_state(state, angles):
    for index, (theta, phi) in enumerate(angles.reshape(4, 2)):
        state = global_gate(rotation(theta, phi)) @ state
        if index < 3:
            state = CZ @ state
    return state


def symmetric_rb_example(depth, seed, common_gate_count=12):
    """Construct an ideal state recovery with exactly three CZs for depth >= 3."""
    if depth != 0 and depth < 3:
        raise ValueError("Use depth zero or a CZ depth of at least three.")
    rng = np.random.default_rng(seed)
    state = ZERO.copy()
    main_count = depth - 3 if depth else 0
    for _ in range(main_count):
        state = CZ @ global_gate(haar_su2(rng)) @ state

    if depth:
        def residual(angles):
            unwanted = recovery_state(state, angles)[1:]
            return np.r_[unwanted.real, unwanted.imag]

        for _ in range(12):
            fit = least_squares(residual, rng.uniform(-np.pi, np.pi, 8), max_nfev=250)
            if np.linalg.norm(fit.fun) < 1e-7:
                state = recovery_state(state, fit.x)
                break
        else:
            raise RuntimeError(f"State recovery failed for depth={depth}, seed={seed}")

    padding_count = common_gate_count - (main_count + 4 if depth else 0) - 1
    if padding_count < 0:
        raise ValueError("Increase the total nominal count of global rotations.")
    padding = IDENTITY.astype(complex)
    for _ in range(padding_count):
        single = haar_su2(rng)
        padding = single @ padding
        state = global_gate(single) @ state
    state = global_gate(padding.conj().T) @ state
    return abs(state[0]) ** 2


if __name__ == "__main__":
    check_bell()
    for m in (1, 2, 3, 5, 9):
        for chi in (0, 0.2, np.pi, np.pi + 0.1):
            expected = np.sin(m * chi / 2) ** 2 if m % 2 else np.cos(m * chi / 2) ** 2
            assert np.isclose(echo_probability(chi, m), expected)
    print("Ideal Bell population, parity sign, and echo probabilities verified.")
    for depth in (0, 3, 4, 6, 8, 10):
        errors = [abs(1 - symmetric_rb_example(depth, seed)) for seed in range(8)]
        assert max(errors) < 1e-10
        print(f"Symmetric RB depth {depth:2d}: 8 seeds, max return error {max(errors):.2e}")

"""Measurement types and fixed reference-point simulation."""

from dataclasses import dataclass, field
from math import exp, sqrt
import random
from threading import Event


@dataclass(frozen=True, order=True)
class Point:
    pulse_ns: int
    frequency_step: int
    phase_deg: int

    @property
    def frequency_mhz(self) -> float:
        return self.frequency_step / 100


@dataclass(frozen=True)
class Count:
    success: int
    total: int

    def __post_init__(self) -> None:
        if not 0 <= self.success <= self.total:
            raise ValueError("回捕数必须在 0 与有效样本数之间。")

    @property
    def rate(self) -> float | None:
        return self.success / self.total if self.total else None

    def interval(self, shots: int) -> tuple[float, float]:
        """Approximate Wilson interval using at most one independent sample per shot."""
        n = min(shots, self.total)
        if not n:
            return 0., 1.
        value = self.success / self.total
        z = 1.96
        denominator = 1 + z * z / n
        center = (value + z * z / (2 * n)) / denominator
        margin = z * sqrt((value * (1 - value) + z * z / (4 * n)) / n) / denominator
        return max(0., center - margin), min(1., center + margin)


@dataclass(frozen=True)
class Measurement:
    point: Point
    shots: int
    pair: Count
    single: Count
    source: str = ""
    pair_groups: tuple[Count, ...] = ()
    single_groups: tuple[Count, ...] = ()


@dataclass(frozen=True)
class ReferenceSettings:
    point: Point = field(default_factory=lambda: Point(265, 11050, 45))
    shots: int = 50

    def validate(self) -> None:
        point = self.point
        if not (isinstance(point, Point) and type(point.pulse_ns) is int
                and 150 <= point.pulse_ns <= 350 and point.pulse_ns % 5 == 0
                and type(point.frequency_step) is int and 10700 <= point.frequency_step <= 11300
                and type(point.phase_deg) is int and 0 <= point.phase_deg <= 180):
            raise ValueError("参考点超出硬件允许范围，或与步长不符。")
        if type(self.shots) is not int or not 1 <= self.shots <= 100000:
            raise ValueError("参考点采样次数须在 1–100000 之间。")


@dataclass(frozen=True)
class Progress:
    remaining: float
    estimated_total: float
    message: str


class SimulationBackend:
    """Seeded, time-compressed synthetic data. It never opens a device."""

    cycle_seconds = .30830324
    point_overhead = 0.
    simulated = True

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def measure(self, point: Point, shots: int, stop: Event) -> Measurement | None:
        if stop.is_set():
            return None
        phase_error = (point.phase_deg - 45 + 90) % 180 - 90
        dt = (point.pulse_ns - 265) / 85
        df = (point.frequency_mhz - 110.5 - .15 * dt) / 1.65
        distance = dt * dt + df * df
        pair_rate = .79 + .143 * exp(-distance) - .045 * (phase_error / 90) ** 2
        single_rate = .75 + .193 * exp(-distance - (phase_error / 44) ** 2)
        pair_total = max(1, round(shots * 2.35))
        single_total = max(1, round(shots * 1.88))
        return Measurement(
            point, shots,
            Count(sum(self.rng.random() < pair_rate for _ in range(pair_total)), pair_total),
            Count(sum(self.rng.random() < single_rate for _ in range(single_total)), single_total),
            "模拟数据",
        )

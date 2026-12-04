"""Render calibration curves as standalone SVGs for the desktop and the run archive."""
from dataclasses import dataclass
from html import escape


PLOT_PAGES = (
    ("1013 共振 P00", "resonance.svg"),
    ("Rabi 振荡", "rabi.svg"),
    ("频率与相位", "phase.svg"),
    ("脉宽复核", "pulse-width.svg"),
    ("Z 补偿", "z-compensation.svg"),
)
CYAN = "#88c0d0"
GOLD = "#ebcb8b"
WHITE = "#eceff4"
PHASE_COLORS = (CYAN, "#a3be8c", "#b48ead", "#e5968e", "#7f9dda", "#51c5b8")


@dataclass(frozen=True)
class Curve:
    label: str
    color: str
    points: tuple
    dashed: bool = False
    dots: bool = False
    stroke_width: float = 2


def rates(values, counts):
    return tuple((x, won / total if total else None)
                 for x, (won, total) in zip(values, counts, strict=True))


def _recapture_curves(values, rows, *, dashed=False):
    return tuple(Curve(label, color, rates(values, (row[key] for row in rows)), dashed=dashed, dots=True)
                 for label, color, key in (("单原子回捕", CYAN, "single"), ("双原子回捕", GOLD, "pair")))


def _plot(path, unit, curves, note="", *, line_at=None, selected=None, x_ticks=()):
    legends = [curve for curve in curves if curve.label]
    extra = max(0, (len(legends) + 2) // 3 - 2) * 19
    left, top, width, height = 63, 60 + extra, 624, 199
    xs = [x for curve in curves for x, _ in curve.points]
    low, high = min(xs), max(xs)
    if low == high:
        low, high = low - 1, high + 1

    def transform(x, y):
        return left + width * (x - low) / (high - low), top + height * (1 - min(1, max(0, y)))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{323+extra}" viewBox="0 0 720 {323+extra}">',
        f'<rect width="720" height="{323+extra}" fill="#161d28"/>',
        '<g fill="#eceff4" font-family="Microsoft YaHei UI, Microsoft YaHei, sans-serif" font-size="12">',
    ]
    for i, curve in enumerate(legends):
        x = left + (i % 3) * 207
        y = 22 + (i // 3) * 19
        dash = ' stroke-dasharray="4 3"' if curve.dashed else ""
        parts.append(f'<path d="M{x} {y-4}h16" stroke="{curve.color}" stroke-width="{curve.stroke_width}"{dash}/>')
        parts.append(f'<text x="{x+23}" y="{y}">{escape(curve.label)}</text>')
    for percentage in range(0, 101, 25):
        _, y = transform(low, percentage / 100)
        parts.append(f'<path d="M{left} {y}h{width}" stroke="#45556a"/>')
        parts.append(f'<text x="{left-11}" y="{y+4}" text-anchor="end">{percentage}%</text>')
    for value in x_ticks or (low + (high - low) * i / 4 for i in range(5)):
        x, _ = transform(value, 0)
        tick = f"{value:.2f}".rstrip("0").rstrip(".")
        parts.append(f'<text x="{x:.2f}" y="{278+extra}" text-anchor="middle">{tick}</text>')
    if line_at is not None:
        x, _ = transform(line_at, 0)
        parts.append(f'<path d="M{x:.2f} {top}v{height}" stroke="{WHITE}" stroke-dasharray="5 4"/>')
    for curve in sorted(curves, key=lambda item: item.stroke_width):
        segment = []
        dash = ' stroke-dasharray="4 3"' if curve.dashed else ""
        for x, y in (*curve.points, (None, None)):
            if y is None:
                if len(segment) > 1:
                    parts.append(f'<polyline points="{" ".join(segment)}" fill="none" stroke="{curve.color}" stroke-width="{curve.stroke_width}"{dash}/>')
                segment.clear()
                continue
            px, py = transform(x, y)
            segment.append(f"{px:.2f},{py:.2f}")
            if curve.dots:
                parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.6" fill="{curve.color}"/>')
    if selected is not None:
        x, y = transform(*selected)
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{WHITE}" stroke="#161d28"/>')
    parts.append(f'<text x="375" y="{297+extra}" text-anchor="middle">{escape(unit)}</text>')
    if note:
        parts.append(f'<text x="{left}" y="{315+extra}" fill="#adbbcd">{escape(note)}</text>')
    parts.append('</g></svg>')
    temporary = path.with_suffix(".svg.tmp")
    temporary.write_text("\n".join(parts), encoding="utf-8")
    temporary.replace(path)


def resonance_plot(path, coarse, coarse_rows, fine=(), fine_rows=(), fit=None):
    curves = [Curve("集体 P00 实测" if not fine else "集体 P00 粗扫", CYAN,
                    rates((f / 100 for f in coarse), (row["pair"] for row in coarse_rows)), dashed=True, dots=True)]
    if fine:
        curves.append(Curve("集体 P00 细扫", GOLD,
                            rates((f / 100 for f in fine), (row["pair"] for row in fine_rows)), dots=True))
    note = "分母为有效双装载组数"
    if fit is None:
        _plot(path, "1013 RF（MHz）", curves, note)
    else:
        k, n = fit["lowest_count"]
        if "fit_parameters" in fit:
            base, depth, center, gamma = fit["fit_parameters"]
            start, end = fit["fit_start_mhz"], coarse[-1]/100
            x = (start + (end-start)*index/120 for index in range(121))
            curves.append(Curve("右谷洛伦兹拟合", GOLD,
                                tuple((f, base-depth/(1+((f-center)/gamma)**2)) for f in x)))
            note = (f"拟合 f₀ {fit['f0_mhz']:.2f} MHz · 实测最低 {fit['lowest_mhz']:.2f} MHz"
                    f"（{k}/{n}）· 拟合起点 {start:.2f} MHz")
        else:
            note = f"粗扫最低 {fit['coarse_min_mhz']:.2f} MHz · 细扫最低 f₀ {fit['lowest_mhz']:.2f} MHz（{k}/{n}）"
        _plot(path, "1013 RF（MHz）", curves, note, line_at=fit["f0_mhz"], selected=(fit["lowest_mhz"], k/n))


def rabi_plot(path, widths, rows, fitted=()):
    curves = [Curve("集体 P00 实测", GOLD, rates(widths, (row["pair"] for row in rows)),
                    dashed=bool(fitted), dots=True)]
    note, line_at = "单脉冲宽度扫描", None
    if fitted:
        period, line_at, fit = fitted
        curves.append(Curve("集体 P00 拟合", CYAN, fit))
        note = f"集体周期 {period:.1f} ns · 集体首次回升 {line_at:.1f} ns"
    _plot(path, "单段 420 脉宽（ns）", curves, note, line_at=line_at)


def phase_plot(path, phase_cache, phases, f1, statistics, *, selected=None):
    selected_freq, angle = selected or (None, None)
    curves = []
    marker = None
    note = f"f₁ {f1/100:.2f} MHz · 已采 {len(phase_cache)} 个频点 · 方差单位为百分点²"
    for index, item in enumerate(statistics):
        frequency, variance = item["frequency_step"], item["p00_variance"]
        points = rates(phases, (row["pair"] for row in phase_cache[frequency]))
        caption = f"{frequency/100:.2f} MHz"
        caption += f"  σ² {variance*10000:.1f}" if variance is not None else "  缺相位数据"
        if frequency == selected_freq:
            curves.append(Curve(caption + "  选中", GOLD, points, dots=True, stroke_width=3))
            note = (f"f₁ {f1/100:.2f} MHz · 方差最低 f₂ {frequency/100:.2f} MHz"
                    f" · 平均 P00 {item['p00_mean']:.1%}")
            if angle is not None:
                note += f" · 选中 {angle}°"
                marker = points[phases.index(angle)]
        else:
            curves.append(Curve(caption, PHASE_COLORS[index % len(PHASE_COLORS)], points, dots=True))
    _plot(path, "420 PSK 相位（°） · 双原子 P00", curves, note,
          line_at=angle, selected=marker, x_ticks=phases if len(phases) <= 13 else ())


def width_plot(path, widths, rows, *, selected=None):
    note, pulse = "单脉冲集体回升峰扫描", None
    if selected is not None:
        pulse, phase, verified = selected
        k, n = verified["pair"]
        note = f"选中每段 {pulse} ns · 双脉冲在 {phase}° 复核 · 双原子回捕 {k}/{n}"
    _plot(path, "单段 420 脉宽（ns）", _recapture_curves(widths, rows), note, line_at=pulse)


def z_plot(path, coarse, coarse_rows, fine=(), fine_rows=(), *, selected=None, population="odd"):
    title = "内态偶态" if population == "even" else "吹飞奇态"
    reference = "无 CZ 留存" if population == "even" else "无吹飞双原子留存"
    curves = [Curve(f"{title} · 粗扫", CYAN, rates(coarse, (row[population] for row in coarse_rows)),
                    dashed=True, dots=True)]
    if fine:
        curves.append(Curve(f"{title} · 细扫", CYAN, rates(fine, (row[population] for row in fine_rows)), dots=True))
    note, z, marker = "", None, None
    if selected is not None:
        z, (odd, n), (keep, total) = selected
        marker = (z, odd/n) if n else None
        curves.append(Curve(reference, GOLD, rates((z,), ((keep, total),)), dots=True))
        note = f"选中 {z} ns · {title} {odd}/{n} · {reference} {keep}/{total}"
    _plot(path, "Z 补偿时长（ns）", curves, note, line_at=z, selected=marker)

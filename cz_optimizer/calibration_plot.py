"""Render calibration curves as standalone SVGs for the desktop and the run archive."""
from dataclasses import dataclass
from html import escape
from math import cos, radians, sin


PLOT_PAGES = (
    ("1013 共振 P00", "resonance.svg"),
    ("Rabi 振荡", "rabi.svg"),
    ("频率与相位", "phase.svg"),
    ("脉宽复核", "pulse-width.svg"),
    ("Z 补偿", "z-compensation.svg"),
)
MODE190_EXTRA_PLOT_PAGES = (
    ("Bell 布居", "bell-population.svg"),
    ("Bell 宇称", "bell-parity.svg"),
    ("双 CZ 回波", "cz-echo.svg"),
    ("回波相位诊断", "cz-echo-phase.svg"),
    ("贝叶斯搜索", "search.svg"),
    ("RB 留存", "rb-retention.svg"),
    ("RB 返回", "rb.svg"),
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
    bar_width: float = 0
    intervals: tuple = ()


def rates(values, counts):
    return tuple((x, won / total if total else None)
                 for x, (won, total) in zip(values, counts, strict=True))


def _recapture_curves(values, rows, *, dashed=False):
    return tuple(Curve(label, color, rates(values, (row[key] for row in rows)), dashed=dashed, dots=True)
                 for label, color, key in (("单原子回捕", CYAN, "single"), ("双原子回捕", GOLD, "pair")))


def _plot(path, unit, curves, note="", *, line_at=None, selected=None, x_ticks=(), x_labels=(),
          x_limits=None, y_range=(0, 1)):
    legends = [curve for curve in curves if curve.label]
    extra = max(0, (len(legends) + 2) // 3 - 2) * 19
    left, top, width, height = 63, 60 + extra, 624, 199
    xs = [x for curve in curves for x, _ in curve.points]
    low, high = x_limits or (min(xs), max(xs))
    if low == high:
        low, high = low - 1, high + 1
    bottom, upper = y_range

    def transform(x, y):
        return (left + width * (x - low) / (high - low),
                top + height * (upper - min(upper, max(bottom, y))) / (upper - bottom))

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
    for percentage in range(round(100 * bottom), round(100 * upper) + 1, 25):
        _, y = transform(low, percentage / 100)
        parts.append(f'<path d="M{left} {y}h{width}" stroke="#45556a"/>')
        parts.append(f'<text x="{left-11}" y="{y+4}" text-anchor="end">{percentage}%</text>')
    for index, value in enumerate(x_ticks or (low + (high - low) * i / 4 for i in range(5))):
        x, _ = transform(value, 0)
        tick = x_labels[index] if x_labels else f"{value:.2f}".rstrip("0").rstrip(".")
        parts.append(f'<text x="{x:.2f}" y="{278+extra}" text-anchor="middle">{tick}</text>')
    if line_at is not None:
        x, _ = transform(line_at, 0)
        parts.append(f'<path d="M{x:.2f} {top}v{height}" stroke="{WHITE}" stroke-dasharray="5 4"/>')
    for curve in sorted(curves, key=lambda item: item.stroke_width):
        segment = []
        dash = ' stroke-dasharray="4 3"' if curve.dashed else ""
        for x, y in (*curve.points, (None, None)):
            if y is None:
                if len(segment) > 1 and curve.stroke_width and not curve.bar_width:
                    parts.append(f'<polyline points="{" ".join(segment)}" fill="none" stroke="{curve.color}" stroke-width="{curve.stroke_width}"{dash}/>')
                segment.clear()
                continue
            px, py = transform(x, y)
            segment.append(f"{px:.2f},{py:.2f}")
            if curve.bar_width:
                bar = width * curve.bar_width / (high - low)
                parts.append(f'<rect x="{px-bar/2:.2f}" y="{py:.2f}" width="{bar:.2f}" '
                             f'height="{top+height-py:.2f}" fill="{curve.color}" opacity=".8"/>')
                parts.append(f'<text x="{px:.2f}" y="{max(51, py-5):.2f}" text-anchor="middle" '
                             f'font-size="10">{y:.1%}</text>')
            elif curve.dots:
                parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.6" fill="{curve.color}"/>')
        if curve.intervals:
            for (x, value), interval in zip(curve.points, curve.intervals, strict=True):
                if value is None or interval is None:
                    continue
                px, first = transform(x, interval[0])
                _, last = transform(x, interval[1])
                parts.append(f'<path d="M{px:.2f} {first:.2f}V{last:.2f} '
                             f'M{px-4:.2f} {first:.2f}h8 M{px-4:.2f} {last:.2f}h8" '
                             f'stroke="{curve.color}" stroke-width="1" opacity=".75"/>')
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
            start, end = fit["fit_start_mhz"], fit.get("fit_end_mhz", coarse[-1]/100)
            x = (start + (end-start)*index/120 for index in range(121))
            curves.append(Curve("右谷洛伦兹拟合", GOLD,
                                tuple((f, base-depth/(1+((f-center)/gamma)**2)) for f in x)))
            note = (f"拟合 f₀ {fit['f0_mhz']:.2f} MHz · 实测最低 {fit['lowest_mhz']:.2f} MHz"
                    f"（{k}/{n}）· 标准误 {fit.get('center_se_mhz',0):.3f} · 半高全宽 {2*gamma:.2f} MHz")
        else:
            note = f"粗扫最低 {fit['coarse_min_mhz']:.2f} MHz · 细扫最低 f₀ {fit['lowest_mhz']:.2f} MHz（{k}/{n}）"
        _plot(path, "1013 RF（MHz）", curves, note, line_at=fit["f0_mhz"], selected=(fit["lowest_mhz"], k/n))


def rabi_plot(path, widths, rows, fitted=()):
    curves = [Curve("集体 P00 实测", GOLD, rates(widths, (row["pair"] for row in rows)),
                    dashed=bool(fitted), dots=True)]
    note, line_at = "单脉冲宽度扫描", None
    if fitted:
        period, line_at, fit = fitted[:3]
        curves.append(Curve("集体 P00 拟合", CYAN, fit))
        note = f"集体周期 {period:.1f} ns · 集体首次回升 {line_at:.1f} ns"
        if len(fitted) > 3:
            note += f" · 振幅衰减时间 τ {fitted[3]:.1f} ns"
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


def bell_plots(output, direct, phases_deg, *, correction=None, pop_intervals=None, parity_intervals=None):
    """Write the measured and readout-corrected Bell populations and parity separately."""
    (_, population_file), (_, parity_file) = MODE190_EXTRA_PLOT_PAGES[:2]
    parity_curves = []
    population_curves = []
    phases = tuple(phases_deg)
    phase_fit = [phases[0] + (phases[-1] - phases[0]) * i / 180 for i in range(181)]
    parity_curves.append(Curve("理想 Φ⁺", "#74879d",
                              tuple((phi, -cos(radians(2 * phi))) for phi in phase_fit),
                              dashed=True, stroke_width=1))
    reports = [("直接判态", CYAN, direct, tuple(pop_intervals or ()), tuple(parity_intervals or ()))]
    if correction is not None:
        reports.append(("读出校正估计", GOLD, correction, (), ()))
    for index, (label, color, report, p_intervals, q_intervals) in enumerate(reports):
        offset = (index - .5) * .34 if correction is not None else 0
        populations = tuple((i + offset, value) for i, value in enumerate(report["population"]))
        population_curves.append(Curve(label, color, populations, bar_width=.30 if correction is not None else .45,
                                       intervals=p_intervals))
        coefficients = report["parity_offset"], report["parity_cosine"], report["parity_sine"]
        fitted = tuple((phi, coefficients[0] + coefficients[1] * cos(radians(2 * phi)) +
                        coefficients[2] * sin(radians(2 * phi))) for phi in phase_fit)
        parity_curves.extend((Curve(label, color, fitted, dashed=index > 0),
                              Curve("", color, tuple(zip(phases, report["parity"], strict=True)),
                                    dots=True, stroke_width=0, intervals=q_intervals)))
    grouped = " · 误差条按实验循环重采样" if pop_intervals or parity_intervals else ""
    population_note = f"偶态布居 {direct['even_population']:.1%} · 双留存 {direct['retained']}/{direct['loaded']}"
    parity_note = f"固定目标保真度 {direct['fidelity']:.1%} · 振幅 {direct['contrast']:.1%}"
    if correction is not None:
        population_note += f" · 校正偶态 {correction['even_population']:.1%}"
        parity_note += f" · 校正保真度／振幅 {correction['fidelity']:.1%}／{correction['contrast']:.1%}"
    _plot(output / population_file, "双原子内态（留存条件）", population_curves, population_note + grouped,
          x_ticks=(0, 1, 2, 3), x_labels=("|00⟩", "|01⟩", "|10⟩", "|11⟩"), x_limits=(-.55, 3.55))
    _plot(output / parity_file, "实际分析相位（°）", parity_curves, parity_note + grouped,
          y_range=(-1, 1))


def echo_plot(path, rows):
    """Plot echo success and physical retention against the number of CZ pulses."""
    data = sorted((row for row in rows if not row.get("no_cz") or not row["depth"]), key=lambda row: row["depth"])
    reference = sorted((row for row in rows if row.get("no_cz") and row["depth"]), key=lambda row: row["depth"])
    curves = [Curve(label, color, tuple((row["depth"], row[key]) for row in data), dots=True,
                    intervals=tuple(row.get(interval) for row in data))
              for label, color, key, interval in (
                  ("11 成功率（计入损失）", CYAN, "success_rate", "success_interval"),
                  ("双原子留存", GOLD, "retention", "retention_interval"),
              )]
    if reference:
        curves.append(Curve("无激发对照留存", WHITE, tuple((row["depth"], row["retention"]) for row in reference),
                            dashed=True, dots=True, intervals=tuple(row.get("retention_interval") for row in reference)))
    _plot(path, "总 CZ 次数", curves, "分母为重排后的有效双装载组数",
          x_ticks=tuple(sorted({row["depth"] for row in rows})))


def echo_phase_plot(path, report):
    curves = []
    for no_cz, label, color in ((True, "等时无激发", GOLD), (False, "有 CZ", CYAN)):
        rows = [row for row in report["rows"] if row["no_cz"] == no_cz]
        curves.append(Curve(label, color, tuple((index, row["parity"]) for index, row in enumerate(rows)),
                            dots=True, intervals=tuple(row["parity_interval"] for row in rows)))
    offset = report["offset_deg"]
    note = (f"相位偏差 {offset:+.1f}° · 95% 区间 [{report['interval_deg'][0]:+.1f}°, "
            f"{report['interval_deg'][1]:+.1f}°] · {report['direction']}")
    _plot(path, "全局分析轴", curves, note, x_ticks=(0, 1), x_labels=("Z+X", "Z−X"),
          x_limits=(-.25, 1.25), y_range=(-1, 1))

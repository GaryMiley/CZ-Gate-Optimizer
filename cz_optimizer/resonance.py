"""MODE 190 right-dip search. Frequencies on the wire are in 10 kHz units."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks


class NoCalibration(Exception):
    pass


def cache_key(options, mode, config=None):
    keys = [mode, options.arm_mode, options.resonance_pulse_ns, options.manual_thresholds,
            options.external_frequency_sweep]
    if config:
        for key in ("project", "variables", "excitation_sequence", "pairs", "channels", "singles", "frequency_device",
                    "fpga_port", "lab_devices"):
            name = str(getattr(config, key, ""))
            keys.append(name)
            if key in ("project", "variables", "excitation_sequence", "lab_devices") and name and Path(name).is_file():
                keys.append(hashlib.sha256(Path(name).read_bytes()).hexdigest())
    return hashlib.sha256(json.dumps(keys).encode()).hexdigest()


def cache_file(folder, key):
    return Path(folder) / f"cz-resonance-{key[:16]}.json"


def history(path, key, hours, now=None):
    try:
        d = json.loads(path.read_text("utf8"))
        age = (time.time() if now is None else now) - d["finished"]
        f = d["f0_mhz"]
        if d["config"] == key and 0 <= age < hours * 3600 and 100 <= f <= 120:
            return round(f * 100)
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def window(center, options):
    half, step = options.fine_half, options.fine_step
    start = max(10000, min(12000-2*half, center-half))
    return list(range(start, start+2*half+1, step))


def locate(frequencies, rows, threshold, full):
    pts = [(f/100, *row["pair"]) for f, row in zip(frequencies, rows, strict=True) if row["pair"][1]]
    if len(pts) < 7:
        raise NoCalibration("右谷拟合的有效频点不足")
    x, k, n = np.array(pts).T
    y = k/n
    step = np.median(np.diff(x))
    smooth = gaussian_filter1d(y, max(.65, .22/step), mode="nearest")
    dips = find_peaks(-smooth, prominence=.14, distance=max(2, round(1.25/step)))[0]
    # Select by frequency BEFORE checking depth. A failed right dip never promotes the left dip.
    dips = [i for i in dips if min(y[i-1], y[i+1]) < smooth[i]+.30
            and max(x[i]-x[i-1], x[i+1]-x[i]) <= 2.1*step]
    if len(dips) < (2 if full else 1):
        raise NoCalibration("全搜未分辨两个宽谷" if full else "局部右谷两侧回升不足")
    i = dips[-1]
    peaks = find_peaks(smooth[:i+1], prominence=.10)[0]
    start = int(peaks[-1]) if len(peaks) else 0
    nearby = np.flatnonzero((abs(x-x[i]) <= max(.401, step+.001)) & (np.arange(len(x)) >= start))
    low = nearby[y[nearby].argmin()]
    if y[low] >= threshold:
        raise NoCalibration(f"右谷实测最低 P00 {y[low]:.1%} 未低于 {threshold:.1%}")
    if full:
        return round(x[i]*100)
    if len(x)-start < 7 or i-start < 2 or len(x)-1-i < 2:
        raise NoCalibration("右谷两侧有效采样不足")
    return x, k, n, i, low, start, step


def fit_right_valley(frequencies, rows, threshold=.30):
    x, k, n, i, low, start, step = locate(frequencies, rows, threshold, False)
    f, y = x[start:], (k/n)[start:]

    def residual(p):
        base, fraction, center, width = p
        return (base*(1-fraction/(1+((f-center)/width)**2))-y)*np.sqrt(n[start:])

    fit = least_squares(residual, [.95, .8, x[i], min(1., np.ptp(f))],
                        bounds=([.05, .03, f[0], step/3], [1., 1., f[-1], np.ptp(f)]),
                        loss="soft_l1", f_scale=.6)
    base, fraction, center, width = map(float, fit.x)
    if not fit.success or min(center-f[0], f[-1]-center) < step or (
            min(y[:2].mean(), y[-2:].mean())-base*(1-fraction) < .12):
        raise NoCalibration("洛伦兹拟合未能确认完整右谷")
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * (2*fit.cost/(len(f)-4))
    return dict(f0_mhz=int(center*100+.5)/100, raw_center_mhz=center,
                center_se_mhz=float(np.sqrt(max(0, cov[2, 2]))), fwhm_mhz=2*width,
                lowest_mhz=float(x[low]), lowest_count=[int(k[low]), int(n[low])],
                fit_start_mhz=float(f[0]), fit_end_mhz=float(f[-1]),
                fit_parameters=[base, base*fraction, center, width], selection="right_valley_lorentzian")


def measure(options, scan, draw, center, fallback):
    from .calibration_plot import resonance_plot
    coarse, rows, attempts = [], [], []
    for full in ([True] if center is None else [False, True]):
        if full:
            coarse = list(range(10000, 12001, options.full_step))
            rows = scan("共振全搜", coarse, options.full_shots)
            resonance_plot(draw, coarse, rows)
            center = locate(coarse, rows, options.valley_threshold, True)
        fine = window(center, options)
        local = scan("共振局部", fine, options.fine_shots)
        attempts.append(dict(center=center, points=fine, counts=[r["pair"] for r in local]))
        args = (coarse, rows, fine, local) if full else (fine, local)
        resonance_plot(draw, *args)
        try:
            fit = fit_right_valley(fine, local, options.valley_threshold)
        except NoCalibration as exc:
            if full:
                raise
            attempts[-1]["rejection"] = str(exc)
            fallback(str(exc))
            continue
        resonance_plot(draw, *args, fit=fit)
        return dict(**fit, full_points=coarse, full_counts=[r["pair"] for r in rows],
                    local_scans=attempts, finished=time.time())

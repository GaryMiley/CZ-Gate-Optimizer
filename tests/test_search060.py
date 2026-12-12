import json
from threading import Event
import numpy as np
import pytest

from cz_optimizer.calibration import (CalibrationOptions, NoCalibration, SimulatedCalibration,
                                      mode190_plan, run_calibration, scan_seconds)
from cz_optimizer.resonance import cache_key, history, locate, window
from cz_optimizer.search import score
from cz_optimizer.rb import circuit

O = CalibrationOptions(arm_mode=190, external_frequency_sweep=True, ni_phase_sweep=True)


def test_sweep_limits_and_estimate():
    assert window(10005, O) == list(range(10000, 10401, 20))
    assert window(11980, O) == list(range(11600, 12001, 20))
    assert scan_seconds(O, 1, 0) == 748 and scan_seconds(O, 1, 0, True) == 420
    assert O.phase_frequency_offsets == (15, 20, 25)


def test_history_clock_and_isolation(tmp_path):
    key = cache_key(O, "hardware")
    cache = tmp_path/"center.json"
    cache.write_text(json.dumps(dict(finished=80000, f0_mhz=108.35, config=key)))
    assert history(cache, key, 24, 80000+86399) == 10835
    assert history(cache, key, 24, 80000+86400) is None
    assert history(cache, key, 24, 79999) is None
    assert history(cache, cache_key(O, "simulation"), 24, 80080) is None
    assert history(cache, key, 1, 85000) is None


def test_right_dip_priority_and_strict_threshold():
    x = np.arange(10000, 12001, 50)
    y = .95-.88*np.exp(-((x-10400)/120)**2)-.65*np.exp(-((x-11100)/120)**2)
    rows = [{"pair": [round(t*100), 100]} for t in y]
    with pytest.raises(NoCalibration, match="未低于 30.0%"):
        locate(x, rows, .3, True)
    assert locate(x, rows, .31, True) == 11100
    flat = [{"pair": [1 if i == 10 else 95, 100]} for i in range(len(y))]
    with pytest.raises(NoCalibration):
        locate(x, flat, .3, False)
    with pytest.raises(NoCalibration):
        locate(x, [{"pair": [0, 0]}]*len(y), .3, True)


def test_history_force_and_one_fallback(tmp_path):
    class Rig(SimulatedCalibration):
        def __init__(self):
            self.calls = []
            self.failed = False

        def capture_calibration(self, kind, **request):
            self.calls.append(kind)
            response = super().capture_calibration(kind, **request)
            if self.failed and kind == "共振局部":
                for row in response["counts"]:
                    row["pair"] = [20, 20]
            return response
    rig = Rig()
    def run(i, **params):
        rig.calls.clear()
        return run_calibration(O, rig, tmp_path/str(i), Event(), rerun_steps=(5,), **params)
    assert run(1)["status"] == "completed"
    assert rig.calls == ["共振全搜", "共振局部"]
    assert run(2)["status"] == "completed"
    assert rig.calls == ["共振局部"]
    assert run(3, force_full=True)["status"] == "completed"
    assert rig.calls == ["共振全搜", "共振局部"]
    cache = next(tmp_path.glob("cz-resonance*.json"))
    before = cache.read_bytes()
    rig.failed = True
    assert run(4)["status"] == "no_result"
    assert rig.calls == ["共振局部", "共振全搜", "共振局部"]
    assert cache.read_bytes() == before


def test_different_depth_budgets_and_legacy_checkpoint():
    rows = [dict(blocks=i, no_cz=False, loaded=10, success_rate=i%2) for i in range(1, 6)]
    assert score(rows, (1, 3, 5)) == 1
    assert score(rows, range(1, 6)) == .6
    with pytest.raises(ValueError):
        mode190_plan({"echo": {"status": "completed"}, "bell": {"overall": {"fidelity": .9}}}, 9)


@pytest.mark.parametrize("d", range(6))
def test_recovery_and_ticks(d):
    p = circuit(d, 1234+d, 165)
    assert p["ideal"] == pytest.approx(1)
    assert p["n"] == (d+3 if d else 0)
    assert len(p["gates"]) == 11
    assert all(t%5 == 0 for g in p["gates"] for t in g["z_ns"])

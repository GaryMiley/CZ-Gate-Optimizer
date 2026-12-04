"""Expand local characterization recipes onto explicitly mapped FPGA outputs."""
from copy import deepcopy
import json
from pathlib import Path


def _time(value, label, minimum=5):
    if type(value) is not int or value < minimum or value % 5:
        raise ValueError(f"{label} 须为有效的 5 ns 网格时长")
    return value


def read_addressing(path, pairs):
    if not path:
        return None
    with Path(path).open(encoding="utf-8-sig") as stream:
        profile = json.load(stream)
    if not isinstance(profile, dict) or profile.get("verified") is not True:
        raise ValueError("寻址配置须由现场核对并写入 verified: true")
    if profile.get("pair") not in pairs:
        raise ValueError("寻址原子对须属于本轮双原子分组，顺序对应 A、B")
    _time(profile.get("x_pi2_ns"), "全局 X(π/2)")
    _time(profile.get("x_pi4_ns"), "全局 X(π/4)")
    _time(profile.get("gap_ns", 2000), "脉冲间隔")
    for site in ("A", "B"):
        item = profile.get(site)
        if not isinstance(item, dict) or not isinstance(item.get("gate"), str) or not item["gate"].strip():
            raise ValueError(f"寻址配置缺少 {site} 的 FPGA 门控通道")
        selectors = item.get("select", {})
        if (not isinstance(selectors, dict) or any(not isinstance(key, str) or type(val) is not bool
                                                   for key, val in selectors.items())
                or item["gate"] in selectors):
            raise ValueError(f"{site} 的寻址选择信号须为通道到布尔值的映射")
        _time(item.get("pi_ns"), f"{site} 的 Z(π)")
        _time(item.get("setup_ns", 0), f"{site} 的寻址预置", minimum=0)
    if (profile["A"]["gate"], profile["A"].get("select", {})) == (
            profile["B"]["gate"], profile["B"].get("select", {})):
        raise ValueError("A、B 需要可区分的已验证寻址输出")
    return profile


def build_local_timing(project, operations, addressing):
    """Replace only the coherent body of the five-readout Bell template."""
    from fpga_python_control.logic_templates import expand_logic_stage
    from fpga_python_control.models import PulseGroupMember, Stage
    from fpga_python_control.shared_variables import apply_shared_values

    apply_shared_values(project)
    names = {stage.name: stage for stage in project.stages}
    pump = project.stages.index(names["PUMP"])
    readout = project.stages.index(names["RAMP_TRAP_1"])
    cz = names["PSK"]
    correction = names["Z CORRECTION"]
    cz_duration = expand_logic_stage(project, cz).stage.duration_ns
    timing = []
    baseline = {"dipole": True, "shutter_pgc_3D": True}
    known_ttl = project.hardware.ttl_bit_assignments
    protected = {
        "BZ_sync", "BZ_trigger", "frequency_scan", "cooling", "repump", "probe_fast",
        "dipole", "pump", "microwave", "Rydberg_420", "Rydberg_1013", "Rydberg_420_PSK",
        "shutter_pgc_3D",
    }
    for site in ("A", "B"):
        outputs = {addressing[site]["gate"], *addressing[site].get("select", {})}
        if outputs & protected or not outputs <= known_ttl.keys():
            raise ValueError(f"寻址 {site} 的通道必须在 FPGA XDC 中定义且独立于共享时序信号")
    if addressing["A"]["gate"] in addressing["B"].get("select", {}) or (
            addressing["B"]["gate"] in addressing["A"].get("select", {})):
        raise ValueError("寻址激光门控通道不能同时用作另一站点的选择信号")

    def hold(title, ns, outputs=None):
        states = {**baseline, **(outputs or {})}
        return Stage.hold_stage(title, ns, [PulseGroupMember(key, high) for key, high in states.items()])

    gap = addressing.get("gap_ns", 2000)
    for number, operation in enumerate(operations, 1):
        gate = operation["gate"]
        if gate == "X":
            width_key = {45: "x_pi4_ns", 90: "x_pi2_ns"}.get(operation["angle_deg"])
            if width_key is None:
                raise ValueError("当前全局微波只使用已验证的 X(π/4) 和 X(π/2)")
            stage = hold(f"LOCAL_{number:02}_GLOBAL_X", addressing[width_key], {"microwave": True})
        elif gate == "Z":
            site = operation["site"]
            phase = operation["angle_deg"] % 360
            if not phase:
                continue
            setting = addressing[site]
            width = max(5, 5 * round(setting["pi_ns"] * phase / 900))
            selectors = setting.get("select", {})
            if setting.get("setup_ns"):
                timing.append(hold(f"LOCAL_{number:02}_SELECT_{site}", setting["setup_ns"], selectors))
            stage = hold(f"LOCAL_{number:02}_Z_{site}", width, {**selectors, setting["gate"]: True})
        elif gate in ("CZ", "CZ_IDLE"):
            if gate == "CZ":
                timing.extend([deepcopy(cz), hold(f"LOCAL_{number:02}_CZ_WAIT", gap), deepcopy(correction)])
            else:
                timing.append(hold(f"LOCAL_{number:02}_CZ_IDLE", cz_duration + gap + correction.duration_ns))
            timing.append(hold(f"LOCAL_{number:02}_WAIT", gap))
            continue
        else:
            raise ValueError(f"未知局部门操作 {gate}")
        timing.extend([stage, hold(f"LOCAL_{number:02}_WAIT", gap)])

    delta = len(timing) - (readout-pump-1)
    project.stages[pump+1:readout] = timing
    for block in project.repeat_blocks:
        if block.start_stage >= readout:
            block.start_stage += delta
        if block.end_stage >= readout:
            block.end_stage += delta

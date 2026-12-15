
"""Isolated child entry point for the three portable experimental SDKs."""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import subprocess
import sys
import time


SCAN_TRIGGER_OUTPUT = "frequency_scan"
MODE190_READOUT_TASKS = {"check", "readout", "z", "bell_population", "bell_parity", "local", "cz_echo", "rb"}
ECHO_MICROWAVE_TIMES = ("t_microwave_3_2pi", "t_microwave_half", "t_microwave_quarter")


def _plain_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _verified_setting(reply, expected=None, bounds=(10700, 11300)):
    try:
        frequency = Decimal(str(reply["frequency_mhz"])) * 100
        phase = Decimal(str(reply["phase_deg"]))
        if not frequency.is_finite() or not phase.is_finite():
            raise ValueError
        if frequency != int(frequency) or phase != int(phase):
            raise ValueError
        if not bounds[0] <= frequency <= bounds[1] or not 0 <= phase <= 180:
            raise ValueError
    except (KeyError, TypeError, ValueError, InvalidOperation):
        raise ValueError(f"仪器读回需要 {bounds[0]/100:g}–{bounds[1]/100:g} MHz 的 0.01 MHz 刻度和 0–180° 的整数角度") from None
    if reply.get("settled") is not True:
        raise ValueError("仪器未确认频率和相位已经生效")
    actual = (int(frequency), int(phase))
    if expected is not None and actual != expected:
        raise ValueError("仪器读回与候选点不一致")
    return actual


def _instrument(config, point=None):
    bounds = config.get("frequency_bounds", (10700, 11300))
    payload = {"operation": "readback"} if point is None else {
        "operation": "set_and_readback",
        "frequency_mhz": point["frequency_step"] / 100,
        "phase_deg": point["phase_deg"],
    }
    expected = None if point is None else (point["frequency_step"], point["phase_deg"])
    phase = None
    if config.get("phase_setup"):
        if __package__:
            from .phase_control import set_or_read_frequency, set_or_read_phase
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from phase_control import set_or_read_frequency, set_or_read_phase
        angle = payload.pop("phase_deg", None)
        if config.get("frequency_setup"):
            setup = config["frequency_setup"]
            if "frequency_bounds" in config:
                setup = {**setup, "bounds": bounds}
            step = set_or_read_frequency(setup, None if expected is None else expected[0])
            phase = set_or_read_phase(config["phase_setup"], angle)
            reply = {"frequency_mhz": step / 100, "phase_deg": phase, "settled": True}
            _verified_setting(reply, expected, bounds)
            return reply
        phase = set_or_read_phase(config["phase_setup"], angle)
    proc = subprocess.run(
        config["argv"], input=json.dumps(payload), capture_output=True, encoding="utf-8",
        timeout=15, creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
    )
    if proc.returncode:
        raise RuntimeError(f"仪器控制接口返回错误 {proc.returncode}：{proc.stderr.strip()[-600:]}")
    try:
        reply = json.loads(proc.stdout)
    except ValueError:
        raise ValueError("仪器控制接口没有返回约定的 JSON") from None
    if not isinstance(reply, dict):
        raise ValueError("仪器控制接口必须返回一个 JSON 对象")
    if phase is not None:
        reply["phase_deg"] = phase
    _verified_setting(reply, expected, bounds)
    return {key: reply[key] for key in ("frequency_mhz", "phase_deg", "settled")}


def _prepare_control(config, pulse=None, shots=1):
    from dataclasses import replace

    from fpga_python_control import ControlService, ScanSettings

    control = ControlService()
    control.load_project(config["project"], validate=False)
    control.import_sequence(config["sequence"])
    calibration = config.get("calibration")
    arm_mode = config.get("arm_mode", 999)
    task = calibration.get("task") if calibration and arm_mode == 190 else None
    if task in ("cz_echo", "rb"):
        from fpga_python_control.shared_variable_io import load_shared_variable_table

        table = load_shared_variable_table(config["variables"])
        for name in ECHO_MICROWAVE_TIMES:
            _mode190_pulse_time(table.variables, name)
    control.import_shared_variables(config["variables"])
    project = control.snapshot()
    excitation = calibration and _is_excitation(calibration["kind"])
    gate_variables = ("t_420",) if excitation else ("t_PSK", "t_420")
    if task in ("readout", "local"):
        gate_variables = ()
    for var in gate_variables:
        current = project.shared_variables.get(var)
        if current is None or current.value_type != "time":
            raise ValueError(f"共享变量表必须提供时间变量 {var}")
    both_bound = any(
        stage.enabled and stage.kind == "logic" and
        stage.shared_bindings.get("template_params.inputs.t_PSK") == "t_PSK" and
        stage.shared_bindings.get("template_params.inputs.t_420") == "t_420"
        for stage in project.stages
    )
    if excitation and gate_variables and not any(
        stage.enabled and "t_420" in stage.shared_bindings.values() for stage in project.stages
    ):
        raise ValueError("共振与 Rabi 时序需要已启用的阶段绑定共享变量 t_420")
    if gate_variables and not excitation and not both_bound:
        raise ValueError("门时序至少应有一个同时绑定 t_PSK 和 t_420 的已启用逻辑段")
    project.scan = ScanSettings()
    project.master_loop = shots
    if calibration is not None:
        _prepare_calibration_project(project, calibration, pulse, shots, arm_mode=arm_mode)
    elif pulse is not None:
        for name, value in (("t_PSK", pulse), ("t_420", pulse * 2)):
            project.shared_variables[name] = replace(project.shared_variables[name], value=value)
    control.replace_project(project)
    # Preview one cycle, separately from the finite block's program/loop size.
    _, cycle = control.preview_cycle()
    if calibration is not None and arm_mode == 190:
        _verify_mode190_windows(cycle, real_short_count=task in MODE190_READOUT_TASKS - {"check"})
    artifact = control.compile()
    archive_names = {"local": "local-characterization.fseq", "phase_repeat": "phase-repeat.fseq",
                     "cz_echo": "cz-echo.fseq", "rb": "global-rb.fseq"}
    if task in archive_names and config.get("block"):
        from fpga_python_control.sequence_io import export_sequence_bundle

        export_sequence_bundle(control.snapshot(), Path(config["block"]) / archive_names[task])
    if artifact.scan is not None and calibration is None:
        raise ValueError("单点采集要求关闭 FPGA 自身扫描")
    if calibration and calibration["axis"] == "cz_psk_deg":
        calibration["phase_lead_seconds"] = _phase_lead_seconds(cycle)
    return control, cycle.duration_ns / 1_000_000_000


def _phase_lead_seconds(cycle):
    from fpga_python_control.constants import TICK_NS
    from fpga_python_control.waveform_timeline import InstructionTimeline

    bits = cycle.ttl_bit_assignments
    trigger, psk = (1 << bits[name] for name in (SCAN_TRIGGER_OUTPUT, "Rydberg_420_PSK"))
    timeline = InstructionTimeline(cycle)
    rising, gates = [], []
    prior = 0
    for start, _, mask, _ in timeline.spans(0, timeline.root.ticks):
        if mask & trigger and not prior & trigger:
            rising.append(start)
        if mask & psk and not prior & psk:
            gates.append(start)
        prior = mask
    if len(rising) != 1 or prior & trigger or not gates or gates[0] <= rising[0]:
        raise ValueError("NI 相位步进要求每轮只有一个触发上升沿，并且在 420 PSK 门控前触发")
    lead = (gates[0] - rising[0]) * TICK_NS / 1e9
    # Leave the last 5 ms of the lead time for instrument settling.
    if lead <= .010:
        raise ValueError("NI 触发与首段 420 PSK 门控间隔不足 10 ms")
    return lead - .005


def _is_excitation(kind):
    return kind.startswith("共振") or kind == "Rabi 扫宽"


def _verify_mode190_windows(cycle, *, real_short_count):
    from fpga_python_control.constants import TICK_NS
    from fpga_python_control.waveform_timeline import InstructionTimeline

    timeline = InstructionTimeline(cycle)
    spans = timeline.spans(0, timeline.root.ticks)
    channels = cycle.ttl_bit_assignments
    count_mask = 1 << channels["BZ_trigger"]
    probe = channels["probe_fast"]
    windows = []
    for start, end, mask, _ in spans:
        if mask & count_mask:
            if windows and windows[-1][1] == start:
                windows[-1] = (windows[-1][0], end)
            else:
                windows.append((start, end))
    expected = [5_000_000, 5_000_000, *([1_000_000] * 5), 5_000_000]
    if [(end - start) * TICK_NS for start, end in windows] != expected:
        raise ValueError("MODE 190 主时序每次须输出 8 个计数窗，时长为 5、5、1×5、5 ms")
    dipole = 1 << channels["dipole"]
    dark_bits = {channels[name] for name in (
        "probe_fast", "blow_away", "cooling", "repump", "pgc", "pump", "Rydberg_420", "Rydberg_1013",
    ) if name in channels}
    dark_mask = sum(1 << bit for bit in dark_bits)
    for (start, end), (next_start, _) in zip(windows[2:7], windows[3:8], strict=True):
        if (next_start - end) * TICK_NS <= 10_000:
            raise ValueError("MODE 190 短窗后须留出 ARM 切换计数的间隔")
        if real_short_count:
            inside = timeline.spans(start, end)
            probe_active = any(mask & (1 << probe) for _, _, mask, _ in inside) or any(
                interval[0] == probe for interval in timeline.periodic_intervals(start, end, inside)
            )
            if not probe_active:
                raise ValueError("MODE 190 此步骤需要启用 1 ms 内态探测光")
            continue
        inside = timeline.spans(start, next_start)
        trap_only = all(mask & dipole and not mask & dark_mask for _, _, mask, _ in inside)
        unexpected = any(
            interval[0] in dark_bits or interval[0] == channels["dipole"]
            for interval in timeline.periodic_intervals(start, next_start, inside)
        )
        if not trap_only or unexpected:
            raise ValueError("MODE 190 空窗期间须保持 dipole 并关闭内态探测、吹飞和激发光")


def _replace_mode190_cz_with_idle(project):
    from fpga_python_control.logic_engine import expand_logic_stage
    from fpga_python_control.models import PulseGroupMember, Stage
    from fpga_python_control.shared_variables import apply_shared_values

    apply_shared_values(project)
    gate = [(i, stage) for i, stage in enumerate(project.stages)
            if stage.enabled and stage.kind == "logic" and stage.name.strip() == "PSK"]
    if len(gate) != 1:
        raise ValueError("无 CZ 对照需要唯一的全局 PSK 阶段")
    index, stage = gate[0]
    expanded = expand_logic_stage(project, stage).stage
    project.stages[index] = Stage.hold_stage(
        "PSK 等时空闲", expanded.duration_ns,
        [PulseGroupMember("dipole"), PulseGroupMember("shutter_pgc_3D")],
    )


def _mode190_pulse_time(variables, name):
    variable = variables.get(name)
    if (variable is None or variable.value_type != "time" or type(variable.value) is not int
            or variable.value <= 0 or variable.value % 5):
        raise ValueError(f"当天共享变量表须提供正的 5 ns 倍数 {name}")
    return variable.value


def _mode190_stage(project, name):
    matches = [index for index, stage in enumerate(project.stages)
               if stage.enabled and stage.name.strip() == name]
    if len(matches) != 1:
        raise ValueError(f"MODE 190 时序需要唯一启用的 {name} 阶段")
    return matches[0]


def _mode190_psk_copy(project, index, no_cz):
    from copy import deepcopy
    from fpga_python_control.logic_engine import expand_logic_stage
    from fpga_python_control.shared_variables import apply_shared_values

    stage = project.stages[index]
    if stage.kind != "logic" or stage.repeat_count != 1:
        raise ValueError("MODE 190 重复激发需要单次完整的 PSK 逻辑段")
    if not no_cz:
        return deepcopy(stage)
    apply_shared_values(project)
    dark = expand_logic_stage(project, stage).stage
    if dark.dac_events:
        raise ValueError("等时无激发时序不支持 PSK 逻辑段内的 DAC 事件")
    dark.name = "PSK 等时无激发"
    excitation = {"Rydberg_420", "Rydberg_1013"}
    # Keep the PSK phase-control edge for NI lead validation even with no excitation light.
    dark.pulses = [pulse for pulse in dark.pulses if pulse.channel not in excitation]
    dark.periodic_pulses = [pulse for pulse in dark.periodic_pulses if pulse.channel not in excitation]
    return dark


def _mode190_trap_hold(name, duration, *, microwave=False, global_z=False):
    from fpga_python_control.models import PulseGroupMember, Stage

    channels = [PulseGroupMember("dipole"), PulseGroupMember("shutter_pgc_3D")]
    if microwave:
        channels.append(PulseGroupMember("microwave"))
    if global_z:
        channels.append(PulseGroupMember("Rydberg_420"))
    return Stage.hold_stage(name, duration, channels)


def _replace_mode190_stages(project, start, stop, stages):
    if start >= stop:
        raise ValueError("MODE 190 门序位置不正确")
    delta = len(stages) - (stop - start)
    for block in project.repeat_blocks:
        if (start < block.start_stage < stop or start <= block.end_stage < stop - 1):
            raise ValueError("MODE 190 门序不能跨越重复读出块边界")
        if block.start_stage >= stop:
            block.start_stage += delta
        if block.end_stage >= stop - 1:
            block.end_stage += delta
    project.stages[start:stop] = stages


def _prepare_mode190_repeated_gates(project, task, parameters):
    from copy import deepcopy

    no_cz = parameters.get("no_cz", False)
    if type(no_cz) is not bool:
        raise ValueError("无激发设置须为布尔值")
    psk_index = _mode190_stage(project, "PSK")
    gate = _mode190_psk_copy(project, psk_index, no_cz)
    gap = _mode190_pulse_time(project.shared_variables, "t_circuit_idle")
    wait = _mode190_trap_hold("恢复阱等待", gap)
    if task == "phase_repeat":
        repeats = parameters.get("psk_repeats", 1)
        if type(repeats) is not int or not 1 <= repeats <= 9:
            raise ValueError("PSK 连续次数须为 1–9")
        gates = [gate]
        for _ in range(repeats - 1):
            gates.extend((deepcopy(wait), deepcopy(gate)))
        _replace_mode190_stages(project, psk_index, psk_index + 1, gates)
        return

    if task == "rb":
        pump = _mode190_stage(project, "PUMP")
        readout = _mode190_stage(project, "RAMP_TRAP_1")
        if no_cz or not pump < psk_index < readout or not any(
                b.enabled and b.repeat_count == 5 and b.start_stage <= pump < readout <= b.end_stage
                for b in project.repeat_blocks):
            raise ValueError("RB 须放在五次制备与读出之间")
        z = parameters["t_ramsey"]
        layers = parameters["layers"]
        rotations = parameters["gates"]
        if (type(z) is not int or z <= 0 or z % 5 or type(layers) is not int or layers not in range(6)
                or len(rotations) != 11):
            raise ValueError("RB 需要有效的 Z 补偿与 11 个全局转动")
        pi2 = _mode190_pulse_time(project.shared_variables, "t_microwave_quarter")
        body = [deepcopy(wait)]
        for idx, rotation in enumerate(rotations):
            angles = rotation["z_ns"]
            if (len(angles) != 3 or any(type(t) is not int or t < 0 or t % 5 for t in angles)
                    or rotation["cz_after"] is not (idx < (layers + 3 if layers else 0))):
                raise ValueError("RB 门表不符合层数或 5 ns 刻度")
            for j, ns in enumerate(angles):
                if ns:
                    body.extend((_mode190_trap_hold("RB Z", ns, global_z=True), deepcopy(wait)))
                if j < 2:
                    body.extend((_mode190_trap_hold("RB X(π/2)", pi2, microwave=True), deepcopy(wait)))
            if rotation["cz_after"]:
                body.extend((deepcopy(gate), deepcopy(wait),
                             _mode190_trap_hold("RB Z 补偿", z, global_z=True), deepcopy(wait)))
        _replace_mode190_stages(project, pump+1, readout, body)
        return

    depth = parameters.get("echo_blocks")
    if type(depth) is not int or not 0 <= depth <= 10:
        raise ValueError("双 CZ 回波的 m 须为 0–10")
    pump = _mode190_stage(project, "PUMP")
    readout = _mode190_stage(project, "RAMP_TRAP_1")
    if not pump < psk_index < readout or not any(
        block.enabled and block.repeat_count == 5 and block.start_stage <= pump < readout <= block.end_stage
        for block in project.repeat_blocks
    ):
        raise ValueError("双 CZ 回波须在五次制备和读出的重复块内")
    widths = [_mode190_pulse_time(project.shared_variables, name) for name in ECHO_MICROWAVE_TIMES]
    prep, flip, analyze = [_mode190_trap_hold(f"双 CZ 回波 {label}", width, microwave=True)
                           for label, width in zip(("X(3π/2)", "X(π)", "X(π/2)"), widths, strict=True)]
    body = [deepcopy(wait), prep, deepcopy(wait)]
    for _ in range(depth):
        body.extend(deepcopy(stage) for stage in (gate, wait, flip, wait, gate, wait))
    axis = parameters.get("analysis_axis")
    if axis is None:
        body.extend((analyze, deepcopy(wait)))
    else:
        if axis not in ("plus", "minus"):
            raise ValueError("回波相位分析轴须为 plus 或 minus")
        z_ns = parameters.get("analysis_z_ns")
        if type(z_ns) is not int or z_ns <= 0 or z_ns % 5:
            raise ValueError("回波分析 Z(π/2) 须为正的 5 ns 倍数")
        pi4 = _mode190_pulse_time(project.shared_variables, "t_microwave_1_4pi")
        pi2 = widths[2]
        body.extend((_mode190_trap_hold("回波相位 · 全局 Z(π/2)", z_ns, global_z=True), deepcopy(wait)))
        mw_ns = pi4 if axis == "plus" else pi4 + pi2
        mw_name = "X(π/4)" if axis == "plus" else "X(3π/4)"
        body.append(_mode190_trap_hold(f"回波相位 · {mw_name}", mw_ns, microwave=True))
        body.append(_mode190_trap_hold("相位分析等时等待", gap + (pi2 if axis == "plus" else 0)))
    _replace_mode190_stages(project, pump + 1, readout, body)


def _prepare_calibration_project(project, calibration, pulse, shots, *, arm_mode=999):
    from dataclasses import replace
    from fpga_python_control.models import ScanAxis, SharedVariable

    axis = calibration["axis"]
    values = calibration["values"]
    kind = calibration["kind"]
    excitation = _is_excitation(kind)
    task = calibration.get("task") if arm_mode == 190 else None
    parameters = calibration.get("parameters") or {}
    if task in ("bell_population", "bell_parity", "rb") and not parameters.get("t_ramsey"):
        raise ValueError("Bell 和 RB 必须提供工作点对应的 Z 补偿 t_ramsey")
    if task == "readout" or (task == "local" and not parameters.get("operations")):
        variables = {}
    elif excitation:
        pulse = project.shared_variables["t_420"].value if pulse is None else pulse
        if type(pulse) is not int or pulse <= 0 or pulse % 5:
            raise ValueError("共振与 Rabi 时序要求 t_420 是正的 5 ns 倍数")
        variables = {"t_420": pulse}
        if any(stage.enabled and stage.shared_bindings.get("template_params.inputs.t_PSK") == "t_PSK"
               for stage in project.stages):
            t_psk = project.shared_variables.get("t_PSK")
            if t_psk is None or t_psk.value_type != "time":
                raise ValueError("激发时序需要共享变量 t_PSK")
            variables["t_PSK"] = max(t_psk.value, *(values if axis == "t_420" else [pulse]))
    else:
        pulse = pulse if pulse is not None else 195
        single = axis == "t_420"
        variables = {"t_PSK": 20000 if single else pulse, "t_420": pulse if single else 2*pulse}
    if arm_mode == 190 and "t_420" in variables and "t_852" in project.shared_variables:
        widths = values if axis == "t_420" and values else [variables["t_420"]]
        delay = project.shared_variables.get("delay_420")
        trap_delay = project.shared_variables.get("delay_852")
        guard = max(350, delay.value - trap_delay.value + 100) if delay and trap_delay else 350
        variables["t_852"] = max(project.shared_variables["t_852"].value, max(widths) + guard)
    native_frequency = axis == "cz_1013_rf_10khz"
    native_phase = axis == "cz_psk_deg"
    if native_frequency or native_phase:
        project.shared_variables[axis] = SharedVariable(value=values[0], value_type="integer")
    elif axis and values:
        variables[axis] = values[0]
    if arm_mode == 190:
        timing_fields = {"t_ramsey", "Z_phi_scan", "cz190_readout_x_ns", "cz190_z_prep_ns",
                         "cz190_z_analysis_ns", "cz190_bell_pi2_ns", "cz190_bell_pi4_ns",
                         "cz190_bell_analysis_ns"}
        for name in timing_fields.intersection(parameters):
            value = parameters[name]
            if type(value) is not int or value <= 0 or value % 5:
                raise ValueError(f"{name} 须为正的 5 ns 倍数")
            if name != axis or not values:
                variables[name] = value
    for name, value in variables.items():
        current = project.shared_variables.get(name)
        if current is None or current.value_type != "time":
            raise ValueError(f"自动校准时序缺少时间变量 {name}")
        project.shared_variables[name] = replace(current, value=value)
    if project.shared_variables["t_probe"].value != 5_000_000:
        raise ValueError(f"ARM {arm_mode} 校准需将三次外态探测设为 5 ms")
    if axis == "t_ramsey" and arm_mode == 999:
        enabled = {stage.name: stage for stage in project.stages if stage.enabled}
        expected = {"MW1": "t_microwave_quarter", "MW2": "t_microwave_1_4pi", "PHASE": "t_ramsey"}
        if not all(name in enabled and enabled[name].shared_bindings.get("duration_ns") == var
                   for name, var in expected.items()):
            raise ValueError("Z 补偿时序的微波和补偿脉宽绑定不符")
        for name in ("t_microwave_quarter", "t_microwave_1_4pi"):
            variable = project.shared_variables.get(name)
            if variable is None or variable.value_type != "time" or variable.value <= 0 or variable.value % 5:
                raise ValueError(f"当天共享变量表需提供 {name}，并且是正的 5 ns 倍数")
    if task == "readout":
        flip = parameters.get("flip", False)
        if type(flip) is not bool:
            raise ValueError("内态校准的 flip 必须为布尔值")
        marker = {stage.name: stage for stage in project.stages}
        if not {"READOUT_X_PI", "READOUT_X_IDLE"} <= marker.keys():
            raise ValueError("内态校准时序缺少等时的翻转和空闲两段")
        marker["READOUT_X_PI"].enabled = flip
        marker["READOUT_X_IDLE"].enabled = not flip
    if task == "check" or (task in ("z", "bell_population", "bell_parity") and parameters.get("no_cz")):
        _replace_mode190_cz_with_idle(project)
    if task in ("phase_repeat", "cz_echo", "rb"):
        _prepare_mode190_repeated_gates(project, task, parameters)
    if task == "local" and parameters.get("operations") and parameters.get("addressing"):
        if __package__:
            from .local_timing import build_local_timing
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from local_timing import build_local_timing
        build_local_timing(project, parameters["operations"], parameters["addressing"])

    disconnected = {"frequency_scan_rigol"}
    if native_frequency or native_phase:
        triggers = [stage.name for stage in project.stages if stage.enabled
                    for group in stage.pulse_groups for member in group.members
                    if member.channel == SCAN_TRIGGER_OUTPUT and member.active_high]
        if triggers != ["MAG_SWITCH_1"]:
            raise ValueError("触发扫描需在 MAG_SWITCH_1 有且仅有一路 frequency_scan 正脉冲")
    else:
        disconnected.add(SCAN_TRIGGER_OUTPUT)
    if arm_mode == 190 or not calibration["blow"]:
        disconnected.add("blow_away")
    for stage in project.stages:
        stage.pulses = [p for p in stage.pulses if p.channel not in disconnected]
        for group in stage.pulse_groups:
            group.members = [member for member in group.members if member.channel not in disconnected]
        stage.pulse_groups = [group for group in stage.pulse_groups if group.members]
    if len(values) > 1:
        project.master_loop = 1
        project.scan.set_axes([ScanAxis.discrete(f"shared_variables.{axis}.value", values)])
        project.scan.repeat_count = shots


def _capture_summary(root):
    from fpga_python_control.acquisition_wire import Remote

    try:
        remote = Remote(root)
        hello = remote.call("hello", timeout=1)
    except (FileNotFoundError, ConnectionError, TimeoutError):
        return None
    if hello.get("product_id") != "serial-data-acquisition" or Path(hello["root"]).resolve() != Path(root).resolve():
        raise RuntimeError("串口采集服务身份与选择的目录不一致")
    return remote.call("describe", timeout=2)


def _check_capture(config, summary):
    port = summary.get("config", {}).get("port", "")
    source = summary.get("config", {}).get("source")
    if source != "serial" or port.upper() != config["counter_port"].upper():
        raise ValueError(f"现有采集服务使用 {source or '未知'} / {port or '未设置串口'}，"
                         f"请设置为串口 {config['counter_port']} 或关闭现有服务后再试")
    if summary.get("owner") or summary.get("phase") not in {"idle", "finished", "fault"}:
        raise RuntimeError("采集服务正在使用，请等待现有采集完成")


@contextmanager
def _capture_service(config, block):
    root = config["capture_root"]
    summary = _capture_summary(root)
    if summary is not None:
        _check_capture(config, summary)
        yield
        return

    python = Path(root) / "runtime" / "python" / "python.exe"
    args = [str(python), "-I", "-B", str(Path(__file__).resolve()), "capture", root, str(block / "request.json")]
    with (block / "capture-service.log").open("wb") as log:
        child = subprocess.Popen(
            args, cwd=root, stdin=subprocess.PIPE, stdout=log, stderr=log,
            creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
        )
        try:
            deadline = time.monotonic() + 15
            while (summary := _capture_summary(root)) is None:
                if child.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("串口采集服务未就绪，请查看 capture-service.log")
                time.sleep(.1)
            _check_capture(config, summary)
            yield
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=27)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("自启的采集服务仍在收尾，请查看 capture-service.log") from exc


def _capture_host(config):
    from serial_data_acquisition.linkage import LinkHost
    from serial_data_acquisition.sdk import AcquisitionClient, CaptureConfig

    # Pass the configured counter COM port to the published passive capture SDK.
    settings = CaptureConfig(source="serial", port=config["counter_port"], filename_time_basis="capture_start")
    with AcquisitionClient() as client:
        host = LinkHost(client, config["capture_root"], lambda: (settings, config["block"])).start()
        try:
            sys.stdin.buffer.read()
        finally:
            if host.active:
                host.request_stop()
                deadline = time.monotonic() + 20
                while host.active and time.monotonic() < deadline:
                    time.sleep(.1)
            host.close()


def _capture_path(directory, block, run_id):
    if not directory or not run_id:
        raise ValueError("采集服务没有提供本次运行的目录和编号")
    directory = Path(directory).resolve()
    if not directory.is_relative_to(block) or directory == block:
        raise ValueError("采集返回的目录与本次参数测量块不符")
    manifest = _plain_json(directory / "experiment.json")
    if any(manifest.get(k) != v for k, v in (
        ("state", "finished"), ("fpga_stop_confirmed", True),
        ("metadata_complete", True), ("run_id", run_id),
    )):
        raise ValueError("采集封存或 FPGA 停止状态未获确认")
    return directory, manifest


def _wait_for_link(control, block, cycle, shots, transaction_id, phase_stepper=None):
    link = control.acquisition_link
    stop_path = block / "stop.request"
    stop_requested = False
    deadline = time.monotonic() + cycle * shots + 75
    while link.active:
        if phase_stepper is not None:
            phase_stepper.check()
        if link.phase == "recording" and stop_path.exists() and not stop_requested:
            report = control.query_status()
            if report.execution_transaction_id == transaction_id and report.state:
                control.stop_after_sequence()
                stop_requested = True
        if time.monotonic() >= deadline:
            control.safe_stop()
            raise RuntimeError("等待 FPGA 或采集封存超时，已请求安全停止")
        time.sleep(.1)
    if link.error or link.phase != "finished":
        raise RuntimeError(link.error or f"采集联动未正常封存：{link.phase}")
    directory = link.remote_status.get("capture", {}).get("directory")
    return _capture_path(directory, block, link.run_id)


def _arm_instruments(config, point, shots, block, instrument_cleanup):
    calibration = config.get("calibration")
    phase_stepper = None
    if calibration and calibration["axis"] == "cz_1013_rf_10khz":
        if not config.get("frequency_setup") or not config.get("phase_setup"):
            raise ValueError("1013 外触发扫频需要 Lab Control Center 的 1013 和 420 设备配置")
        if __package__:
            from .phase_control import VisaSession, armed_frequency_sweep, set_or_read_phase
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from phase_control import VisaSession, armed_frequency_sweep, set_or_read_phase
        phase = set_or_read_phase(config["phase_setup"], point["phase_deg"])
        visa = instrument_cleanup.enter_context(VisaSession(config["frequency_setup"]["resource"]))
        sweep = instrument_cleanup.enter_context(armed_frequency_sweep(
            visa, calibration["values"], config["frequency_bounds"]))
        instrument = {"phase_deg": phase, "ssg_sweep_config_readback": sweep,
                      "frequency_steps_10khz": calibration["values"]}
    else:
        counter_only = (config.get("arm_mode") == 190 and calibration
                        and calibration.get("task") in ("check", "readout"))
        instrument = {"operation": "counter_only"} if counter_only else _instrument(config, point)
        if calibration and calibration["axis"] == "cz_psk_deg":
            setup = config.get("phase_setup")
            if not setup:
                raise ValueError("420 NI 步进需要 Lab Control Center 的 420 设备配置")
            if __package__:
                from .ni_phase_step import CountEdges, PhaseStepper
                from .phase_control import VisaSession
            else:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from ni_phase_step import CountEdges, PhaseStepper
                from phase_control import VisaSession
            angles = calibration["values"]
            visa = instrument_cleanup.enter_context(VisaSession(setup["resource"]))
            counter = instrument_cleanup.enter_context(CountEdges(config.get("ni_device", "")))
            phase_stepper = instrument_cleanup.enter_context(PhaseStepper(
                counter, visa, setup["channel"], angles, shots, calibration["phase_lead_seconds"]))
    point_record = {"candidate": point, "instrument_readback": instrument, "requested_shots": shots}
    _save(block / "point.json", point_record)
    return point_record, phase_stepper


def _acquire(config):
    from contextlib import ExitStack
    from fpga_python_control.acquisition_link import AcquisitionSettings

    block = Path(config["block"]).resolve()
    stop_path = block / "stop.request"
    point, shots = config["point"], config["shots"]
    control, cycle = _prepare_control(config, point["pulse_ns"], shots)
    if stop_path.exists():
        return {"cancelled": True}
    if config.get("labsuite"):
        if __package__:
            from .labsuite import prepared
        else:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from labsuite import prepared
        with prepared(config, control, block, cycle) as run, ExitStack() as cleanup:
            if stop_path.exists():
                return {"cancelled": True}
            record, stepper = _arm_instruments(config, point, shots, block, cleanup)
            trials = shots * max(1, len(config.get("calibration", {}).get("values", [])))
            started = time.monotonic()
            try:
                result = run(trials, stepper)
                if result is None:
                    return {"cancelled": True}
                if stepper is not None:
                    stepper.verify()
                directory, manifest = _capture_path(result[0], block, result[1])
                if manifest.get("synthetic_data") or manifest.get("end_reason") != "completed":
                    raise ValueError("拒绝模拟或未完成的现场数据")
                return {"directory": str(directory), "run_id": result[1], "cycle_seconds": cycle,
                        "acquisition_seconds": time.monotonic() - started}
            finally:
                if stepper is not None:
                    record["ni_phase_sweep"] = {**stepper.summary(), "trigger_output": SCAN_TRIGGER_OUTPUT}
                    _save(block / "point.json", record)
    with _capture_service(config, block), ExitStack() as instrument_cleanup:
        owns_sequence = False
        try:
            for attempt in range(4):
                try:
                    control.connect_serial(config["fpga_port"])
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(.35)
            if control.operation_mode != "idle" or control.query_status().state != 0:
                raise RuntimeError("FPGA 正在运行其他时序，先结束该运行")
            control.configure_acquisition(AcquisitionSettings(
                enabled=True, project_dir=config["capture_root"], output_dir=str(block),
                filename_suffix="CZ", tail_seconds=3.0,
            ))
            if stop_path.exists():
                return {"cancelled": True}
            calibration = config.get("calibration")
            point_record, phase_stepper = _arm_instruments(config, point, shots, block, instrument_cleanup)
            if stop_path.exists():
                return {"cancelled": True}
            hardware_started = time.monotonic()
            owns_sequence = True
            artifact, execution = control.start_sequence()
            if artifact.scan is not None and not calibration:
                raise RuntimeError("FPGA 执行计划包含扫描，无法对应固定参数点")
            trials = shots*max(1, len(calibration["values"])) if calibration else shots
            try:
                directory, manifest = _wait_for_link(control, block, cycle, trials, execution.transaction_id,
                                                     phase_stepper)
                if phase_stepper is not None and not stop_path.exists():
                    phase_stepper.verify()
            finally:
                if phase_stepper is not None:
                    point_record["ni_phase_sweep"] = {
                        **phase_stepper.summary(), "trigger_output": SCAN_TRIGGER_OUTPUT,
                    }
                    _save(block / "point.json", point_record)
            return {"directory": str(directory), "run_id": manifest["run_id"], "cycle_seconds": cycle,
                    "acquisition_seconds": time.monotonic() - hardware_started}
        finally:
            try:
                if owns_sequence and control.connected and control.operation_mode != "idle":
                    control.safe_stop()
            finally:
                try:
                    link = control.acquisition_link
                    if link is not None:
                        deadline = time.monotonic() + 35
                        while link.active and time.monotonic() < deadline:
                            time.sleep(.1)
                        link.close()
                finally:
                    control.disconnect(safe=False)


def _verified_archive(report, run_id, pulse, shots, rows_per_cycle):
    evidence = report["evidence"]
    experiment = evidence["experiment"]
    if experiment.get("run_id") != run_id or evidence["session"].get("host_capture_complete") is not True:
        raise ValueError("采集记录身份不符或主机计数未完整封存")
    if not report.get("automatic_mapping") or len(report["segments"]) != 1:
        raise ValueError("采集记录不能唯一关联本次固定参数时序")
    segment = report["segments"][0]
    if segment.get("scan_enabled") or len(segment["points"]) != 1 or segment.get("per_point") != shots:
        raise ValueError("封存的 FPGA 扫描或计划次数与本次参数块不一致")
    snapshot = evidence["snapshots"][segment["snapshot_id"]]["project"]
    variables = snapshot["shared_variables"]
    if variables["t_PSK"]["value"] != pulse or variables["t_420"]["value"] != pulse * 2:
        raise ValueError("封存的 FPGA 脉宽与本次候选点不一致")
    reason, extent = experiment.get("end_reason"), segment.get("extent_basis")
    if reason == "completed" and extent == "completed_plan":
        completed = shots
    elif reason == "cancelled" and extent == "hardware_boundary":
        completed = segment["completed_trials"]
    else:
        raise ValueError("时序完成次数不能核对，原始数据已保留供排查")
    if not 0 <= completed <= shots or report["raw_rows"] != completed * rows_per_cycle:
        raise ValueError(f"实收 {report['raw_rows']} 行，与硬件完成 {completed} 次、"
                         f"每次 {rows_per_cycle} 行不符")
    return completed


def _pool_counts(curves):
    successes = eligible = 0
    for curve in curves:
        if len(curve.numerator) != 1 or len(curve.denominator) != 1:
            raise ValueError("数据分析返回了多个参数点")
        k, n = int(curve.numerator[0]), int(curve.denominator[0])
        if not 0 <= k <= n:
            raise ValueError("数据分析返回的回捕计数无效")
        successes += k
        eligible += n
    return [successes, eligible]


def _calibration_extent(report, config, raw_rows):
    evidence = report["evidence"]
    experiment = evidence["experiment"]
    if (experiment.get("run_id") != config["run_id"] or evidence["session"].get("host_capture_complete") is not True
            or not report.get("automatic_mapping") or len(report["segments"]) != 1):
        raise ValueError("校准计数与封存的 FPGA 事务不一致")
    segment = report["segments"][0]
    if experiment.get("end_reason") == "cancelled":
        return 0
    if experiment.get("end_reason") != "completed" or segment.get("extent_basis") != "completed_plan":
        raise ValueError("校准采集未完整结束，原始数据已保留")
    recipe = config["calibration"]
    values, axis = recipe["values"], recipe["axis"]
    shots = config["shots"]
    if len(values) > 1:
        expected = [{f"shared_variables.{axis}.value": v} for v in values]
        actual = [p["values"] for p in segment["points"]]
        if (not segment["scan_enabled"] or segment["per_point"] != 1
                or segment["table_repeats"] != shots or expected != actual):
            raise ValueError("校准扫描点的顺序、参数或重复次数与封存快照不一致")
    elif segment["scan_enabled"] or segment["per_point"] != shots:
        raise ValueError("校准固定点的计划与封存快照不一致")
    trials = shots * max(1,len(values))
    mode = config.get("arm_mode", 999)
    per_trial = 8 if mode == 190 else 3
    if raw_rows is not None and raw_rows != trials * per_trial:
        raise ValueError(f"ARM {mode} 应收到 {trials*per_trial} 行，实收 {raw_rows} 行。请核对 ARM 模式和探测时序")
    return trials


def _decode_counts(lines, width, max_channel):
    rows = []
    for line in lines:
        row = [int(value) for value in line.split(",")]
        if width is None:
            width = len(row)
        if len(row) != width or max_channel >= width or min(row) < 0:
            raise ValueError("计数行与声明列数或计数通道不符")
        rows.append(row)
    return rows


def _calibration_counts(lines, width, report, config):
    mode = config.get("arm_mode", 999)
    per_trial = 8 if mode == 190 else 3
    task = config["calibration"].get("task")
    check_only = mode == 190 and task == "check"
    trials = _calibration_extent(report, config, None if check_only else len(lines))
    if not trials:
        return {"cancelled": True}
    thresholds = config["manual_thresholds"]
    result = {"counts": [], "pair_channels": config["pair_channels"],
              "single_channels": config["single_channels"]}
    if check_only:
        result.update(observed_rows=len(lines), expected_rows=trials * per_trial,
                      external_thresholds=thresholds, diagnostics=[])
        if len(lines) != trials * per_trial:
            result["diagnostics"].append("计数行数与 MODE 190 的八行格式不一致，原始数据已保存")
            return result
    try:
        rows = _decode_counts(lines, width, 23)
        if len(rows[0]) != 24:
            raise ValueError(f"ARM {mode} 校准需要每行 24 个通道")
    except ValueError as error:
        if not check_only:
            raise
        result["diagnostics"].append(str(error))
        return result
    if mode == 190 and task in MODE190_READOUT_TASKS:
        result["raw_counts"] = [rows[index:index + per_trial] for index in range(0, len(rows), per_trial)]
        result["external_thresholds"] = thresholds
    if check_only and not thresholds:
        return result
    final_row = per_trial - 1
    per_point = max(1,len(config["calibration"]["values"]))
    single_channels = config["single_channels"]
    configured_pairs = config["pair_channels"]
    buckets = [{"sites": [[0,0] for _ in single_channels],
                "pairs": [{"pair": [0,0], "odd": [0,0]} for _ in configured_pairs]}
               for _ in range(per_point)]
    def bright(row, ch, index):
        return row[ch] > thresholds[f"{ch}:{index}"]
    for index in range(0, len(rows), per_trial):
        bucket = buckets[(index // per_trial) % per_point]
        load, end = rows[index + 1], rows[index + final_row]
        for ch, counts in zip(single_channels, bucket["sites"], strict=True):
            if bright(load, ch, 1):
                counts[1] += 1
                counts[0] += bright(end, ch, final_row)
        for pair, counts in zip(configured_pairs, bucket["pairs"], strict=True):
            if all(bright(load, ch, 1) for ch in pair):
                a,b = (bright(end, ch, final_row) for ch in pair)
                counts["pair"][1] += 1
                counts["pair"][0] += a and b
                counts["odd"][1] += 1
                counts["odd"][0] += a != b
    for bucket in buckets:
        bucket["single"] = list(map(sum,zip(*bucket["sites"])))
        for key in ("pair", "odd"):
            bucket[key] = list(map(sum, zip(*(pair[key] for pair in bucket["pairs"]))))
    result["counts"] = buckets
    return result


def _analyze(config):
    from experiment_data_processing import sdk

    source = Path(config["capture_directory"])
    output = Path(config["block"]) / "analysis"
    report = sdk.inspect_source(source)
    import hashlib
    payload = b"".join((source / part["file"]).read_bytes() for part in report["parts"])
    if hashlib.sha256(payload).hexdigest() != report["raw_sha256"]:
        raise ValueError("封存后原始计数发生变化")
    lines = payload.decode("utf-8-sig").splitlines()
    width = None
    if lines and lines[0].startswith("COUNT_CHANNELS="):
        width = int(lines.pop(0).split("=", 1)[1])
    if "calibration" in config:
        result = _calibration_counts(lines, width, report, config)
        result["raw_sha256"] = report["raw_sha256"]
        output.mkdir(exist_ok=True)
        _save(output / "counts.json", result)
        return result
    completed = _verified_archive(dict(report, raw_rows=len(lines)), config["run_id"],
                                  config["point"]["pulse_ns"], config["shots"], config["rows_per_cycle"])
    if not completed:
        return {"cancelled": True}
    channels = config["channel_ids"]
    counts = _decode_counts(lines, width, max(channels))
    load, end = config["loading_rows"]
    thresholds = config["manual_thresholds"]
    groups = config["pair_channels"] + [[ch] for ch in config["single_channels"]]
    results = []
    for group in groups:
        k = n = 0
        for start in range(0, len(counts), config["rows_per_cycle"]):
            if all(counts[start + load][ch] > thresholds[f"{ch}:{load}"] for ch in group):
                n += 1
                k += all(counts[start + end][ch] > thresholds[f"{ch}:{end}"] for ch in group)
        results.append([k, n])
    split = len(config["pair_channels"])
    result = {"shots": completed, "pair": list(map(sum, zip(*results[:split]))),
              "single": list(map(sum, zip(*results[split:]))), "groups": groups, "counts": results,
              "thresholds": thresholds, "raw_sha256": report["raw_sha256"]}
    output.mkdir(exist_ok=True)
    _save(output / "counts.json", result)
    return result


def main():
    mode, root, request_path = sys.argv[1:]
    sys.path.insert(0, str(Path(root) / "src"))
    config = _plain_json(request_path)
    if mode == "capture":
        _capture_host(config)
        return
    if mode == "preflight":
        control, cycle = _prepare_control(config, config.get("preflight_pulse_ns"))
        result = {"cycle_seconds": cycle}
        if _is_excitation(config.get("calibration", {}).get("kind", "")):
            result["resonance_pulse_ns"] = control.snapshot().shared_variables["t_420"].value
    elif mode == "instrument":
        result = _instrument(config)
    elif mode == "acquire":
        result = _acquire(config)
    elif mode == "analyze":
        result = _analyze(config)
    else:
        raise ValueError(f"未知实验子进程操作：{mode}")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
        main()
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from None


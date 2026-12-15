"""Opt-in LabSuite 1.3.1 adapter. No service imports on the legacy path."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
import uuid


def read(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError(f"需要 JSON 对象 {path}")
    return obj


def profile(path):
    path = Path(path).resolve()
    cfg = read(path)
    fields = ("root", "client", "connection", "capture", "fpga_id", "acquisition_id",
              "fpga_installation", "acquisition_installation")
    if set(cfg) != set(fields) or any(not isinstance(cfg[k], str) or not cfg[k].strip() for k in fields):
        raise ValueError("LabSuite 接入文件需要 " + ", ".join(fields))
    for key in fields[:4]:
        cfg[key] = str((path.parent / cfg[key]).resolve())
        if key != "root" and not Path(cfg[key]).is_file():
            raise ValueError(f"LabSuite 缺少 {key} 文件")
    root = Path(cfg["root"])
    release = read(root / "release.json")
    if (release.get("id") not in ("LabSuite-1.3.1", "LabSuite-1.3.3") or release.get("formal_release") is not True
            or release.get("contract_revision") != "0.1.0-rc.7.dev1"):
        raise ValueError("仅支持 LabSuite 1.3.1 或 1.3.3 正式安装")
    for domain in ("platform", "fpga", "acquisition", "processing"):
        folder = root / ("platform" if domain == "platform" else "apps/" + domain)
        digest = hashlib.sha256((folder / "module.json").read_bytes()).hexdigest()
        if digest != release.get("environments", {}).get(domain, {}).get("manifest_sha256"):
            raise ValueError(f"LabSuite 模块版本不匹配 {domain}")
    for name in ("apps/fpga/python.exe", "apps/processing/runtime/python/python.exe",
                 "apps/fpga/Lib/site-packages/fpga_python_control/__init__.py",
                 "apps/processing/src/experiment_data_processing/sdk/__init__.py"):
        if not (root / name).is_file():
            raise ValueError(f"LabSuite 安装缺少 {name}")
    cfg["release"] = release["id"]
    return cfg


def verify_services(client, cfg):
    for key in ("fpga", "acquisition"):
        desc = client.services.ensure(client.bindings[key])
        if (desc["execution_mode"] != "hardware" or desc["installation_id"] != cfg[key+"_installation"]
                or desc["contract_revision"] != "0.1.0-rc.7.dev1"):
            raise RuntimeError(f"LabSuite {key} 环境、安装标识或协议不符")


def record(block, **fields):
    path = block / "labsuite-run.json"
    obj = read(path) if path.exists() else {}
    obj.update(fields)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


@contextmanager
def prepared(config, control, block, cycle):
    from lab_control import LabClient
    cfg = profile(config["labsuite"])
    if cfg != config["suite_settings"]:
        raise ValueError("运行期间 LabSuite 配置已变化")
    project = block / "temporary-project.json"
    project.write_text(json.dumps(control.snapshot().to_dict(), ensure_ascii=False, allow_nan=False),
                       encoding="utf8")
    client = LabClient.from_config(cfg["client"])
    try:
        verify_services(client, cfg)
        with session(client, cfg, project, block, cycle) as run:
            yield run
    finally:
        client.close()


@contextmanager
def session(client, cfg, project, block, cycle):
    f, a = (client.bindings[k] for k in ("fpga", "acquisition"))
    rid = cfg["fpga_id"]
    api = client.fpga
    if (block / "labsuite-run.json").exists():
        raise RuntimeError("已有 LabSuite 请求，先核对原记录")
    request = uuid.uuid4().hex
    record(block, request_id=request, service_id=f, profile="hardware", stage="preparing",
           installation=cfg["fpga_installation"], project_sha256=hashlib.sha256(project.read_bytes()).hexdigest())

    def register(service, path, kind):
        return client.artifacts.register_input(service, str(path), kind=kind)["artifact_id"]

    def document(name, value):
        path = block / (name + ".json")
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")
        return register(a, path, name)

    snap = api.submit_snapshot(register(f, project, "project"), request_id=request+".snapshot")
    conn = register(f, cfg["connection"], "connection_config")
    raw = block / "raw"
    raw.mkdir()
    cap = document("capture_config", dict(format="lab-capture-config", schema_version=1,
                   resource_id=cfg["acquisition_id"], native_config=read(cfg["capture"])))
    linked = document("linked_capture_config", dict(format="lab-linked-capture-config",
                      schema_version=1, resource_id=cfg["acquisition_id"], capture_config_ref=cap,
                      output_root_ref=register(a, raw, "output_root"), label="CZ", tail_seconds=3.0))
    record(block, snapshot_id=snap["snapshot_id"], revision=snap["revision"], stage="snapshot")
    lease = client.resources.acquire(f, rid, ttl_s=30, auto_renew=True)
    connected = uncertain = False
    try:
        api.connect(rid, snap["snapshot_id"], snap["revision"], conn, lease)
        connected = True
        check = api.preflight(snap["snapshot_id"], rid)
        if check["valid"] is not True:
            raise RuntimeError("LabSuite 在线预检未通过")
        spec = dict(snapshot_id=snap["snapshot_id"], expected_revision=snap["revision"],
                    preflight_id=check["preflight_id"],
                    acquisition=dict(mode="fpga_linked", service_id=a, config_ref=linked))
        record(block, stage="ready", preflight_id=check["preflight_id"])

        def run(trials, stepper):
            nonlocal uncertain
            stop = block / "stop.request"
            if stop.exists():
                return None
            record(block, stage="submitting")
            uncertain = True
            try:
                handle = api.start_run(spec, lease=lease, request_id=request)
                record(block, stage="running", run_id=handle.id, job_id=handle.job_id)
                deadline = time.monotonic() + max(90, trials * cycle * 2 + 60)
                stopping = False
                error = None
                while True:
                    status = api.get_run(handle.id)
                    state = status["state"]
                    if state in ("failed", "cancelled", "succeeded"):
                        uncertain = False
                        record(block, stage=state, session_id=(status.get("acquisition") or {}).get("session_id"))
                        break
                    if state == "indeterminate":
                        raise RuntimeError("平台无法确认实验状态")
                    if not stopping:
                        try:
                            if stepper is not None:
                                stepper.check()
                            if time.monotonic() > deadline:
                                raise TimeoutError("LabSuite 实验超时")
                        except Exception as exc:
                            error = exc
                        if error or stop.exists():
                            api.stop_run(handle.id, mode="boundary", lease=lease, request_id=request+".stop")
                            stopping = True
                            deadline = time.monotonic() + 60
                    elif time.monotonic() > deadline:
                        raise TimeoutError("平台未确认停止")
                    time.sleep(.2)
            except Exception as exc:
                if uncertain:
                    raise RuntimeError(f"运行状态待核实，查看平台历史，勿重复提交。请求 {request}。{exc}") from exc
                raise
            if error:
                raise error
            if state == "failed":
                raise RuntimeError("LabSuite 运行失败，查看平台运行记录")
            if state == "cancelled" or stopping or stop.exists():
                return None
            if not status["data_readiness"]["ready"] or not status["acquisition"].get("session_id"):
                raise RuntimeError("LabSuite 未确认采集封存")
            matches = [p.parent for p in raw.rglob("experiment.json")
                       if p.resolve().is_relative_to(raw.resolve()) and read(p).get("run_id") == handle.id]
            if len(matches) != 1:
                raise RuntimeError("无法唯一匹配本次运行编号与实验目录")
            record(block, directory=str(matches[0]))
            return matches[0], handle.id

        yield run
    finally:
        if not uncertain:
            try:
                if connected:
                    api.disconnect(rid, lease)
            finally:
                client.resources.release(f, lease)


def namespace(values):
    cfg = profile(values["labsuite"])
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for name in ("project","variables","excitation_sequence","lab_devices","pairs","channels","singles",
                 "frequency_device","phase_device","phase_channel","ni_device"):
        item = values.get(name, "")
        digest.update(json.dumps([name,item]).encode())
        if name in ("project","variables","excitation_sequence","lab_devices") and item and Path(item).is_file():
            digest.update(hashlib.sha256(Path(item).read_bytes()).digest())
    for name in ("connection","capture"):
        digest.update(hashlib.sha256(Path(cfg[name]).read_bytes()).digest())
    return digest.hexdigest()[:16]

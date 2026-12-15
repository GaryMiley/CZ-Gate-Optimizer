from types import SimpleNamespace
from unittest.mock import MagicMock
import json
import pytest

from cz_optimizer import labsuite
from cz_optimizer._experiment_worker import _capture_path


def setup_case(tmp_path):
    project = tmp_path/"project.json"
    project.write_text("{}")
    cfg = dict(connection=str(project), capture=str(project), fpga_installation="a",
               acquisition_installation="b", fpga_id="board", acquisition_id="serial")
    c = MagicMock()
    c.bindings = {"fpga": "F", "acquisition": "A"}
    c.artifacts.register_input.return_value = {"artifact_id":"data"}
    c.fpga.submit_snapshot.return_value = {"snapshot_id":"snap","revision":3}
    c.fpga.preflight.return_value = {"valid":True, "preflight_id":"ok"}
    c.fpga.start_run.return_value = SimpleNamespace(id="r",job_id="j")
    c.fpga.get_run.return_value = {"state":"succeeded","data_readiness":{"ready":True},
                                    "acquisition":{"session_id":"s"}}
    return c, labsuite.session(c,cfg,project,tmp_path,.3)


def test_linked_success(tmp_path):
    c, session = setup_case(tmp_path)
    with session as run:
        folder = tmp_path/"raw"/"record"
        folder.mkdir()
        (folder/"experiment.json").write_text(json.dumps(dict(run_id="r",state="finished",
                                metadata_complete=True,fpga_stop_confirmed=True)))
        directory, rid = run(3,None)
        assert _capture_path(directory,tmp_path,rid)[0] == folder
    assert c.fpga.start_run.call_args.args[0]["acquisition"]["mode"] == "fpga_linked"
    c.acquisition.start_capture.assert_not_called()
    c.fpga.disconnect.assert_called_once()
    c.resources.release.assert_called_once()


def test_invalid_preflight(tmp_path):
    c, session = setup_case(tmp_path)
    c.fpga.preflight.return_value = {"valid":False}
    with pytest.raises(RuntimeError,match="预检"),session:
        pass
    c.fpga.start_run.assert_not_called()
    c.resources.release.assert_called_once()


def test_uncertain_start(tmp_path):
    c, session = setup_case(tmp_path)
    c.fpga.start_run.side_effect = TimeoutError()
    with pytest.raises(RuntimeError,match="待核实"), session as run:
        run(1,None)
    c.fpga.start_run.assert_called_once()
    c.fpga.disconnect.assert_not_called()
    assert labsuite.read(tmp_path/"labsuite-run.json")["request_id"]


def test_trigger_failure(tmp_path):
    c, session = setup_case(tmp_path)
    c.fpga.get_run.side_effect = [{"state":"running"},{"state":"cancelled"}]
    stepper = MagicMock()
    stepper.check.side_effect = ValueError("NI")
    with pytest.raises(ValueError,match="NI"),session as run:
        run(1,stepper)
    assert c.fpga.stop_run.call_args.kwargs["mode"] == "boundary"


def test_unmatched(tmp_path):
    _, session = setup_case(tmp_path)
    with pytest.raises(RuntimeError,match="匹配"),session as run:
        (tmp_path/"raw"/"experiment.json").write_text('{"run_id":"other"}')
        run(1,None)


def test_no_simulation():
    c = MagicMock()
    c.services.ensure.return_value = {"execution_mode":"simulation"}
    with pytest.raises(RuntimeError,match="环境"):
        labsuite.verify_services(c,{})


def test_backend_toggle(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from cz_optimizer.gui import MainWindow
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "settings.json")
    fields = window.hardware_fields
    fields["fpga_root"].setText("old")
    fields["labsuite"].setText(str(tmp_path / "invalid.json"))
    assert fields["fpga_root"].parentWidget().isHidden()
    assert fields["counter_port"].isHidden()
    fields["labsuite"].clear()
    assert not fields["fpga_root"].parentWidget().isHidden()
    assert not fields["counter_port"].isHidden()
    assert fields["fpga_root"].text() == "old"
    window.close()
    app.processEvents()

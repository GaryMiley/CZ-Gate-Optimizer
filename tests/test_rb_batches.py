import json
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication

from cz_optimizer.gui import MainWindow
from cz_optimizer.rb import MAX_START, choose_batch, paired_settings, seed_table


def manifest(directory, start, count=8):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "rb-circuits.json"
    path.write_text(json.dumps([{"layers": d, "seed": seed}
                                for d, seed in seed_table(start, count)]), encoding="utf8")
    return path


def test_old_tables_and_cross_day_overlap(tmp_path):
    path = manifest(tmp_path / "20261213" / "20261213_092500", 195000)
    a = set(seed_table(195000, 8))
    assert len(a.intersection(seed_table(195001, 8))) == 42
    assert paired_settings(path) == (195000, 8)
    assert choose_batch(tmp_path, 195000, 8, True)[0] == 196000
    assert choose_batch(tmp_path, 195001, 8, True)[0] == 196001
    manifest(tmp_path / "20261214" / "20261214_191234", 196000)
    start, batch = choose_batch(tmp_path, 195000, 99, True)
    assert start == 197000 and len(set(s for _, s in batch)) == 594
    assert choose_batch(tmp_path, 195000, 8, False) == (195000, seed_table(195000, 8))
    # Same seed number at different depths must also be excluded.
    assert choose_batch(tmp_path, 195100, 8, True)[0] == 197100


def test_bad_manifest_and_no_wraparound(tmp_path):
    path = manifest(tmp_path / "stopped", MAX_START)
    with pytest.raises(ValueError, match="上限"):
        choose_batch(tmp_path, MAX_START, 8, True)
    path.write_text('[{"layers":0,"seed":15}]')
    with pytest.raises(ValueError, match="完整"):
        paired_settings(path)
    path.write_text("broken")
    with pytest.raises(ValueError, match="无法核对"):
        choose_batch(tmp_path, 0, 8, True)
    assert choose_batch(tmp_path, 123, 1, False)[0] == 123


def test_ab_import_settings_and_persistence(tmp_path):
    app = QApplication.instance() or QApplication([])
    config = tmp_path / "settings.json"
    path = manifest(tmp_path / "20261215" / "20261215_123456", 196000, 5)
    config.write_text(json.dumps({"hardware": {"output": str(tmp_path)},
                                  "calibration": {"arm_mode": 190, "rb_shots": 32}}))
    window = MainWindow(config)
    try:
        assert window.calibration_options().rb_independent
        assert window.calibration_fields["rb_seed"][0].singleStep() == 1000
        with patch("cz_optimizer.gui.QFileDialog.getOpenFileName", return_value=(str(path), "")):
            window.rb_import.click()
        o = window.calibration_options()
        assert (o.rb_independent, o.rb_seed, o.rb_seeds, o.rb_shots) == (False, 196000, 5, 32)
        window.save_settings(window.reference_settings())
    finally:
        window.close()
    window = MainWindow(config)
    try:
        assert window.calibration_options() == o
        window.rb_policy.setCurrentIndex(0)
        assert window.calibration_options().rb_independent
    finally:
        window.close()
        app.processEvents()


def test_labsuite_independent_history(tmp_path):
    namespace = tmp_path / "LabSuite" / ("a" * 16)
    manifest(tmp_path / "20261213" / "legacy", 195000)
    manifest(namespace / "20261214" / "linked", 196000)
    for root in (tmp_path, namespace, namespace.with_name("b" * 16)):
        assert choose_batch(root, 195000, 8, True)[0] == 197000
        assert choose_batch(root, 195000, 8, False)[0] == 195000

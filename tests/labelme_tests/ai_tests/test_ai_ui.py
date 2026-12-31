import copy
import json
import shutil

import numpy as np
import pytest
from PIL import Image
from qtpy import QtCore
from qtpy import QtWidgets

from labelme.app import MainWindow
from labelme.ai.model_manager import ModelManager
from labelme.label_file import LabelFile
from labelme.widgets import BatchDialog


def _write_sample(path, size=(300, 200)):
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 90
    Image.fromarray(arr).save(path)


def _make_window(qtbot, config, image_path, output_file=None):
    win = MainWindow(
        config=config,
        filename=str(image_path),
        output_file=(None if output_file is None else str(output_file)),
    )
    qtbot.addWidget(win)
    win.resize(1100, 760)
    win.show()
    qtbot.waitUntil(
        lambda: getattr(win, "imageData", None) is not None
        and win.canvas.pixmap is not None
        and not win.canvas.pixmap.isNull(),
        timeout=5000,
    )
    return win


def _canvas_pos(win, x, y):
    off = win.canvas.offsetToCenter()
    scale = win.canvas.scale
    return QtCore.QPoint(
        int(round((float(x) + off.x()) * scale)),
        int(round((float(y) + off.y()) * scale)),
    )


@pytest.mark.gui
def test_ai_panel_no_models_and_error_feedback(qtbot, tmp_path, ai_config, monkeypatch):
    config = copy.deepcopy(ai_config)
    config["ai"]["model_dir"] = str(tmp_path / "empty")
    warnings = []
    ok_value = QtWidgets.QMessageBox.Ok

    class FakeMessageBox(object):
        Ok = ok_value

        @staticmethod
        def warning(*args, **kwargs):
            warnings.append(args)
            return ok_value

    monkeypatch.setattr(
        "labelme.app.QtWidgets.QMessageBox", FakeMessageBox
    )
    img = tmp_path / "sample.png"
    _write_sample(img)
    win = _make_window(qtbot, config, img)
    try:
        assert win.aiPanel.modelCombo.currentText() == "未找到模型"
        assert win.actions.aiBatch.isEnabled() is False
        assert win.aiPanel.batchButton.isEnabled() is False
        win.actions.aiMode.trigger()
        assert win.aiController.mode_on is False
        assert win.aiPanel.modeButton.isChecked() is False
        assert win.actions.aiMode.isChecked() is False
        assert warnings
        assert "AI-E001" in warnings[-1][2]
    finally:
        win.setClean()
        win.close()


@pytest.mark.gui
def test_ai_mode_end_to_end_click_preview_accept_save_undo(
    qtbot, tmp_path, ai_config
):
    img = tmp_path / "sample.png"
    out_json = tmp_path / "sample.json"
    _write_sample(img)
    win = _make_window(qtbot, ai_config, img, output_file=out_json)
    try:
        assert win.aiToolBar.isVisible()
        assert win.aiPanel.modelCombo.findText("tiny_demo") >= 0
        assert win.actions.aiMode.isEnabled()
        win.actions.aiMode.trigger()
        assert win.aiController.mode_on is True
        assert win.aiPanel.modeButton.isChecked() is True
        assert win.actions.createMode.isEnabled() is False
        assert win.actions.editMode.isEnabled() is False
        assert win.canvas.ai_mode is True
        pos = _canvas_pos(win, 150, 100)
        with qtbot.waitSignal(
            win.aiController.previewReady, timeout=10000
        ) as blocker:
            qtbot.mouseClick(
                win.canvas, QtCore.Qt.LeftButton, pos=pos
            )
        result = blocker.args[0]
        assert result.mask[100, 150]
        qtbot.waitUntil(lambda: win.aiPanel.acceptButton.isEnabled())
        assert win.canvas._ai_preview_image is not None
        qtbot.mouseClick(
            win.aiPanel.acceptButton, QtCore.Qt.LeftButton
        )
        assert len(win.canvas.shapes) == 1
        assert len(win.labelList) == 1
        shape = win.canvas.shapes[0]
        assert shape.shape_type == "polygon"
        assert shape.label == "object"
        assert shape.other_data["ai_generated"] is True
        assert shape.other_data["ai_prompt"]["kind"] == "point"
        assert win.dirty is True
        assert win.actions.undo.isEnabled()
        # AC-04: accepted AI results are ordinary editable Shapes.
        old_x = shape.points[0].x()
        shape.moveVertexBy(0, QtCore.QPointF(3.0, 4.0))
        assert shape.points[0].x() != old_x
        shape.label = "object_edited"
        win._saveFile(str(out_json))
        assert out_json.is_file()
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert set(data.keys()) == {
            "version",
            "flags",
            "shapes",
            "imagePath",
            "imageData",
            "imageHeight",
            "imageWidth",
        }
        assert data["shapes"][0]["ai_model"] == "tiny_demo"
        assert data["shapes"][0]["ai_generated"] is True
        assert data["shapes"][0]["label"] == "object_edited"
        lf = LabelFile(str(out_json))
        assert lf.shapes[0]["other_data"]["ai_prompt"]["kind"] == "point"
        win.undoShapeEdit()
        assert len(win.canvas.shapes) == 0
        assert len(win.labelList) == 0
        win.actions.aiMode.trigger()
        assert win.aiController.mode_on is False
        assert win.actions.createMode.isEnabled() is True
    finally:
        win.dirty = False
        win.close()


@pytest.mark.gui
def test_ai_menu_shortcut_and_consecutive_undo(qtbot, tmp_path, ai_config):
    img = tmp_path / "sample.png"
    _write_sample(img)
    win = _make_window(qtbot, ai_config, img)
    changes = []
    win.aiController.modeChanged.connect(changes.append)
    try:
        win.activateWindow()
        qtbot.waitUntil(win.isActiveWindow)
        win.actions.aiMode.trigger()
        assert changes == [True] and win.actions.aiMode.isEnabled()
        for x in (70, 210):
            with qtbot.waitSignal(win.aiController.previewReady, timeout=10000):
                qtbot.mouseClick(
                    win.canvas, QtCore.Qt.LeftButton, pos=_canvas_pos(win, x, 100)
                )
            qtbot.keyClick(win.canvas, QtCore.Qt.Key_Return)
        assert len(win.canvas.shapes) == 2
        qtbot.keyClick(
            win.canvas,
            QtCore.Qt.Key_A,
            modifier=QtCore.Qt.ControlModifier | QtCore.Qt.AltModifier,
        )
        assert changes == [True, False] and not win.aiPanel.modeButton.isChecked()
        for remaining in (1, 0):
            qtbot.keyClick(
                win.canvas, QtCore.Qt.Key_Z, modifier=QtCore.Qt.ControlModifier
            )
            assert len(win.canvas.shapes) == len(win.labelList) == remaining
        assert not win.actions.undo.isEnabled()
    finally:
        win.dirty = False
        win.close()


@pytest.mark.gui
def test_ai_switch_image_rejects_previous_preview(qtbot, tmp_path, ai_config):
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    _write_sample(first)
    _write_sample(second, size=(160, 120))
    win = _make_window(qtbot, ai_config, first)
    ctrl = win.aiController
    try:
        win.aiPanel.modeButton.click()
        with qtbot.waitSignal(ctrl.previewReady, timeout=10000):
            ctrl.add_point_prompt(210, 100)
        assert win.loadFile(str(second))
        assert ctrl.mode_on and win.canvas.ai_mode
        assert not win.aiPanel.acceptButton.isEnabled()
        qtbot.keyClick(win.canvas, QtCore.Qt.Key_Return)
        assert not win.canvas.shapes and not win.dirty
        with qtbot.waitSignal(ctrl.previewReady, timeout=10000):
            ctrl.add_point_prompt(80, 60)
        assert ctrl.preview.mask.shape == (120, 160)
        win.aiPanel.acceptButton.click()
        prompt = win.canvas.shapes[0].other_data["ai_prompt"]
        assert prompt["points"] == [[80.0, 60.0, 1]]
    finally:
        win.dirty = False
        win.close()


@pytest.mark.gui
def test_ai_model_selector_matches_default_and_accepted_metadata(
    qtbot, tmp_path, ai_config
):
    models = tmp_path / "models"
    other = models / "tiny_other"
    shutil.copytree(models / "tiny_demo", other)
    manifest = other / "manifest.json"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace("tiny_demo", "tiny_other"),
        encoding="utf-8",
    )
    ai_config["ai"]["default_model"] = "tiny_other"
    img = tmp_path / "sample.png"
    _write_sample(img)
    win = _make_window(qtbot, ai_config, img)
    try:
        win.aiPanel.modeButton.click()
        assert win.aiPanel.current_model_name() == "tiny_other"
        with qtbot.waitSignal(win.aiController.previewReady, timeout=10000):
            win.aiController.add_point_prompt(100, 100)
        win.aiPanel.modelCombo.setCurrentText("tiny_demo")
        assert win.aiPanel.current_model_name() == "tiny_demo"
        assert not win.aiPanel.acceptButton.isEnabled()
        assert win.canvas._ai_preview_image is None
        with qtbot.waitSignal(win.aiController.previewReady, timeout=10000):
            win.aiController.add_point_prompt(150, 100)
        win.aiPanel.acceptButton.click()
        assert win.canvas.shapes[0].other_data["ai_model"] == "tiny_demo"
    finally:
        win.dirty = False
        win.close()


@pytest.mark.gui
def test_ai_box_drag_in_canvas_through_ui(qtbot, tmp_path, ai_config):
    img = tmp_path / "sample.png"
    _write_sample(img)
    win = _make_window(qtbot, ai_config, img)
    try:
        win.actions.aiMode.trigger()
        win.aiPanel.promptButtons["box"].click()
        assert win.canvas._ai_prompt_mode == "box"
        start = _canvas_pos(win, 60, 50)
        end = _canvas_pos(win, 240, 160)
        qtbot.mousePress(win.canvas, QtCore.Qt.LeftButton, pos=start)
        qtbot.mouseMove(win.canvas, end)
        with qtbot.waitSignal(
            win.aiController.previewReady, timeout=10000
        ) as blocker:
            qtbot.mouseRelease(win.canvas, QtCore.Qt.LeftButton, pos=end)
        result = blocker.args[0]
        meta = result.prompt.to_metadata()
        assert meta["kind"] == "box"
        assert abs(meta["box"][0] - 60) <= 2
        assert abs(meta["box"][1] - 50) <= 2
        assert abs(meta["box"][2] - 240) <= 2
        assert abs(meta["box"][3] - 160) <= 2
        assert result.mask[105, 150]
        assert win.canvas._ai_box is not None
    finally:
        win.dirty = False
        win.close()


@pytest.mark.gui
def test_batch_dialog_runs_in_background_and_writes_json(
    qtbot, tmp_path, ai_config, monkeypatch
):
    input_dir = tmp_path / "batch_in"
    input_dir.mkdir()
    for i in range(3):
        _write_sample(input_dir / ("img_%02d.png" % i), size=(80, 60))
    messages = []
    ok_value = QtWidgets.QMessageBox.Ok

    class FakeMessageBox(object):
        Ok = ok_value

        @staticmethod
        def information(*args, **kwargs):
            messages.append(("info", args))
            return ok_value

        @staticmethod
        def warning(*args, **kwargs):
            messages.append(("warn", args))
            return ok_value

    monkeypatch.setattr(
        "labelme.widgets.ai_panel.QtWidgets.QMessageBox", FakeMessageBox
    )
    out_dir = tmp_path / "batch_out"
    dialog = BatchDialog(
        None,
        config=ai_config,
        models=ModelManager(ai_config["ai"]["model_dir"]).list_models(),
    )
    qtbot.addWidget(dialog)
    dialog.inputEdit.setText(str(input_dir))
    dialog.outputEdit.setText(str(out_dir))
    dialog.show()
    qtbot.mouseClick(dialog.startButton, QtCore.Qt.LeftButton)
    qtbot.waitUntil(
        lambda: (
            not dialog._running
            and len(list(out_dir.glob("*.json"))) == 3
        ),
        timeout=15000,
    )
    assert any(kind == "info" for kind, _ in messages)
    assert "成功 3" in dialog.logEdit.toPlainText()
    for i in range(3):
        lf = LabelFile(str(out_dir / ("img_%02d.json" % i)))
        assert lf.shapes
        assert lf.shapes[0]["other_data"]["ai_generated"] is True
    dialog.close()


@pytest.mark.gui
def test_corrupt_json_does_not_crash_labelme(qtbot, tmp_path, ai_config):
    img = tmp_path / "sample.png"
    _write_sample(img)
    bad_json = tmp_path / "sample.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    errors = []
    win = MainWindow(config=ai_config, filename=str(img))
    qtbot.addWidget(win)
    def capture(title, message):
        errors.append((title, message))

    win.errorMessage = capture
    win.show()
    qtbot.waitUntil(lambda: len(errors) > 0, timeout=5000)
    assert not win.loadFile(str(img))
    assert len(errors) >= 2
    win.dirty = False
    win.close()

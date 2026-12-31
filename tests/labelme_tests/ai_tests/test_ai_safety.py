import pytest
from PIL import Image
from qtpy import QtWidgets

from labelme.ai import ModelManager
from labelme.app import MainWindow
from labelme.label_file import LabelFile, LabelFileError
from labelme.widgets import BatchDialog


def test_failed_json_serialization_preserves_previous_file(tmp_path):
    target = tmp_path / "saved.json"
    target.write_bytes(b'{"shapes": []}')
    with pytest.raises(LabelFileError):
        LabelFile().save(str(target), [{"bad": object()}], "image.jpg", 64, 64)
    assert target.read_bytes() == b'{"shapes": []}'
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.gui
def test_cancel_save_preserves_preview_and_dirty_canvas(qtbot, tmp_path, ai_config, monkeypatch):
    path = tmp_path / "draft.png"
    Image.new("RGB", (64, 64)).save(path)
    win = MainWindow(config=ai_config, filename=str(path))
    qtbot.addWidget(win)
    win.show()
    qtbot.waitUntil(lambda: getattr(win, "imageData", None) is not None)
    try:
        win.aiPanel.modeButton.click()
        with qtbot.waitSignal(win.aiController.previewReady, timeout=5000):
            win.aiController.add_point_prompt(32, 32)
        win.aiPanel.acceptButton.click()
        with qtbot.waitSignal(win.aiController.previewReady, timeout=5000):
            win.aiController.add_point_prompt(10, 10)
        preview = win.aiController.preview
        mb = QtWidgets.QMessageBox
        monkeypatch.setattr(mb, "question", lambda *args: mb.Save)
        monkeypatch.setattr(win, "saveFileDialog", lambda: "")
        assert not win.close()
        assert win.dirty and win.isVisible() and len(win.canvas.shapes) == 1
        assert win.aiController.preview is preview and preview is not None
        win._config["auto_save"] = True
        win.setClean()
        monkeypatch.setattr(win, "saveLabels", lambda filename: False)
        win.setDirty()
        assert win.dirty and win.actions.save.isEnabled()
    finally:
        win.setClean()
        win.close()


@pytest.mark.gui
def test_batch_reject_waits_for_worker(qtbot, tmp_path, ai_config, monkeypatch):
    models = ModelManager(ai_config["ai"]["model_dir"]).list_models()
    dialog = BatchDialog(config=ai_config, models=models)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.inputEdit.setText(str(tmp_path))
    Image.new("RGB", (64, 64)).save(tmp_path / "draft.png")
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: None)
    dialog.startButton.click()
    assert dialog._running
    dialog.reject()
    assert dialog.isVisible() and dialog._close_pending
    qtbot.waitUntil(lambda: not dialog.isVisible(), timeout=10000)
    assert not dialog._running and dialog._thread is None

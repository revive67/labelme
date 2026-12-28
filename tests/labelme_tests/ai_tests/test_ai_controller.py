import copy
import os.path as osp
import shutil
import time

import numpy as np
from qtpy import QtCore

from labelme.ai.controller import AiController
from labelme.ai.models import AiState
from labelme.ai.models import PredictionResult
from labelme.ai.models import Prompt
from labelme.config import get_default_config

from .conftest import FakeWindow


def _controller(qtbot, config, window):
    ctrl = AiController(window, config=config)
    return ctrl


def test_toggle_without_models_emits_error_and_stays_off(qtbot, tmp_path, ai_config, rgb_array):
    config = copy.deepcopy(ai_config)
    config["ai"]["model_dir"] = str(tmp_path / "empty_models")
    window = FakeWindow(config, rgb_array)
    ctrl = _controller(qtbot, config, window)
    errors = []
    ctrl.errorOccurred.connect(errors.append)
    assert ctrl.toggle_mode(True) is False
    assert ctrl.mode_on is False
    assert ctrl.state == AiState.IDLE
    assert errors and "AI-E001" in errors[0]
    assert window.canvas.ai_mode is False
    ctrl.shutdown()


def test_toggle_point_preview_accept_creates_editable_shape(qtbot, ai_config, fake_window):
    ctrl = _controller(qtbot, ai_config, fake_window)
    try:
        assert ctrl.toggle_mode(True) is True
        assert ctrl.mode_on and fake_window.canvas.ai_mode
        assert ctrl.current_model.name == "tiny_demo"
        with qtbot.waitSignal(ctrl.previewReady, timeout=10000) as blocker:
            assert ctrl.add_point_prompt(150.0, 100.0, 1) is True
        result = blocker.args[0]
        qtbot.waitUntil(lambda: ctrl.state == AiState.PREVIEW, timeout=2000)
        assert result.mask[100, 150]
        assert ctrl.preview is result
        assert fake_window.canvas._ai_preview_image is not None
        assert len(fake_window.canvas._ai_prompt_points) == 1
        accepted = []
        ctrl.shapesAccepted.connect(accepted.append)
        shapes = ctrl.accept_preview()
        assert len(shapes) >= 1
        assert accepted and accepted[0] == shapes
        assert fake_window.accepted == shapes
        shape = shapes[0]
        assert shape.shape_type == "polygon"
        assert shape.label == "object"
        assert len(shape.points) >= 3
        assert shape.isClosed()
        assert shape.other_data["ai_generated"] is True
        assert shape.other_data["ai_model"] == "tiny_demo"
        assert 0.9 <= shape.other_data["ai_score"] <= 1.0
        assert shape.other_data["ai_elapsed_ms"] >= 0
        assert shape.other_data["ai_prompt"]["kind"] == "point"
        assert shape.other_data["ai_prompt"]["points"] == [[150.0, 100.0, 1]]
        assert ctrl.state == AiState.PROMPTING
        assert ctrl.preview is None
        assert fake_window.canvas._ai_preview_image is None
    finally:
        ctrl.shutdown()


def test_discard_preview_keeps_prompts_and_clear_removes_all(qtbot, ai_config, fake_window):
    ctrl = _controller(qtbot, ai_config, fake_window)
    try:
        assert ctrl.toggle_mode(True)
        with qtbot.waitSignal(ctrl.previewReady, timeout=10000):
            assert ctrl.add_point_prompt(120.0, 90.0, 1)
        assert ctrl.state == AiState.PREVIEW
        ctrl.discard_preview()
        assert ctrl.state == AiState.PROMPTING
        assert ctrl.preview is None
        assert len(ctrl.prompts["points"]) == 1
        assert fake_window.canvas._ai_preview_image is None
        assert len(fake_window.canvas._ai_prompt_points) == 1
        ctrl.clear_prompts()
        assert ctrl.prompts == {"points": [], "box": None}
        assert fake_window.canvas._ai_prompt_points == []
        assert ctrl.state == AiState.PROMPTING
    finally:
        ctrl.shutdown()


def test_stale_result_and_invalid_point_are_ignored(qtbot, ai_config, fake_window):
    ctrl = _controller(qtbot, ai_config, fake_window)
    try:
        assert ctrl.toggle_mode(True)
        fake = PredictionResult(
            mask=np.ones((20, 20), dtype=bool),
            score=0.99,
            elapsed_ms=1.0,
            model_name="old",
            prompt=Prompt(points=[(1.0, 1.0, 1)]),
        )
        ctrl._on_result(999999, fake)
        assert ctrl.state == AiState.PROMPTING
        assert ctrl.preview is None
        errors = []
        ctrl.errorOccurred.connect(errors.append)
        assert ctrl.add_point_prompt(99999.0, 0.0, 1) is False
        assert errors and "AI-E005" in errors[0]
        assert ctrl.state == AiState.PROMPTING
    finally:
        ctrl.shutdown()


def test_box_prompt_and_reset_session(qtbot, ai_config, fake_window):
    ctrl = _controller(qtbot, ai_config, fake_window)
    try:
        assert ctrl.toggle_mode(True)
        with qtbot.waitSignal(ctrl.previewReady, timeout=10000) as blocker:
            assert ctrl.set_box_prompt((40.0, 50.0, 160.0, 130.0))
        result = blocker.args[0]
        assert result.mask.any()
        qtbot.waitUntil(lambda: ctrl.state == AiState.PREVIEW, timeout=2000)
        assert result.prompt.to_metadata()["kind"] == "box"
        shapes = ctrl.accept_preview()
        assert shapes
        assert shapes[0].other_data["ai_prompt"]["kind"] == "box"
        with qtbot.waitSignal(ctrl.previewReady, timeout=10000):
            assert ctrl.set_box_prompt((20.0, 20.0, 100.0, 100.0))
        ctrl.reset_session()
        assert ctrl.preview is None
        assert ctrl.prompts == {"points": [], "box": None}
        assert ctrl.state == AiState.PROMPTING
        assert fake_window.canvas._ai_preview_image is None
    finally:
        ctrl.shutdown()


def test_model_switch_and_missing_model(qtbot, tmp_path, ai_config, ai_model_dir, fake_window):
    second = osp.join(tmp_path, "models", "tiny_demo2")
    shutil.copytree(osp.join(ai_model_dir, "tiny_demo"), second)
    manifest = osp.join(second, "manifest.json")
    with open(manifest, "r", encoding="utf-8") as f:
        text = f.read().replace("tiny_demo", "tiny_demo2")
    with open(manifest, "w", encoding="utf-8") as f:
        f.write(text)
    config = copy.deepcopy(ai_config)
    config["ai"]["model_dir"] = osp.join(tmp_path, "models")
    window = FakeWindow(config, np.zeros((50, 50, 3), dtype=np.uint8))
    ctrl = _controller(qtbot, config, window)
    errors = []
    ctrl.errorOccurred.connect(errors.append)
    try:
        assert ctrl.toggle_mode(True)
        assert ctrl.current_model.name == "tiny_demo"
        assert ctrl.set_model("tiny_demo2") is True
        assert ctrl.current_model.name == "tiny_demo2"
        assert ctrl.set_model("nope") is False
        assert errors and "AI-E002" in errors[-1]
        assert ctrl.current_model.name == "tiny_demo2"
    finally:
        ctrl.shutdown()


def test_worker_failure_falls_back_to_manual(qtbot, tmp_path, ai_config, ai_model_dir, rgb_array):
    target = osp.join(ai_model_dir, "tiny_demo")
    with open(osp.join(target, "encoder.onnx"), "wb") as f:
        f.write(b"not a valid onnx")
    config = copy.deepcopy(ai_config)
    config["ai"]["model_dir"] = ai_model_dir
    window = FakeWindow(config, rgb_array)
    ctrl = _controller(qtbot, config, window)
    errors = []
    ctrl.errorOccurred.connect(errors.append)
    try:
        assert ctrl.toggle_mode(True)
        with qtbot.waitSignal(ctrl.errorOccurred, timeout=10000):
            assert ctrl.add_point_prompt(100.0, 100.0, 1)
        assert errors and "AI-E003" in errors[-1]
        assert ctrl.mode_on is False
        assert ctrl.state == AiState.IDLE
        assert window.canvas.ai_mode is False
    finally:
        ctrl.shutdown()


def test_inference_does_not_block_qt_event_loop(
    qtbot, monkeypatch, ai_config, fake_window
):
    class SlowPredictor(object):
        def __init__(self, spec, device="cpu", threshold=None):
            self.spec = spec

        def predict(self, image, prompt):
            time.sleep(0.4)
            h, w = image.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[20:60, 20:60] = True
            return PredictionResult(
                mask=mask,
                score=0.88,
                elapsed_ms=400.0,
                model_name=self.spec.name,
                prompt=prompt,
            )

        def close(self):
            pass

    monkeypatch.setattr("labelme.ai.worker.OnnxPredictor", SlowPredictor)
    ctrl = _controller(qtbot, ai_config, fake_window)
    fired = {"timer": False}
    try:
        assert ctrl.toggle_mode(True)
        QtCore.QTimer.singleShot(
            50, lambda: fired.__setitem__("timer", True)
        )
        with qtbot.waitSignal(ctrl.previewReady, timeout=5000):
            assert ctrl.add_point_prompt(100.0, 100.0, 1)
        assert fired["timer"] is True
        assert ctrl.state == AiState.PREVIEW
    finally:
        ctrl.shutdown()

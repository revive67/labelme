import json
import os.path as osp
import time
from dataclasses import replace

import numpy as np
import pytest

from labelme.ai.model_manager import ModelManager
from labelme.ai.models import AiAutoPromptError
from labelme.ai.models import AiInputError
from labelme.ai.models import AiModelError
from labelme.ai.models import Prompt
from labelme.ai.predictor import OnnxPredictor


def _spec(ai_model_dir):
    return ModelManager(ai_model_dir).list_models()[0]


def test_preprocess_scales_and_pads_to_input_size(ai_model_dir):
    pred = OnnxPredictor(_spec(ai_model_dir))
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    tensor, transform = pred.preprocess(image)
    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == np.float32
    assert transform["new_w"] == 256
    assert transform["new_h"] == 128
    assert abs(transform["scale_x"] - 1.28) < 1e-6
    assert transform["orig_w"] == 200 and transform["orig_h"] == 100


def test_predict_point_mask_contains_prompt_and_metadata(ai_model_dir, rgb_array):
    pred = OnnxPredictor(_spec(ai_model_dir), device="cpu", threshold=0.5)
    prompt = Prompt(points=[(150.0, 100.0, 1)])
    result = pred.predict(rgb_array, prompt)
    assert result.mask.shape == rgb_array.shape[:2]
    assert result.mask.dtype == bool
    assert result.mask.any()
    assert result.mask[100, 150]
    assert result.model_name == "tiny_demo"
    assert result.score is not None and 0.9 <= result.score <= 1.0
    assert result.elapsed_ms >= 0
    meta = result.prompt.to_metadata()
    assert meta["kind"] == "point"
    assert meta["points"] == [[150.0, 100.0, 1]]


def test_predict_box_prompt_centres_mask(ai_model_dir):
    pred = OnnxPredictor(_spec(ai_model_dir))
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    result = pred.predict(image, Prompt(box=(40.0, 50.0, 160.0, 130.0)))
    assert result.mask.any()
    assert result.mask[90, 100]
    assert result.prompt.to_metadata() == {
        "kind": "box",
        "box": [40.0, 50.0, 160.0, 130.0],
    }


def test_embedding_cache_and_clear(ai_model_dir, rgb_array):
    pred = OnnxPredictor(_spec(ai_model_dir))
    pred.predict(rgb_array, Prompt(points=[(100.0, 80.0, 1)]))
    pred.predict(rgb_array, Prompt(points=[(120.0, 90.0, 1)]))
    assert pred.encode_calls == 1
    assert pred.decode_calls == 2
    assert pred.cache_hits == 1
    pred.predict(rgb_array + 1, Prompt(points=[(120.0, 90.0, 1)]))
    assert pred.encode_calls == 2
    pred.clear_cache()
    pred.predict(rgb_array, Prompt(points=[(120.0, 90.0, 1)]))
    assert pred.encode_calls == 3


def test_invalid_image_and_empty_prompt_errors(ai_model_dir, rgb_array):
    pred = OnnxPredictor(_spec(ai_model_dir))
    with pytest.raises(AiInputError):
        pred.predict(rgb_array[:, :, 0], Prompt(points=[(1.0, 1.0, 1)]))
    with pytest.raises(AiInputError):
        pred.predict(rgb_array, Prompt())


def test_predict_auto_grid_and_missing_auto_prompt(ai_model_dir):
    spec = _spec(ai_model_dir)
    pred = OnnxPredictor(spec)
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    result = pred.predict_auto(image)
    assert result.mask.shape == (120, 160)
    assert result.mask.any()
    assert result.prompt.kind == "auto"
    meta = result.prompt.to_metadata()
    assert meta["strategy"] == "grid"
    assert len(meta["points"]) == 16
    assert pred.encode_calls == 1
    assert pred.decode_calls == 16
    spec_no_auto = replace(spec, auto_prompt=None)
    with pytest.raises(AiAutoPromptError) as exc_info:
        OnnxPredictor(spec_no_auto).predict_auto(image)
    assert "AI-E009" in str(exc_info.value)


def test_corrupt_onnx_raises_model_error(tmp_path, ai_model_dir):
    spec = _spec(ai_model_dir)
    bad = tmp_path / "bad_encoder.onnx"
    bad.write_bytes(b"not an onnx model")
    spec.encoder = str(bad)
    # bypass relative path validation only for this load-failure check
    spec.model_dir = str(tmp_path)
    with pytest.raises(AiModelError) as exc_info:
        OnnxPredictor(spec)
    assert "AI-E003" in str(exc_info.value)


def test_1024_image_inference_under_five_seconds(ai_model_dir):
    spec = _spec(ai_model_dir)
    t0 = time.perf_counter()
    pred = OnnxPredictor(spec, device="cpu")
    load_s = time.perf_counter() - t0
    assert load_s < 30.0
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(1024, 1024, 3), dtype=np.uint8)
    result = pred.predict(image, Prompt(points=[(512.0, 512.0, 1)]))
    print("tiny_demo load_s=%.3f predict_ms=%.2f" % (load_s, result.elapsed_ms))
    assert result.mask.shape == (1024, 1024)
    assert result.mask.any()
    assert result.elapsed_ms < 5000.0

import time
from dataclasses import replace
from pathlib import Path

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
    assert (tensor[:, :, :128] < 0).all()
    assert not tensor[:, :, 128:].any()


def test_sam_decoder_labels_preserve_prompt_metadata(ai_model_dir):
    pred = OnnxPredictor(_spec(ai_model_dir))
    image = np.zeros((64, 128, 3), dtype=np.uint8)
    embedding, transform = pred._prepare(image)
    prompt = Prompt(points=[(15, 20, 1), (20, 30, -1)])
    feed = pred._build_decoder_feed(embedding, transform, prompt, image.shape[:2])
    np.testing.assert_array_equal(feed["point_labels"], [[1, 0, -1]])
    np.testing.assert_array_equal(
        feed["point_coords"], [[[30, 40], [40, 60], [0, 0]]]
    )
    assert prompt.to_metadata()["points"] == [[15, 20, 1], [20, 30, -1]]

    prompt.box = (60, 50, 10, 5)
    feed = pred._build_decoder_feed(embedding, transform, prompt, image.shape[:2])
    np.testing.assert_array_equal(feed["point_labels"], [[1, 0, 2, 3]])
    np.testing.assert_array_equal(
        feed["point_coords"][0, -2:], [[20, 10], [120, 100]]
    )
    pred._point_count = 2
    with pytest.raises(AiInputError, match="AI-E005"):
        pred._encode_prompt(prompt, transform)
    prompt.box = None
    _, labels = pred._encode_prompt(prompt, transform)
    np.testing.assert_array_equal(labels, [[1, 0]])


def test_sam_prefers_full_resolution_masks_and_thresholds_logits(ai_model_dir):
    pred = OnnxPredictor(_spec(ai_model_dir), threshold=0.6)
    pred._dec_outputs = ["low_res_masks", "mask_scores", "masks"]
    # Both candidates fit in [0, 1], but SAM returns logits, not probabilities.
    masks = np.zeros((1, 2, 2, 4), dtype=np.float32)
    masks[0, 1, 1, :] = 0.5
    outputs = [np.zeros((1, 2, 4, 4)), np.array([[0.1, 0.9]]), masks]
    _, transform = pred.preprocess(np.zeros((2, 4, 3), dtype=np.uint8))
    result = pred._postprocess(
        outputs, Prompt(), (2, 4), time.perf_counter(), pred.spec.name, transform
    )
    assert result.score == pytest.approx(0.9)
    assert not result.mask[0].any()
    assert result.mask[1].all()
    pred.spec.score_threshold = 0.95
    filtered = pred._postprocess(
        outputs, Prompt(), (2, 4), time.perf_counter(), pred.spec.name, transform
    )
    assert not filtered.mask.any()


def test_sam_restores_low_res_logits_before_thresholding(ai_model_dir):
    pred = OnnxPredictor(_spec(ai_model_dir))
    pred._dec_outputs = ["low_res_logits"]
    _, transform = pred.preprocess(np.zeros((4, 8, 3), dtype=np.uint8))
    # Upsampling logits [-10, 1] leaves only the rightmost two columns positive.
    # Applying sigmoid before interpolation would select three columns instead.
    logits = np.array([[-10.0, 1.0], [-10.0, 1.0]], dtype=np.float32)
    result = pred._postprocess(
        [logits], Prompt(), (4, 8), time.perf_counter(), pred.spec.name, transform
    )
    assert not result.mask[:, :6].any()
    assert result.mask[:, 6:].all()
    # The lower half is padding. Its positive logits must not become foreground.
    result = pred._postprocess(
        [logits.T], Prompt(), (4, 8), time.perf_counter(), pred.spec.name, transform
    )
    assert not result.mask.any()


def test_unpadded_probabilities_are_not_cropped_twice(ai_model_dir):
    pred = OnnxPredictor(_spec(ai_model_dir))
    pred._dec_outputs = ["mask_probs"]
    _, transform = pred.preprocess(np.zeros((4, 8, 3), dtype=np.uint8))
    probs = np.full((2, 4), 0.2, dtype=np.float32)
    probs[1, :] = 0.8
    result = pred._postprocess(
        [probs], Prompt(), (4, 8), time.perf_counter(), pred.spec.name, transform
    )
    assert not result.mask[:2].any()
    assert result.mask[2:].all()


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


def test_corrupt_onnx_raises_model_error(ai_model_dir):
    spec = _spec(ai_model_dir)
    (Path(spec.model_dir) / spec.encoder).write_bytes(b"not an onnx model")
    with pytest.raises(AiModelError, match="AI-E003: 模型加载失败") as exc_info:
        OnnxPredictor(spec)
    assert exc_info.value.__cause__ is not None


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

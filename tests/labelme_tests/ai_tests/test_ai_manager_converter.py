import json
import os.path as osp

import numpy as np
import pytest

from labelme.ai.converter import MaskConverter
from labelme.ai.converter import polygon_area
from labelme.ai.converter import simplify_rdp
from labelme.ai.model_manager import ModelManager
from labelme.ai.models import AiModelError
from labelme.config import get_config
from labelme.config import get_default_config


def test_model_manager_empty_dir_creates_and_returns_empty(tmp_path):
    root = tmp_path / "models"
    manager = ModelManager(str(root))
    assert root.is_dir()
    assert manager.list_models() == []
    assert manager.get_model("missing") is None


def test_model_manager_valid_tiny_demo(ai_model_dir):
    manager = ModelManager(ai_model_dir)
    models = manager.list_models()
    assert len(models) == 1
    spec = models[0]
    assert spec.name == "tiny_demo"
    assert spec.input_size == 256
    assert spec.prompt_types == ["point", "box"]
    assert spec.auto_prompt == "grid"
    assert spec.grid_size == 4
    assert osp.isfile(manager.resolve_path(spec, "encoder"))
    assert osp.isfile(manager.resolve_path(spec, "decoder"))
    assert manager.get_model("tiny_demo") is not None
    assert manager.get_model("nope") is None


def test_model_manager_rejects_bad_manifests(tmp_path):
    root = tmp_path / "models"
    # missing encoder file
    m1 = root / "missing_file"
    m1.mkdir(parents=True)
    (m1 / "manifest.json").write_text(
        json.dumps(
            {
                "name": "bad1",
                "type": "sam_onnx",
                "encoder": "no_encoder.onnx",
                "decoder": "decoder.onnx",
                "input_size": 256,
                "prompt_types": ["point"],
            }
        ),
        encoding="utf-8",
    )
    (m1 / "decoder.onnx").write_bytes(b"x")
    # path traversal and missing field
    m2 = root / "traversal"
    m2.mkdir()
    (m2 / "../outside.onnx").write_bytes(b"x")
    (m2 / "manifest.json").write_text(
        json.dumps(
            {
                "name": "bad2",
                "type": "sam_onnx",
                "encoder": "../outside.onnx",
                "decoder": "decoder.onnx",
                "input_size": 256,
                "prompt_types": ["point"],
            }
        ),
        encoding="utf-8",
    )
    (m2 / "decoder.onnx").write_bytes(b"x")
    m3 = root / "missing_field"
    m3.mkdir()
    (m3 / "manifest.json").write_text(
        json.dumps({"name": "bad3"}), encoding="utf-8"
    )
    manager = ModelManager(str(root))
    assert manager.list_models() == []
    assert len(manager.invalid_models) == 3
    all_errors = " ".join(
        e for item in manager.invalid_models for e in item["errors"]
    )
    assert "不存在" in all_errors or "路径越界" in all_errors
    assert "缺少必备字段" in all_errors


def test_mask_converter_empty_and_single_and_multiple_regions():
    conv = MaskConverter(threshold=0.5, epsilon=1.5, min_area=16)
    assert conv.mask_to_polygons(np.zeros((50, 60), dtype=bool)) == []
    assert conv.mask_to_polygons(None) == []
    mask = np.zeros((80, 100), dtype=bool)
    mask[10:40, 10:40] = True
    polys = conv.mask_to_polygons(mask)
    assert len(polys) == 1
    pts = polys[0]
    assert pts.ndim == 2 and pts.shape[1] == 2 and len(pts) >= 3
    assert polygon_area(pts) > 700
    # two components, sorted by area descending
    mask2 = np.zeros((100, 120), dtype=bool)
    mask2[10:30, 10:30] = True
    mask2[50:90, 60:110] = True
    polys2 = conv.mask_to_polygons(mask2)
    assert len(polys2) == 2
    assert polygon_area(polys2[0]) > polygon_area(polys2[1])


def test_mask_converter_noise_filter_and_float_threshold():
    conv = MaskConverter(threshold=0.5, epsilon=1.5, min_area=20)
    mask = np.zeros((40, 40), dtype=np.float32)
    mask[5:15, 5:15] = 0.9  # area 100
    mask[30:32, 30:32] = 0.9  # noise area 4
    mask[20:30, 20:30] = 0.2  # below threshold
    polys = conv.mask_to_polygons(mask)
    assert len(polys) == 1
    assert polygon_area(polys[0]) > 60


def test_simplify_rdp_reduces_points_and_keeps_endpoints():
    line = np.array(
        [[0.0, 0.0], [1.0, 0.01], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
    )
    simplified = simplify_rdp(line, 0.1)
    assert len(simplified) < len(line)
    assert np.allclose(simplified[0], [0.0, 0.0])
    assert np.allclose(simplified[-1], [0.0, 2.0])


def test_penalty_model_manager_resolve_rejects_absolute(tmp_path, ai_model_dir):
    manager = ModelManager(ai_model_dir)
    spec = manager.list_models()[0]
    spec.encoder = str(tmp_path / "absolute.onnx")
    try:
        manager.resolve_path(spec, "encoder")
    except AiModelError as exc:
        assert "相对路径" in str(exc)
        assert exc.code == "AI-E002" and str(exc).count("AI-E") == 1
    else:
        assert False, "absolute path must be rejected"


def test_config_has_ai_defaults_and_partial_merge():
    default = get_default_config()
    assert default["ai"]["model_dir"] == "~/.labelme/models"
    assert default["ai"]["threshold"] == 0.5
    assert default["ai"]["polygon_epsilon"] == 1.5
    assert default["ai"]["default_label"] == "object"
    merged = get_config("ai:\n  threshold: 0.7\n")
    assert merged["ai"]["threshold"] == 0.7
    assert merged["ai"]["keep_existing"] is True
    assert merged["ai"]["min_polygon_area"] == 16


def test_unavailable_model_directory_is_nonfatal(tmp_path):
    path = tmp_path / "not_a_directory"
    path.write_bytes(b"leave intact")
    manager = ModelManager(str(path))
    assert manager.list_models() == []
    assert manager.invalid_models[0]["path"] == str(path)
    assert path.read_bytes() == b"leave intact"


def test_manifest_rejects_invalid_numeric_fields(ai_model_dir):
    manager = ModelManager(ai_model_dir)
    spec = manager.list_models()[0]
    spec.mean = [True, 1, 1]
    spec.std = [1, 0, None]
    spec.score_threshold = float("nan")
    ok, errors = manager.validate(spec)
    assert not ok and len(errors) == 3


def test_diagonal_regions_keep_both_global_offsets():
    mask = np.zeros((120, 120), dtype=bool)
    mask[40:60, 70:90] = True
    mask[60:80, 90:110] = True
    polys = MaskConverter().mask_to_polygons(mask)
    assert len(polys) == 2
    centers = sorted(tuple(p.mean(axis=0)) for p in polys)
    assert np.allclose(centers, [(79.5, 49.5), (99.5, 69.5)], atol=1)


def test_winding_hole_does_not_replace_outer_boundary():
    mask = np.ones((96, 96), dtype=bool)
    mask[10:86:4, 10:86] = False
    mask[10:83, 10] = False
    poly, = MaskConverter().mask_to_polygons(mask)
    assert polygon_area(poly) > 8900
    assert np.all((poly >= 0) & (poly <= 95))
    assert not np.array_equal(poly[0], poly[-1])

import json
import os
import os.path as osp
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from labelme.ai.batch import BatchAnnotator
from labelme.ai.batch import scan_images
from labelme.ai.model_manager import ModelManager
from labelme.label_file import LabelFile


def _make_images(directory, count, size=(64, 64)):
    os.makedirs(directory, exist_ok=True)
    for i in range(count):
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = (i * 13) % 255
        arr[:, :, 1] = np.linspace(0, 255, size[0], dtype=np.uint8)[None, :]
        Image.fromarray(arr).save(osp.join(directory, "img_%02d.png" % i))


def _config(ai_config, input_dir, output_dir, skip_existing=True, **kwargs):
    spec = ModelManager(ai_config["ai"]["model_dir"]).list_models()[0]
    cfg = {
        "input_dir": input_dir,
        "output_dir": output_dir,
        "model_spec": spec,
        "device": "cpu",
        "threshold": 0.5,
        "epsilon": 1.5,
        "min_area": 16,
        "default_label": "object",
        "skip_existing": skip_existing,
    }
    cfg.update(kwargs)
    return cfg


def test_scan_images_sorted_and_filtered(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    (d / "b.png").write_bytes(b"x")
    (d / "a.JPG").write_bytes(b"x")
    (d / "notes.txt").write_text("x")
    (d / "sub").mkdir()
    names = [osp.basename(p) for p in scan_images(str(d))]
    assert names == ["a.JPG", "b.png"]


def test_batch_20_images_skip_existing_and_json_metadata(tmp_path, ai_config):
    input_dir = str(tmp_path / "imgs")
    output_dir = str(tmp_path / "out")
    _make_images(input_dir, 20)
    os.makedirs(output_dir, exist_ok=True)
    sentinel = osp.join(output_dir, "img_00.json")
    with open(sentinel, "w", encoding="utf-8") as f:
        json.dump({"sentinel": True}, f)
    annotator = BatchAnnotator()
    progress = []
    finished = []
    annotator.progress.connect(
        lambda done, total, name: progress.append((done, total, name))
    )
    annotator.finished.connect(finished.append)
    summary = annotator.start(
        _config(ai_config, input_dir, output_dir, skip_existing=True)
    )
    assert summary is not None
    assert summary["total"] == 20
    assert summary["success"] == 19
    assert summary["skipped"] == 1
    assert summary["failed"] == 0
    assert summary["cancelled"] is False
    assert len(progress) == 20
    assert progress[-1][:2] == (20, 20)
    assert finished and finished[0] == summary
    with open(sentinel, "r", encoding="utf-8") as f:
        assert json.load(f) == {"sentinel": True}
    expected_top = {
        "version",
        "flags",
        "shapes",
        "imagePath",
        "imageData",
        "imageHeight",
        "imageWidth",
    }
    for i in range(1, 20):
        json_path = osp.join(output_dir, "img_%02d.json" % i)
        assert osp.isfile(json_path)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert set(data.keys()) == expected_top
        assert data["imageData"] is None
        assert data["imageHeight"] == 64 and data["imageWidth"] == 64
        assert data["shapes"]
        for shape in data["shapes"]:
            assert shape["label"] == "object"
            assert shape["shape_type"] == "polygon"
            assert len(shape["points"]) >= 3
            assert shape["ai_generated"] is True
            assert shape["ai_model"] == "tiny_demo"
            assert shape["ai_prompt"]["kind"] == "auto"
            assert shape["ai_prompt"]["strategy"] == "grid"
            assert len(shape["ai_prompt"]["points"]) == 16
        lf = LabelFile(json_path)
        assert lf.shapes
        assert lf.shapes[0]["other_data"]["ai_generated"] is True
        assert lf.shapes[0]["other_data"]["ai_model"] == "tiny_demo"


def test_batch_overwrites_when_skip_existing_false(tmp_path, ai_config):
    input_dir = str(tmp_path / "imgs")
    output_dir = str(tmp_path / "out")
    _make_images(input_dir, 2)
    os.makedirs(output_dir)
    for i in range(2):
        with open(
            osp.join(output_dir, "img_%02d.json" % i), "w", encoding="utf-8"
        ) as f:
            json.dump({"sentinel": True}, f)
    annotator = BatchAnnotator()
    summary = annotator.start(
        _config(ai_config, input_dir, output_dir, skip_existing=False)
    )
    assert summary["success"] == 2 and summary["skipped"] == 0
    with open(osp.join(output_dir, "img_00.json"), encoding="utf-8") as f:
        data = json.load(f)
    assert "shapes" in data and data["shapes"]


@pytest.mark.parametrize("skip_existing", [True, False])
def test_batch_rejects_all_colliding_images(tmp_path, ai_config, skip_existing):
    src, out = tmp_path / "imgs", tmp_path / "out"
    _make_images(src, 2)
    Image.new("RGB", (64, 64)).save(src / "img_00.JPG")
    out.mkdir()
    target = out / "img_00.json"
    if not skip_existing:
        target.write_bytes(b'{"manual": true}')

    summary = BatchAnnotator().start(
        _config(ai_config, src, out, skip_existing)
    )

    assert summary["success"] == 1 and (out / "img_01.json").is_file()
    assert summary["failed"] == 2 and summary["skipped"] == 0
    assert [osp.basename(item["file"]) for item in summary["failed_files"]] == [
        "img_00.JPG",
        "img_00.png",
    ]
    assert all("AI-E008" in item["error"] for item in summary["failed_files"])
    if skip_existing:
        assert not target.exists()
    else:
        assert target.read_bytes() == b'{"manual": true}'


def test_batch_failed_save_preserves_original(tmp_path, ai_config, monkeypatch):
    src, out = tmp_path / "imgs", tmp_path / "out"
    _make_images(src, 1)
    out.mkdir()
    target = out / "img_00.json"
    target.write_bytes(b'{"manual": true}')

    def fail_save(data, stream, **kwargs):
        stream.write('{"partial":')
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", fail_save)
    summary = BatchAnnotator().start(_config(ai_config, src, out, False))
    assert summary["failed"] == 1
    assert "AI-E008" in summary["failed_files"][0]["error"]
    assert target.read_bytes() == b'{"manual": true}'
    assert list(out.iterdir()) == [target]


def test_batch_output_directory_is_not_a_skipped_label(tmp_path, ai_config):
    src, out = tmp_path / "imgs", tmp_path / "out"
    _make_images(src, 1)
    target = out / "img_00.json"
    target.mkdir(parents=True)
    summary = BatchAnnotator().start(_config(ai_config, src, out))
    assert summary["failed"] == 1 and summary["skipped"] == 0
    assert "AI-E008" in summary["failed_files"][0]["error"]
    assert target.is_dir()


def test_batch_skip_protects_concurrent_save(tmp_path, ai_config, monkeypatch):
    src, out = tmp_path / "imgs", tmp_path / "out"
    _make_images(src, 1)
    target = out / "img_00.json"
    save = LabelFile.save

    def save_after_manual_edit(self, **kwargs):
        target.write_bytes(b'{"manual": true}')
        return save(self, **kwargs)

    monkeypatch.setattr(LabelFile, "save", save_after_manual_edit)
    summary = BatchAnnotator().start(_config(ai_config, src, out))
    assert summary["skipped"] == 1 and summary["success"] == 0
    assert target.read_bytes() == b'{"manual": true}'
    assert list(out.iterdir()) == [target]


def test_batch_matches_rotated_photo_on_reload(tmp_path, ai_config, monkeypatch):
    from labelme.cli.json_to_dataset import main

    src, out = tmp_path / "照片", tmp_path / "out"
    src.mkdir()
    exif = Image.Exif()
    exif[274] = 6  # Display rotated 90 degrees clockwise.
    Image.new("RGB", (96, 64)).save(src / "示例.jpg", exif=exif)
    config = _config(ai_config, src, out)
    config["default_label"] = "样本"
    summary = BatchAnnotator().start(config)
    assert summary["success"] == 1
    target = out / "示例.json"
    data = json.loads(target.read_text(encoding="utf-8"))
    assert (data["imageWidth"], data["imageHeight"]) == (64, 96)
    assert data["imagePath"] == osp.relpath(src / "示例.jpg", out)
    assert LabelFile(str(target)).shapes
    export = tmp_path / "导出"
    monkeypatch.setattr("sys.argv", ["labelme_json_to_dataset", str(target), "-o", str(export)])
    main()
    for name in ("img.png", "label.png", "label_viz.png"):
        with Image.open(export / name) as image:
            assert image.size == (64, 96)
    assert (export / "label_names.txt").read_text(encoding="utf-8").splitlines() == [
        "_background_", "样本"
    ]


def test_batch_cross_drive_image_path(tmp_path, ai_config, monkeypatch):
    src, out = tmp_path / "imgs", tmp_path / "out"
    _make_images(src, 1)
    image = str(src / "img_00.png")
    relpath = osp.relpath

    def cross_drive(path, start=osp.curdir):
        if path == image:
            raise ValueError("different drives")
        return relpath(path, start)

    monkeypatch.setattr(osp, "relpath", cross_drive)
    summary = BatchAnnotator().start(_config(ai_config, src, out))
    assert summary["success"] == 1
    assert LabelFile(str(out / "img_00.json")).imagePath == image


def test_batch_single_failure_does_not_stop_others(tmp_path, ai_config):
    input_dir = tmp_path / "imgs"
    output_dir = tmp_path / "out"
    _make_images(str(input_dir), 2)
    (input_dir / "bad.jpg").write_bytes(b"this is not an image")
    annotator = BatchAnnotator()
    summary = annotator.start(
        _config(ai_config, str(input_dir), str(output_dir))
    )
    assert summary["total"] == 3
    assert summary["success"] == 2
    assert summary["failed"] == 1
    assert len(summary["failed_files"]) == 1
    assert osp.basename(summary["failed_files"][0]["file"]) == "bad.jpg"
    assert osp.isfile(str(output_dir / "img_00.json"))
    assert osp.isfile(str(output_dir / "img_01.json"))


def test_batch_cancel_stops_after_current_image(tmp_path, ai_config):
    input_dir = str(tmp_path / "imgs")
    output_dir = str(tmp_path / "out")
    _make_images(input_dir, 5)
    annotator = BatchAnnotator()
    seen = []

    def on_progress(done, total, name):
        seen.append((done, total, name))
        annotator.cancel()

    annotator.progress.connect(on_progress)
    summary = annotator.start(
        _config(ai_config, input_dir, output_dir, skip_existing=True)
    )
    assert summary["cancelled"] is True
    assert summary["success"] == 1
    assert len(seen) == 1
    assert len([n for n in os.listdir(output_dir) if n.endswith(".json")]) == 1


def test_batch_cancel_before_worker_start(tmp_path, ai_config):
    src, out = tmp_path / "imgs", tmp_path / "out"
    _make_images(src, 1)
    annotator = BatchAnnotator()
    annotator.configure(_config(ai_config, src, out))
    annotator.cancel()
    summary = annotator.start()
    assert summary["cancelled"] and summary["success"] == 0
    assert not (out / "img_00.json").exists()
    assert annotator.start()["success"] == 1


def test_batch_missing_auto_prompt_fails_with_e009(tmp_path, ai_config):
    input_dir = str(tmp_path / "imgs")
    output_dir = str(tmp_path / "out")
    _make_images(input_dir, 1)
    spec = replace(
        ModelManager(ai_config["ai"]["model_dir"]).list_models()[0],
        auto_prompt=None,
    )
    annotator = BatchAnnotator()
    failures = []
    annotator.failed.connect(failures.append)
    result = annotator.start(
        _config(ai_config, input_dir, output_dir, model_spec=spec)
    )
    assert result is None
    assert failures and "AI-E009" in failures[0]


def test_label_file_roundtrip_preserves_ai_metadata(tmp_path):
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    img_path = tmp_path / "sample.png"
    Image.fromarray(image).save(img_path)
    json_path = tmp_path / "sample.json"
    shape_flat = {
        "label": "cat",
        "points": [[1.0, 2.0], [10.0, 2.0], [10.0, 12.0]],
        "group_id": None,
        "shape_type": "polygon",
        "flags": {},
        "description": "",
        "ai_model": "tiny_demo",
        "ai_score": 0.93,
        "ai_elapsed_ms": 12.5,
        "ai_prompt": {"kind": "point", "points": [[5, 5, 1]]},
        "ai_generated": True,
    }
    LabelFile().save(
        filename=str(json_path),
        shapes=[shape_flat],
        imagePath="sample.png",
        imageHeight=24,
        imageWidth=32,
        imageData=None,
        otherData={},
        flags={},
    )
    lf = LabelFile(str(json_path))
    assert len(lf.shapes) == 1
    other = lf.shapes[0]["other_data"]
    assert other["ai_model"] == "tiny_demo"
    assert other["ai_score"] == 0.93
    assert other["ai_prompt"] == {"kind": "point", "points": [[5, 5, 1]]}
    assert other["ai_generated"] is True
    # Re-save the way MainWindow.saveLabels does: copy other_data then set
    # standard fields; top-level keys stay the original seven.
    s = lf.shapes[0]
    flat = dict(s["other_data"])
    flat.update(
        label=s["label"],
        points=s["points"],
        group_id=s["group_id"],
        description=s["description"],
        shape_type=s["shape_type"],
        flags=s["flags"],
    )
    json_path2 = tmp_path / "sample2.json"
    LabelFile().save(
        filename=str(json_path2),
        shapes=[flat],
        imagePath="sample.png",
        imageHeight=24,
        imageWidth=32,
        imageData=None,
        otherData=lf.otherData,
        flags=lf.flags,
    )
    lf2 = LabelFile(str(json_path2))
    assert lf2.shapes[0]["other_data"] == other
    with open(json_path2, encoding="utf-8") as f:
        raw = json.load(f)
    assert set(raw.keys()) == {
        "version",
        "flags",
        "shapes",
        "imagePath",
        "imageData",
        "imageHeight",
        "imageWidth",
    }

"""From the source root: python -m scripts.benchmark_ai (CPU, local files only)."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from labelme.ai import BatchAnnotator, ModelManager, OnnxPredictor, Prompt
from labelme.label_file import LabelFile


def benchmark():
    models = Path(__file__).resolve().parents[1] / "examples" / "ai_models"
    spec = ModelManager(models).get_model("tiny_demo")
    image = np.random.default_rng(20261231).integers(
        0, 256, size=(1024, 1024, 3), dtype=np.uint8
    )
    prompt = Prompt(points=[(512, 512, 1)])
    start = perf_counter()
    predictor = OnnxPredictor(spec, device="cpu")
    load = perf_counter() - start
    first = predictor.predict(image, prompt)
    assert first.mask[512, 512]
    samples = [predictor.predict(image, prompt).elapsed_ms for _ in range(5)]
    assert predictor.encode_calls == 1 and predictor.cache_hits == 5
    predictor.close()

    with TemporaryDirectory() as td:
        root = Path(td)
        for i in range(20):
            Image.new("RGB", (160, 128), (i * 10,) * 3).save(root / f"{i:02}.jpg")
        worker = BatchAnnotator()
        progress = []
        worker.progress.connect(lambda done, total, name: progress.append((done, total)))
        start = perf_counter()
        summary = worker.run_batch({"input_dir": td, "model_spec": spec})
        elapsed = perf_counter() - start
        assert progress == [(i, 20) for i in range(1, 21)]
        assert summary["success"] == 20 and not summary["failed"]
        for i in range(20):
            record = LabelFile(str(root / f"{i:02}.json"))
            assert record.shapes and record.imagePath == f"{i:02}.jpg"
    return {
        "model": spec.name, "input_size": spec.input_size,
        "load_s": round(load, 4), "first_ms": first.elapsed_ms,
        "cached_ms": samples, "mean_ms": round(sum(samples) / len(samples), 2),
        "batch_s": round(elapsed, 3), "loaded_annotations": 20,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))

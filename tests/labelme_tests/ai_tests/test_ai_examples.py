from pathlib import Path

import numpy as np
from PIL import Image

from labelme.ai import MaskConverter, ModelManager, OnnxPredictor, Prompt


def test_background_click_removes_similar_color_and_keeps_target():
    root = Path(__file__).resolve().parents[3] / "examples" / "ai_models"
    model = ModelManager(root).get_model("color_demo")
    predictor = OnnxPredictor(model)
    with Image.open(root / "color_demo" / "sample.png") as sample:
        image = np.array(sample)
    foreground = (128, 192, 1)
    clicks = [foreground, (384, 192, -1)]
    before = predictor.predict(image, Prompt(points=[foreground])).mask
    after = predictor.predict(image, Prompt(points=clicks)).mask
    assert before[192, 128] and before[192, 384] and not before[0, 0]
    assert after[192, 128] and not after[:, 256:].any()
    # Resizing blends boundary pixels; measure overlap with the intended disk
    # rather than requiring every anti-aliased edge pixel to stay unchanged.
    y, x = np.indices(before.shape)
    target = (x - 128) ** 2 + (y - 192) ** 2 <= 84 ** 2
    iou = [(mask & target).sum() / (mask | target).sum() for mask in (before, after)]
    print("color_demo: IoU before=%.4f after=%.4f" % tuple(iou))
    assert iou[0] < 0.5 and iou[1] > 0.90
    assert predictor.encode_calls == 1 and predictor.cache_hits == 1
    poly, = MaskConverter().mask_to_polygons(after)
    assert np.max(poly[:, 0]) < 220
    # A location-only demo would fail this check with identical prompts.
    image[130:250, 320:450] = image[192, 128]
    assert not predictor.predict(image, Prompt(points=clicks)).mask.any()

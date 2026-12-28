import io
import os.path as osp
import shutil

import numpy as np
import pytest
from PIL import Image

from labelme.ai.controller import AiController  # noqa: F401
from labelme.config import get_default_config
from labelme.widgets import Canvas
from qtpy import QtCore


REPO_ROOT = osp.abspath(
    osp.join(osp.dirname(__file__), "..", "..", "..")
)
DEMO_MODEL_DIR = osp.join(
    REPO_ROOT, "examples", "ai_models", "tiny_demo"
)


@pytest.fixture
def ai_model_dir(tmp_path):
    models_root = tmp_path / "models"
    target = models_root / "tiny_demo"
    shutil.copytree(DEMO_MODEL_DIR, target)
    return str(models_root)


@pytest.fixture
def ai_config(ai_model_dir):
    config = get_default_config()
    config["auto_save"] = False
    config["store_data"] = False
    config["ai"]["enabled"] = True
    config["ai"]["model_dir"] = ai_model_dir
    config["ai"]["default_model"] = None
    config["ai"]["device"] = "cpu"
    config["ai"]["threshold"] = 0.5
    config["ai"]["polygon_epsilon"] = 1.5
    config["ai"]["min_polygon_area"] = 16
    config["ai"]["default_label"] = "object"
    config["ai"]["keep_existing"] = True
    return config


@pytest.fixture
def rgb_array():
    h, w = 200, 300
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 120
    return arr


def array_to_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class FakeWindow(QtCore.QObject):
    def __init__(self, config, rgb_array):
        super(FakeWindow, self).__init__()
        self._config = config
        self.canvas = Canvas(
            epsilon=10.0,
            double_click="close",
            num_backups=10,
            crosshair={},
        )
        self.image = None
        self.imagePath = "fake.png"
        self.imageData = array_to_png_bytes(rgb_array)
        self.accepted = []

    def onAiAccepted(self, shapes):
        self.accepted.extend(shapes)


@pytest.fixture
def fake_window(ai_config, rgb_array):
    window = FakeWindow(ai_config, rgb_array)
    yield window
    window.canvas.deleteLater()

import copy
import os
import os.path as osp
import threading

import numpy as np
from PIL import Image
from qtpy import QtCore

from labelme.label_file import LabelFile
from labelme.label_file import LabelFileError
from labelme.logger import logger

from .converter import MaskConverter
from .models import AiAutoPromptError
from .models import AiError
from .predictor import OnnxPredictor


IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


def scan_images(input_dir):
    if not osp.isdir(input_dir):
        raise AiError("输入目录不存在: {}".format(input_dir), code="AI-E007")
    names = []
    for name in os.listdir(input_dir):
        path = osp.join(input_dir, name)
        if osp.isfile(path) and name.lower().endswith(IMAGE_EXTENSIONS):
            names.append(name)
    names.sort()
    return [osp.join(input_dir, name) for name in names]


class BatchAnnotator(QtCore.QObject):
    progress = QtCore.Signal(int, int, str)
    finished = QtCore.Signal(dict)
    failed = QtCore.Signal(str)

    def __init__(self, parent=None):
        super(BatchAnnotator, self).__init__(parent)
        self._cancel_event = threading.Event()
        self._config = None

    def configure(self, config):
        self._config = dict(config)

    def cancel(self):
        self._cancel_event.set()

    @QtCore.Slot()
    def start(self, config=None):
        if config is not None:
            self.configure(config)
        self._cancel_event.clear()
        try:
            summary = self.run_batch(self._config)
        except Exception as exc:
            if isinstance(exc, AiError):
                message = str(exc)
            else:
                message = "AI-E007: {}".format(exc)
            self.failed.emit(message)
            return None
        self.finished.emit(summary)
        return summary

    def run_batch(self, config):
        if not config:
            raise AiError("批量任务缺少配置", code="AI-E007")
        input_dir = config.get("input_dir")
        output_dir = config.get("output_dir") or input_dir
        spec = config.get("model_spec")
        if spec is None:
            raise AiError("批量任务缺少模型", code="AI-E009")
        if not spec.auto_prompt:
            raise AiAutoPromptError(
                "AI-E009: 模型未声明 auto_prompt，请在交互模式下使用或更换支持自动提示的模型"
            )
        if not osp.isdir(input_dir):
            raise AiError(
                "批量输入目录不存在: {}".format(input_dir), code="AI-E007"
            )
        os.makedirs(output_dir, exist_ok=True)
        images = scan_images(input_dir)
        predictor = OnnxPredictor(
            spec,
            device=config.get("device", "cpu"),
            threshold=config.get("threshold", spec.threshold),
        )
        converter = MaskConverter(
            threshold=config.get("threshold", spec.threshold),
            epsilon=config.get("epsilon", 1.5),
            min_area=config.get("min_area", 16),
        )
        skip_existing = bool(config.get("skip_existing", True))
        default_label = str(config.get("default_label") or "object")
        summary = {
            "total": len(images),
            "success": 0,
            "skipped": 0,
            "failed": 0,
            "failed_files": [],
            "cancelled": False,
            "output_dir": output_dir,
        }
        done = 0
        for image_path in images:
            if self._cancel_event.is_set():
                summary["cancelled"] = True
                break
            basename = osp.basename(image_path)
            stem = osp.splitext(basename)[0]
            json_path = osp.join(output_dir, stem + ".json")
            if skip_existing and osp.exists(json_path):
                summary["skipped"] += 1
                done += 1
                self.progress.emit(done, len(images), basename)
                continue
            try:
                with Image.open(image_path) as img:
                    arr = np.asarray(img.convert("RGB"))
                result = predictor.predict_auto(arr)
                polygons = converter.mask_to_polygons(
                    result.mask,
                    width=arr.shape[1],
                    height=arr.shape[0],
                )
                if not polygons:
                    raise AiError(
                        "AI-E006: 未检测到有效区域", code="AI-E006"
                    )
                prompt = result.prompt
                metadata = {
                    "ai_model": str(result.model_name),
                    "ai_score": (
                        None
                        if result.score is None
                        else float(result.score)
                    ),
                    "ai_elapsed_ms": round(float(result.elapsed_ms), 2),
                    "ai_prompt": prompt.to_metadata(),
                    "ai_generated": True,
                }
                shapes = []
                for polygon in polygons:
                    shape = {
                        "label": default_label,
                        "points": [
                            [float(x), float(y)] for x, y in polygon
                        ],
                        "group_id": None,
                        "shape_type": "polygon",
                        "flags": {},
                        "description": "",
                    }
                    shape.update(copy.deepcopy(metadata))
                    shapes.append(shape)
                try:
                    LabelFile().save(
                        filename=json_path,
                        shapes=shapes,
                        imagePath=osp.relpath(
                            image_path, osp.dirname(json_path)
                        ),
                        imageHeight=arr.shape[0],
                        imageWidth=arr.shape[1],
                        imageData=None,
                        otherData={},
                        flags={},
                    )
                except LabelFileError as exc:
                    raise AiError(
                        "AI-E008: 标注文件保存失败: {}".format(exc),
                        code="AI-E008",
                    ) from exc
                summary["success"] += 1
            except Exception as exc:
                summary["failed"] += 1
                if isinstance(exc, AiError):
                    message = str(exc)
                else:
                    message = "AI-E007: {}".format(exc)
                summary["failed_files"].append(
                    {"file": image_path, "error": message}
                )
                logger.warning(
                    "Batch annotation failed for %s: %s",
                    image_path,
                    message,
                )
            done += 1
            self.progress.emit(done, len(images), basename)
        return summary

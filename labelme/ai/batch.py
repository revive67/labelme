import copy
import os
import os.path as osp
import threading
from collections import Counter

import numpy as np
from PIL import Image
from qtpy import QtCore

from labelme.label_file import LabelFile
from labelme.label_file import LabelFileError
from labelme.logger import logger
from labelme.utils import apply_exif_orientation

from .converter import MaskConverter
from .models import AiAutoPromptError
from .models import AiError
from .models import AiSaveError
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
    if not input_dir or not osp.isdir(input_dir):
        raise AiError("输入目录不存在: {}".format(input_dir), code="AI-E007")
    names = []
    for name in os.listdir(input_dir):
        path = osp.join(input_dir, name)
        if osp.isfile(path) and name.lower().endswith(IMAGE_EXTENSIONS):
            names.append(name)
    names.sort()
    return [osp.join(input_dir, name) for name in names]


def _save_annotation(json_path, image_path, shapes, image_shape, skip_existing):
    directory = osp.dirname(json_path)
    try:
        reference = osp.relpath(image_path, directory)
    except ValueError:  # Windows paths on different drives.
        reference = osp.abspath(image_path)

    return LabelFile().save(
        filename=json_path,
        shapes=shapes,
        imagePath=reference,
        imageHeight=image_shape[0],
        imageWidth=image_shape[1],
        skip_existing=skip_existing,
    )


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
        self._cancel_event.clear()

    def cancel(self):
        self._cancel_event.set()

    @QtCore.Slot()
    def start(self, config=None):
        if config is not None:
            self.configure(config)
        try:
            summary = self.run_batch(self._config)
        except Exception as exc:
            if isinstance(exc, AiError):
                message = str(exc)
            else:
                message = "AI-E007: {}".format(exc)
            self.failed.emit(message)
            return None
        finally:
            self._cancel_event.clear()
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
        images = scan_images(input_dir)
        summary = {
            "total": len(images),
            "success": 0,
            "skipped": 0,
            "failed": 0,
            "failed_files": [],
            "cancelled": self._cancel_event.is_set(),
            "output_dir": output_dir,
        }
        if summary["cancelled"]:
            return summary
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError as exc:
            raise AiSaveError("无法创建输出目录: {}".format(exc)) from exc
        json_paths = [
            osp.join(output_dir, osp.splitext(osp.basename(path))[0] + ".json")
            for path in images
        ]
        counts = Counter(map(osp.normcase, json_paths))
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
        for done, (image_path, json_path) in enumerate(
            zip(images, json_paths), 1
        ):
            if self._cancel_event.is_set():
                summary["cancelled"] = True
                break
            basename = osp.basename(image_path)
            try:
                if counts[osp.normcase(json_path)] > 1:
                    raise AiSaveError(
                        "多张图片对应同一标注文件，请先重命名图片: {}".format(
                            json_path
                        )
                    )
                if osp.lexists(json_path):
                    if not osp.isfile(json_path):
                        raise AiSaveError(
                            "输出路径不是文件: {}".format(json_path)
                        )
                    if skip_existing:
                        summary["skipped"] += 1
                        continue
                with Image.open(image_path) as img:
                    arr = np.asarray(apply_exif_orientation(img).convert("RGB"))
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
                    saved = _save_annotation(
                        json_path, image_path, shapes, arr.shape, skip_existing
                    )
                except (LabelFileError, OSError) as exc:
                    raise AiSaveError(
                        "标注文件保存失败: {}".format(exc)
                    ) from exc
                summary["success" if saved else "skipped"] += 1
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
            finally:
                self.progress.emit(done, len(images), basename)
        return summary

import copy
import hashlib
import os.path as osp

import numpy as np
from qtpy import QtCore
from qtpy import QtGui

from labelme import utils
from labelme.logger import logger
from labelme.shape import Shape

from .converter import MaskConverter
from .model_manager import ModelManager
from .models import AiDependencyError
from .models import AiError
from .models import AiInputError
from .models import AiState
from .models import Prompt
from .worker import AiWorker


DEFAULT_AI_CONFIG = {
    "enabled": True,
    "model_dir": "~/.labelme/models",
    "default_model": None,
    "device": "cpu",
    "threshold": 0.5,
    "polygon_epsilon": 1.5,
    "min_polygon_area": 16,
    "default_label": "object",
    "keep_existing": True,
}


class AiController(QtCore.QObject):
    stateChanged = QtCore.Signal(str)
    previewReady = QtCore.Signal(object)
    previewCleared = QtCore.Signal()
    errorOccurred = QtCore.Signal(str)
    modeChanged = QtCore.Signal(bool)
    modelChanged = QtCore.Signal(str)
    modelsChanged = QtCore.Signal(object)
    promptUpdated = QtCore.Signal(object)
    shapesAccepted = QtCore.Signal(object)
    busyChanged = QtCore.Signal(bool)
    requestReady = QtCore.Signal(object)

    def __init__(
        self,
        window,
        config=None,
        model_manager=None,
        converter=None,
        parent=None,
    ):
        super(AiController, self).__init__(parent)
        self.window = window
        if config is None:
            config = getattr(window, "_config", {}) or {}
        user_ai = {}
        if isinstance(config, dict):
            user_ai = config.get("ai") or {}
        self._ai_cfg = dict(DEFAULT_AI_CONFIG)
        if isinstance(user_ai, dict):
            self._ai_cfg.update(user_ai)
        self._mode_on = False
        self._state = AiState.IDLE
        self._current_model = None
        self._points = []
        self._box = None
        self._preview = None
        self._request_id = 0
        self._request_image_shape = None
        self._prompt_mode = "foreground"
        self._worker = None
        self._thread = None
        self._image_cache_key = None
        self._image_cache = None
        if model_manager is None:
            model_dir = self._ai_cfg.get("model_dir") or "~/.labelme/models"
            model_dir = osp.abspath(osp.expanduser(str(model_dir)))
            model_manager = ModelManager(model_dir)
        self.model_manager = model_manager
        if converter is None:
            converter = MaskConverter(
                threshold=self._ai_cfg.get("threshold", 0.5),
                epsilon=self._ai_cfg.get("polygon_epsilon", 1.5),
                min_area=self._ai_cfg.get("min_polygon_area", 16),
            )
        self.converter = converter
        self.canvas = getattr(window, "canvas", None)
        self.requestReady.connect(self._dispatch_request)
        if self.canvas is not None:
            if hasattr(self.canvas, "aiPromptRequested"):
                self.canvas.aiPromptRequested.connect(
                    self._on_canvas_prompt
                )
            if hasattr(self.canvas, "aiPreviewAction"):
                self.canvas.aiPreviewAction.connect(
                    self._on_canvas_action
                )
        self.set_prompt_mode("foreground")

    @property
    def state(self):
        return self._state

    @property
    def mode_on(self):
        return self._mode_on

    @property
    def current_model(self):
        return self._current_model

    @property
    def preview(self):
        return self._preview

    @property
    def prompts(self):
        return {"points": list(self._points), "box": self._box}

    def models(self):
        return self.model_manager.list_models()

    def _set_state(self, state):
        if self._state == state:
            return
        self._state = state
        self.stateChanged.emit(state.value)

    def _emit_error(self, message):
        logger.warning("AI assistant error: %s", message)
        self.errorOccurred.emit(str(message))

    def _sync_overlay(self, mask=None):
        if self.canvas is None or not hasattr(self.canvas, "setAiPreview"):
            return
        self.canvas.setAiPreview(mask, list(self._points), self._box)

    def _ensure_worker(self):
        if self._worker is not None:
            return
        self._thread = QtCore.QThread()
        self._worker = AiWorker()
        self._worker.moveToThread(self._thread)
        self._thread.finished.connect(self._worker.deleteLater)
        self._worker.resultReady.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.progress.connect(self._on_progress)
        self._thread.start()

    def _dispatch_request(self, request):
        if self._worker is None or not self._awaiting_result(request["request_id"]):
            return
        self._worker.submit(request)

    def _on_progress(self, done, total, text):
        if self.canvas is not None:
            self.canvas.update()

    def refresh_models(self):
        models = self.model_manager.list_models()
        self.modelsChanged.emit(models)
        return models

    def toggle_mode(self, on):
        on = bool(on)
        if on:
            if not self._ai_cfg.get("enabled", True):
                self._emit_error(
                    "AI-E001: AI 辅助标注已在配置中禁用（ai.enabled=false）"
                )
                self._turn_off()
                return False
            try:
                models = self.model_manager.list_models()
            except Exception as exc:
                self._emit_error(
                    "AI-E001: 读取模型目录失败: {}".format(exc)
                )
                self._turn_off()
                return False
            if not models:
                self.modelsChanged.emit(models)
                details = ""
                if self.model_manager.invalid_models:
                    details = "；无效模型：" + "；".join(
                        "{}（{}）".format(
                            m["path"], "; ".join(m["errors"])
                        )
                        for m in self.model_manager.invalid_models[:3]
                    )
                self._emit_error(
                    "AI-E001: 未找到可用模型。请将符合规范的模型目录放入：{}{}".format(
                        self.model_manager.model_dir, details
                    )
                )
                self._turn_off()
                return False
            default_name = self._ai_cfg.get("default_model")
            chosen = None
            if self._current_model is not None:
                chosen = next(
                    (
                        m
                        for m in models
                        if m.name == self._current_model.name
                    ),
                    None,
                )
            if chosen is None and default_name:
                chosen = next(
                    (m for m in models if m.name == default_name), None
                )
                if chosen is None:
                    self.modelsChanged.emit(models)
                    self._emit_error(
                        "AI-E002: 配置中的默认模型不存在: {}".format(
                            default_name
                        )
                    )
                    self._turn_off()
                    return False
            if chosen is None:
                chosen = models[0]
            self._current_model = chosen
            self.modelsChanged.emit(models)
            try:
                self._ensure_worker()
            except Exception as exc:
                self._emit_error(
                    "AI-E004: 无法启动推理线程: {}".format(exc)
                )
                self._turn_off()
                return False
            self._mode_on = True
            self._points = []
            self._box = None
            self._preview = None
            self._request_id += 1
            if self.canvas is not None and hasattr(
                self.canvas, "setAiMode"
            ):
                self.canvas.setAiMode(True)
            self._sync_overlay()
            self.modelChanged.emit(chosen.name)
            self.modeChanged.emit(True)
            self._state = AiState.PROMPTING
            self.stateChanged.emit(AiState.PROMPTING.value)
            self.previewCleared.emit()
            self.promptUpdated.emit(self.prompts)
            self.busyChanged.emit(False)
            return True
        self._turn_off()
        return True

    def _turn_off(self):
        was_on = self._mode_on
        self._mode_on = False
        self._request_id += 1
        self._points = []
        self._box = None
        self._preview = None
        if self._worker is not None:
            self._worker.cancel()
            self._worker.clear_cache()
        if self.canvas is not None:
            if hasattr(self.canvas, "setAiPreview"):
                self.canvas.setAiPreview(None, [], None)
            if hasattr(self.canvas, "setAiMode"):
                self.canvas.setAiMode(False)
        if was_on:
            self.modeChanged.emit(False)
        self.previewCleared.emit()
        self.promptUpdated.emit(self.prompts)
        self.busyChanged.emit(False)
        self._state = AiState.IDLE
        self.stateChanged.emit(AiState.IDLE.value)

    def set_model(self, name):
        try:
            models = self.model_manager.list_models()
        except Exception as exc:
            self._emit_error("AI-E001: 读取模型目录失败: {}".format(exc))
            return False
        spec = next((m for m in models if m.name == name), None)
        if spec is None:
            self.modelsChanged.emit(models)
            self._emit_error("AI-E002: 模型不存在或无效: {}".format(name))
            return False
        changed = self._current_model != spec
        self._current_model = spec
        if changed and self._mode_on:
            self.reset_session()
        self.modelsChanged.emit(models)
        if changed:
            self.modelChanged.emit(spec.name)
        return True

    def set_prompt_mode(self, mode):
        if mode not in ("foreground", "background", "box"):
            raise ValueError("Unsupported AI prompt mode: {}".format(mode))
        self._prompt_mode = mode
        if self.canvas is not None and hasattr(
            self.canvas, "setAiPromptMode"
        ):
            self.canvas.setAiPromptMode(mode)

    def _get_image_rgb(self):
        test_image = getattr(self.window, "_ai_test_image_rgb", None)
        if test_image is not None:
            return np.asarray(test_image)
        image_data = getattr(self.window, "imageData", None)
        image_path = getattr(self.window, "imagePath", None)
        key = None
        if image_data:
            key = (
                image_path,
                "bytes",
                hashlib.blake2b(image_data, digest_size=12).digest(),
            )
        elif image_path:
            key = (image_path, "path", osp.getmtime(image_path) if osp.exists(image_path) else None)
        if key is not None and key == self._image_cache_key and self._image_cache is not None:
            return self._image_cache
        if image_data:
            try:
                pil = utils.img_data_to_pil(image_data).convert("RGB")
                arr = np.asarray(pil)
            except Exception as exc:
                raise AiInputError(
                    "AI-E004: 无法解码当前图像: {}".format(exc)
                ) from exc
        elif image_path and osp.isfile(image_path):
            try:
                from PIL import Image

                arr = np.asarray(Image.open(image_path).convert("RGB"))
            except Exception as exc:
                raise AiInputError(
                    "AI-E004: 无法读取当前图像: {}".format(exc)
                ) from exc
        else:
            qimage = getattr(self.window, "image", None)
            if qimage is None or not hasattr(qimage, "isNull") or qimage.isNull():
                raise AiInputError("请先打开一张图片", code="AI-E005")
            rgb = qimage.convertToFormat(QtGui.QImage.Format_RGB888)
            w, h = rgb.width(), rgb.height()
            ptr = rgb.bits()
            ptr.setsize(h * rgb.bytesPerLine())
            buf = np.frombuffer(ptr, dtype=np.uint8).reshape(
                h, rgb.bytesPerLine()
            )[:, : w * 3].reshape(h, w, 3).copy()
            arr = buf
        self._image_cache_key = key
        self._image_cache = np.ascontiguousarray(arr)
        return self._image_cache

    def _can_prompt(self, kind):
        if not self._mode_on:
            self._emit_error("AI-E005: 请先开启 AI 标注模式")
            return False
        if self._current_model is None:
            self._emit_error("AI-E001: 未选择可用模型")
            return False
        if kind not in self._current_model.prompt_types:
            self._emit_error("AI-E005: 当前模型不支持 {} 提示".format(kind))
            return False
        return True

    def add_point_prompt(self, x, y, label=1):
        if not self._can_prompt("point"):
            return False
        try:
            x = float(x)
            y = float(y)
            label = float(label)
        except (TypeError, ValueError, OverflowError):
            self._emit_error("AI-E005: 无效的提示坐标或标签")
            return False
        if label not in (1, -1):
            self._emit_error("AI-E005: 点提示标签必须为 1 或 -1")
            return False
        if not (np.isfinite(x) and np.isfinite(y)):
            self._emit_error("AI-E005: 提示坐标必须是有限数值")
            return False
        try:
            image = self._get_image_rgb()
        except AiError as exc:
            self._emit_error(str(exc))
            return False
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            self._emit_error("AI-E005: 请点击图像范围内的区域")
            return False
        self._points.append((x, y, int(label)))
        return self._submit(image)

    def set_box_prompt(self, box):
        if not self._can_prompt("box"):
            return False
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except (TypeError, ValueError, OverflowError):
            self._emit_error("AI-E005: 无效的矩形框提示")
            return False
        if not all(np.isfinite([x1, y1, x2, y2])):
            self._emit_error("AI-E005: 框坐标必须是有限数值")
            return False
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        try:
            image = self._get_image_rgb()
        except AiError as exc:
            self._emit_error(str(exc))
            return False
        h, w = image.shape[:2]
        x1 = float(np.clip(x1, 0.0, max(0.0, w - 1.0)))
        x2 = float(np.clip(x2, 0.0, max(0.0, w - 1.0)))
        y1 = float(np.clip(y1, 0.0, max(0.0, h - 1.0)))
        y2 = float(np.clip(y2, 0.0, max(0.0, h - 1.0)))
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            self._emit_error("AI-E005: 矩形框太小或位于图像外")
            return False
        self._box = (x1, y1, x2, y2)
        return self._submit(image)

    def _submit(self, image):
        self._request_id += 1
        request_id = self._request_id
        self._request_image_shape = image.shape[:2]
        prompt = Prompt(points=list(self._points), box=self._box)
        had_preview = self._preview is not None
        self._preview = None
        self._sync_overlay()
        if had_preview:
            self.previewCleared.emit()
        self.promptUpdated.emit(self.prompts)
        if request_id != self._request_id:
            return False
        request = {
            "request_id": request_id,
            "image": image,
            "prompt": prompt,
            "model_spec": self._current_model,
            "device": self._ai_cfg.get("device", "cpu"),
            "threshold": float(self._ai_cfg.get("threshold", 0.5)),
        }
        self._set_state(AiState.INFERRING)
        if not self._awaiting_result(request_id):
            return False
        self.busyChanged.emit(True)
        self.requestReady.emit(request)
        return True

    def _on_canvas_prompt(self, data):
        if not self._mode_on or not isinstance(data, dict):
            return
        kind = data.get("kind")
        if kind == "point":
            self.add_point_prompt(
                data.get("x"), data.get("y"), data.get("label", 1)
            )
        elif kind == "box":
            self.set_box_prompt(data.get("box"))

    def _on_canvas_action(self, action):
        if action == "accept":
            self.accept_preview()
        elif action == "discard":
            self.discard_preview()
        elif action == "clear":
            self.clear_prompts()

    def _awaiting_result(self, request_id):
        return (
            self._mode_on
            and self._state == AiState.INFERRING
            and request_id == self._request_id
        )

    def _on_result(self, request_id, result):
        if not self._awaiting_result(request_id):
            return
        mask = getattr(result, "mask", None)
        if (
            getattr(mask, "shape", None) != self._request_image_shape
            or not np.any(mask)
        ):
            self.discard_preview()
            self._emit_error("AI-E006: 未检测到有效区域")
            return
        self._preview = result
        self._sync_overlay(mask)
        self._set_state(AiState.PREVIEW)
        self.busyChanged.emit(False)
        self.previewReady.emit(result)

    def _on_failed(self, request_id, message):
        if not self._awaiting_result(request_id):
            return
        self._fallback_to_manual(message)

    def _fallback_to_manual(self, message):
        self._set_state(AiState.ERROR)
        self._turn_off()
        self._emit_error(message)

    def accept_preview(self):
        if not self._mode_on or self._preview is None:
            return []
        result = self._preview
        mask = result.mask
        h, w = mask.shape[:2]
        try:
            polygons = self.converter.mask_to_polygons(
                mask, width=w, height=h
            )
        except AiDependencyError as exc:
            self._fallback_to_manual(str(exc))
            return []
        except AiError as exc:
            self.discard_preview()
            self._emit_error(str(exc))
            return []
        except Exception as exc:
            self.discard_preview()
            self._emit_error("AI-E006: 掩膜转换失败: {}".format(exc))
            return []
        if not polygons:
            self.discard_preview()
            self._emit_error("AI-E006: 未检测到有效多边形")
            return []
        prompt = result.prompt or Prompt(
            points=list(self._points), box=self._box
        )
        metadata = {
            "ai_model": str(result.model_name),
            "ai_score": (
                None if result.score is None else float(result.score)
            ),
            "ai_elapsed_ms": round(float(result.elapsed_ms), 2),
            "ai_prompt": prompt.to_metadata(),
            "ai_generated": True,
        }
        label = str(self._ai_cfg.get("default_label") or "object")
        shapes = []
        for polygon in polygons:
            shape = Shape(
                label=label,
                shape_type="polygon",
                flags={},
                description="",
            )
            for x, y in polygon:
                shape.addPoint(QtCore.QPointF(float(x), float(y)))
            shape.close()
            shape.other_data = copy.deepcopy(metadata)
            shapes.append(shape)
        self.clear_prompts()
        accepted_cb = getattr(self.window, "onAiAccepted", None)
        if callable(accepted_cb):
            accepted_cb(shapes)
        self.shapesAccepted.emit(shapes)
        return shapes

    def discard_preview(self):
        if not self._mode_on:
            return
        if self._preview is None and self._state != AiState.INFERRING:
            return
        self._request_id += 1
        if self._worker is not None:
            self._worker.cancel()
        self._preview = None
        self._sync_overlay()
        self.previewCleared.emit()
        self.busyChanged.emit(False)
        self._state = AiState.PROMPTING
        self.stateChanged.emit(AiState.PROMPTING.value)

    def clear_prompts(self):
        self._request_id += 1
        if self._worker is not None:
            self._worker.cancel()
        self._points = []
        self._box = None
        self._preview = None
        if self.canvas is not None and hasattr(self.canvas, "clearAiPreview"):
            self.canvas.clearAiPreview()
        else:
            self._sync_overlay()
        self.previewCleared.emit()
        self.promptUpdated.emit(self.prompts)
        self.busyChanged.emit(False)
        self._state = AiState.PROMPTING if self._mode_on else AiState.IDLE
        self.stateChanged.emit(self._state.value)

    def reset_session(self):
        if self._worker is not None:
            self._worker.clear_cache()
        self._image_cache_key = None
        self._image_cache = None
        self.clear_prompts()

    def shutdown(self):
        self._turn_off()
        if self._thread is not None:
            # Native inference cannot be safely interrupted. Let the cancelled
            # call return before releasing the thread and its worker.
            self._thread.quit()
            self._thread.wait()
        self._thread = None
        self._worker = None

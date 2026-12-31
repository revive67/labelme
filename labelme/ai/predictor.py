import hashlib
import time

import numpy as np
from PIL import Image

from .model_manager import resolve_model_file
from .models import AiAutoPromptError
from .models import AiDependencyError
from .models import AiInferenceError
from .models import AiInputError
from .models import AiModelError
from .models import PredictionResult
from .models import Prompt


DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def _dtype_for_onnx(type_name):
    mapping = {
        "tensor(float)": np.float32,
        "tensor(double)": np.float64,
        "tensor(float16)": np.float16,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(bool)": np.bool_,
    }
    return mapping.get(str(type_name), np.float32)


class OnnxPredictor(object):
    """Run a manifest-described ONNX encoder/decoder segmentation model."""

    def __init__(self, spec, device="cpu", threshold=None):
        self.spec = spec
        self._sam = spec.type.strip().lower() == "sam_onnx"
        self.device = str(device or "cpu").lower()
        self.threshold = float(
            spec.threshold if threshold is None else threshold
        )
        self.mean = spec.mean or DEFAULT_MEAN
        self.std = spec.std or DEFAULT_STD
        self.encoder_path = resolve_model_file(spec, "encoder")
        self.decoder_path = resolve_model_file(spec, "decoder")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise AiDependencyError(
                "AI 推理需要 onnxruntime，请安装: pip install 'labelme[ai]'"
            ) from exc
        providers = ["CPUExecutionProvider"]
        if self.device == "cuda":
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers = [
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ]
        try:
            self.encoder_session = ort.InferenceSession(
                self.encoder_path, providers=providers
            )
            self.decoder_session = ort.InferenceSession(
                self.decoder_path, providers=providers
            )
        except Exception as exc:
            raise AiModelError(
                "AI-E003: 模型加载失败: {}".format(exc)
            ) from exc
        self._enc_input = self.encoder_session.get_inputs()[0]
        self._enc_outputs = [
            o.name for o in self.encoder_session.get_outputs()
        ]
        self._dec_inputs = list(self.decoder_session.get_inputs())
        point_names = ("point_coords", "point_labels", "coords", "labels")
        self._point_count = next(
            (
                inp.shape[1]
                for inp in self._dec_inputs
                if inp.name.lower() in point_names
                and inp.shape
                and len(inp.shape) >= 2
                and isinstance(inp.shape[1], int)
            ),
            None,
        )
        self._dec_outputs = [
            o.name for o in self.decoder_session.get_outputs()
        ]
        self._cache_key = None
        self._cache_transform = None
        self._cache_embedding = None
        self.encode_calls = 0
        self.decode_calls = 0
        self.cache_hits = 0

    def _validate_image(self, image_rgb):
        if isinstance(image_rgb, Image.Image):
            image_rgb = np.asarray(image_rgb.convert("RGB"))
        arr = np.asarray(image_rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise AiInputError(
                "AI-E004: 输入图像必须是 H×W×3 的 RGB 数组"
            )
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise AiInputError("AI-E004: 输入图像尺寸无效")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            if arr.size and float(arr.max()) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    def preprocess(self, image_rgb):
        image = self._validate_image(image_rgb)
        orig_h, orig_w = image.shape[:2]
        size = int(self.spec.input_size)
        scale = min(float(size) / orig_w, float(size) / orig_h)
        new_w = max(1, int(orig_w * scale + 0.5))
        new_h = max(1, int(orig_h * scale + 0.5))
        resized = np.asarray(
            Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.float32,
        )
        canvas = np.zeros((size, size, 3), dtype=np.float32)
        mean = np.asarray(self.mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(self.std, dtype=np.float32).reshape(1, 1, 3)
        # SAM pads the normalized tensor, not the source RGB image.
        if not self._sam:
            canvas[:] = -mean / std
        canvas[:new_h, :new_w] = (resized / 255.0 - mean) / std
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None, ...])
        transform = {
            "orig_h": orig_h,
            "orig_w": orig_w,
            "input_size": size,
            "new_w": new_w,
            "new_h": new_h,
            "scale_x": float(new_w) / float(orig_w),
            "scale_y": float(new_h) / float(orig_h),
            "pad_x": 0.0,
            "pad_y": 0.0,
        }
        return tensor, transform

    def _prepare(self, image_rgb):
        image = self._validate_image(image_rgb)
        digest = hashlib.blake2b(
            memoryview(image).cast("B"), digest_size=16
        ).digest()
        key = (image.shape, digest)
        if self._cache_key == key and self._cache_embedding is not None:
            self.cache_hits += 1
            return self._cache_embedding, self._cache_transform
        tensor, transform = self.preprocess(image)
        try:
            dtype = _dtype_for_onnx(self._enc_input.type)
            outputs = self.encoder_session.run(
                None, {self._enc_input.name: tensor.astype(dtype, copy=False)}
            )
        except Exception as exc:
            raise AiInferenceError(
                "AI-E004: 图像编码失败: {}".format(exc)
            ) from exc
        self.encode_calls += 1
        embedding = {
            name: np.asarray(value)
            for name, value in zip(self._enc_outputs, outputs)
        }
        self._cache_key = key
        self._cache_transform = transform
        self._cache_embedding = embedding
        return embedding, transform

    def get_embedding(self, image_rgb):
        embedding, _ = self._prepare(image_rgb)
        return embedding

    def clear_cache(self):
        self._cache_key = None
        self._cache_transform = None
        self._cache_embedding = None

    def _map_point(self, x, y, transform):
        return (
            float(x) * transform["scale_x"] + transform["pad_x"],
            float(y) * transform["scale_y"] + transform["pad_y"],
        )

    def _encode_prompt(self, prompt, transform):
        if not isinstance(prompt, Prompt) or prompt.is_empty():
            raise AiInputError("AI-E005: 提示不能为空")
        coords = []
        labels = []
        for x, y, label in prompt.points:
            mx, my = self._map_point(x, y, transform)
            coords.append([mx, my])
            # Keep Labelme's -1 in Prompt/JSON; SAM reserves -1 for padding.
            labels.append(0 if self._sam and label == -1 else int(label))
        if prompt.box is not None:
            x1, y1, x2, y2 = [float(v) for v in prompt.box]
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            mx1, my1 = self._map_point(x1, y1, transform)
            mx2, my2 = self._map_point(x2, y2, transform)
            coords.extend([[mx1, my1], [mx2, my2]])
            labels.extend([2, 3])
        if not coords:
            raise AiInputError("AI-E005: 提示不能为空")
        if self._sam:
            # Dynamic SAM exports take one not-a-point token without a box.
            # Fixed-size exports require padding to their declared capacity.
            count = self._point_count or (len(coords) + int(prompt.box is None))
            if len(coords) > count:
                raise AiInputError("AI-E005: 提示数量超过解码器输入容量")
            while len(coords) < count:
                coords.append([0.0, 0.0])
                labels.append(-1)
        point_coords = np.asarray([coords], dtype=np.float32)
        point_labels = np.asarray([labels], dtype=np.int64)
        return point_coords, point_labels

    def _mask_input_for(self, inp, dtype):
        dims = list(inp.shape) if isinstance(inp.shape, (list, tuple)) else []
        shape = []
        for idx, dim in enumerate(dims):
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            elif len(dims) == 4:
                shape.append(1 if idx < 2 else 256)
            else:
                shape.append(1)
        return np.zeros(shape or [1], dtype=dtype)

    def _box_input_for(self, inp, prompt, transform, dtype):
        if prompt.box is None:
            x1 = y1 = x2 = y2 = 0.0
        else:
            x1, y1, x2, y2 = [float(v) for v in prompt.box]
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            x1, y1 = self._map_point(x1, y1, transform)
            x2, y2 = self._map_point(x2, y2, transform)
        dims = list(inp.shape) if isinstance(inp.shape, (list, tuple)) else []
        if len(dims) == 3:
            return np.asarray(
                [[[x1, y1], [x2, y2]]], dtype=dtype
            )
        return np.asarray([[x1, y1, x2, y2]], dtype=dtype)

    def _build_decoder_feed(self, embedding, transform, prompt, orig_shape):
        coords, labels = self._encode_prompt(prompt, transform)
        emb_values = list(embedding.values())
        feed = {}
        for inp in self._dec_inputs:
            name = inp.name
            lname = name.lower()
            dtype = _dtype_for_onnx(getattr(inp, "type", "tensor(float)"))
            if name in embedding:
                arr = embedding[name]
            elif "has_mask" in lname:
                arr = np.zeros((1,), dtype=dtype)
            elif "mask" in lname and "input" in lname:
                arr = self._mask_input_for(inp, dtype)
            elif "point" in lname and ("coord" in lname or lname == "coords"):
                arr = coords
            elif lname in ("point_labels", "labels") or (
                "point" in lname and "label" in lname
            ):
                arr = labels
            elif "box" in lname:
                arr = self._box_input_for(inp, prompt, transform, dtype)
            elif "orig" in lname and ("size" in lname or "imsize" in lname):
                arr = np.asarray(
                    [orig_shape[0], orig_shape[1]], dtype=dtype
                )
            elif "image_size" in lname:
                arr = np.asarray(
                    [int(self.spec.input_size), int(self.spec.input_size)],
                    dtype=dtype,
                )
            elif "embed" in lname and emb_values:
                arr = emb_values[0]
            elif "coord" in lname and "point" not in lname:
                arr = coords
            else:
                raise AiInferenceError(
                    "AI-E004: 解码器包含暂不支持的输入: {}".format(name)
                )
            arr = np.asarray(arr)
            if arr.dtype != dtype:
                arr = arr.astype(dtype)
            feed[name] = arr
        if not feed:
            raise AiInferenceError("AI-E004: 解码器没有可用输入")
        return feed

    def _restore_mask(self, mask, orig_shape, transform):
        orig_h, orig_w = orig_shape[:2]
        if mask.shape == (orig_h, orig_w):
            return mask
        image = Image.fromarray(mask.astype(np.float32, copy=False))
        # Only square decoder grids include the encoder's right/bottom pad.
        # Upsample before cropping to avoid rounding the crop on a coarse grid.
        if transform is not None and mask.shape[0] == mask.shape[1]:
            size = transform["input_size"]
            if transform["new_w"] < size or transform["new_h"] < size:
                if image.size != (size, size):
                    image = image.resize((size, size), Image.BILINEAR)
                x, y = int(transform["pad_x"]), int(transform["pad_y"])
                image = image.crop(
                    (x, y, x + transform["new_w"], y + transform["new_h"])
                )
        if image.size != (orig_w, orig_h):
            image = image.resize((orig_w, orig_h), Image.BILINEAR)
        return np.asarray(image)

    def _postprocess(
        self, outputs, prompt, orig_shape, t0, model_name, transform=None
    ):
        if not outputs:
            raise AiInferenceError("AI-E004: 解码器没有输出")
        names = [name.lower() for name in self._dec_outputs]
        mask_indices = []
        scores = None
        for idx, (name, out) in enumerate(zip(names, outputs)):
            if "iou" in name or "score" in name:
                if scores is None:
                    scores = np.asarray(out, dtype=np.float64).reshape(-1)
            elif "mask" in name or "logit" in name or "prob" in name:
                mask_indices.append(idx)
        # A SAM export may expose both low_res_masks and final masks.
        mask_idx = min(
            mask_indices,
            key=lambda i: ("low_res" in names[i], names[i] != "masks"),
            default=0,
        )
        if scores is None:
            for idx, out in enumerate(outputs):
                if (
                    idx != mask_idx and idx not in mask_indices
                    and np.ndim(out) <= 2 and np.size(out) <= 64
                ):
                    scores = np.asarray(out, dtype=np.float64).reshape(-1)
                    break
        mask = np.asarray(outputs[mask_idx])
        if not mask.size:
            raise AiInferenceError("AI-E004: 解码器输出的掩膜尺寸无效")
        if mask.ndim == 4:
            mask = mask[0]
        best = 0
        if mask.ndim == 3:
            # Prefer SAM's C,H,W layout; also accept H,W,C exports.
            if scores is not None and scores.size in (mask.shape[0], mask.shape[-1]):
                if scores.size != mask.shape[0]:
                    mask = np.moveaxis(mask, -1, 0)
            elif mask.shape[-1] < min(mask.shape[:2]):
                mask = np.moveaxis(mask, -1, 0)
            if scores is not None and scores.size == mask.shape[0]:
                best = int(np.argmax(scores))
            mask = mask[best]
        if mask.ndim != 2:
            raise AiInferenceError(
                "AI-E004: 不支持的掩膜输出形状: {}".format(mask.shape)
            )
        score_val = None
        if scores is not None and scores.size:
            score_val = float(scores[best])
        name = names[mask_idx]
        # SAM's floating masks are logits even if all happen to lie in [0, 1].
        logits = (
            np.issubdtype(mask.dtype, np.floating)
            and "prob" not in name
            and (self._sam or "logit" in name or mask.min() < 0 or mask.max() > 1)
        )
        values = self._restore_mask(mask, orig_shape, transform)
        threshold = self.threshold
        if logits:
            # Compare in logit space to avoid sigmoid rounding at the boundary.
            if 0 < threshold < 1:
                threshold = np.log(threshold / (1 - threshold))
            else:
                threshold = -np.inf if threshold == 0 else np.inf
        binary = values > threshold
        if (
            score_val is not None
            and score_val < float(self.spec.score_threshold)
        ):
            binary = np.zeros_like(binary, dtype=bool)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            mask=binary.astype(bool),
            score=score_val,
            elapsed_ms=round(float(elapsed_ms), 2),
            model_name=model_name,
            prompt=prompt,
        )

    def _infer(self, embedding, transform, prompt, orig_shape, t0=None):
        if t0 is None:
            t0 = time.perf_counter()
        feed = self._build_decoder_feed(
            embedding, transform, prompt, orig_shape
        )
        try:
            outputs = self.decoder_session.run(None, feed)
        except Exception as exc:
            raise AiInferenceError(
                "AI-E004: 掩膜解码失败: {}".format(exc)
            ) from exc
        self.decode_calls += 1
        return self._postprocess(
            outputs, prompt, orig_shape, t0, self.spec.name, transform
        )

    def predict(self, image_rgb, prompt):
        if not isinstance(prompt, Prompt) or prompt.is_empty():
            raise AiInputError("AI-E005: 提示不能为空")
        t0 = time.perf_counter()
        image = self._validate_image(image_rgb)
        embedding, transform = self._prepare(image)
        return self._infer(
            embedding, transform, prompt, image.shape[:2], t0=t0
        )

    def predict_auto(self, image_rgb):
        strategy = (self.spec.auto_prompt or "").strip().lower()
        if not strategy:
            raise AiAutoPromptError(
                "AI-E009: 模型未声明 auto_prompt，无法执行批量预标注"
            )
        if strategy not in ("grid", "full"):
            raise AiAutoPromptError(
                "AI-E009: 不支持的 auto_prompt 策略: {}".format(strategy)
            )
        image = self._validate_image(image_rgb)
        orig_h, orig_w = image.shape[:2]
        t0 = time.perf_counter()
        embedding, transform = self._prepare(image)
        if strategy == "grid":
            k = max(1, int(self.spec.grid_size or 4))
            points = []
            for iy in range(k):
                y = (iy + 0.5) * orig_h / k
                for ix in range(k):
                    x = (ix + 0.5) * orig_w / k
                    points.append((float(x), float(y), 1))
            prompts = [Prompt(points=[pt]) for pt in points]
            metadata_prompt = Prompt(
                points=points, auto=True, strategy="grid"
            )
        else:
            box = (0.0, 0.0, float(orig_w - 1), float(orig_h - 1))
            prompts = [Prompt(box=box)]
            metadata_prompt = Prompt(
                box=box, auto=True, strategy="full"
            )
        union = np.zeros((orig_h, orig_w), dtype=bool)
        scores = []
        for prompt in prompts:
            result = self._infer(
                embedding, transform, prompt, (orig_h, orig_w), t0=t0
            )
            union |= result.mask
            if result.score is not None:
                scores.append(float(result.score))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            mask=union.astype(bool),
            score=max(scores) if scores else None,
            elapsed_ms=round(float(elapsed_ms), 2),
            model_name=self.spec.name,
            prompt=metadata_prompt,
        )

    def close(self):
        self.clear_cache()
        self.encoder_session = None
        self.decoder_session = None

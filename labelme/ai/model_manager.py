import json
import math
import os
import os.path as osp

from labelme.logger import logger

from .models import AiModelError
from .models import ModelSpec


REQUIRED_MANIFEST_FIELDS = (
    "name",
    "type",
    "encoder",
    "decoder",
    "input_size",
    "prompt_types",
)
VALID_PROMPT_TYPES = {"point", "box"}
VALID_AUTO_PROMPTS = {"grid", "full"}


def resolve_model_file(spec, field):
    """Resolve an encoder/decoder path and prevent directory traversal."""
    base = osp.realpath(osp.abspath(spec.model_dir or ""))
    rel = getattr(spec, field, None)
    if not isinstance(rel, str) or not rel.strip():
        raise AiModelError(
            "AI-E002: manifest 字段 {} 缺失或不是字符串".format(field)
        )
    if osp.isabs(rel):
        raise AiModelError(
            "AI-E002: {} 必须是模型目录内的相对路径".format(field)
        )
    candidate = osp.realpath(osp.join(base, rel))
    try:
        common = osp.commonpath([base, candidate])
    except ValueError:
        common = None
    if common != base or candidate == base:
        raise AiModelError(
            "AI-E002: {} 路径越界或无效: {}".format(field, rel)
        )
    if not osp.isfile(candidate):
        raise AiModelError(
            "AI-E002: 模型文件不存在: {}".format(candidate)
        )
    return candidate


class ModelManager(object):
    """Scan and validate locally installed AI models."""

    def __init__(self, model_dir):
        self.model_dir = osp.abspath(osp.expanduser(str(model_dir)))
        self.invalid_models = []
        if not osp.isdir(self.model_dir):
            try:
                os.makedirs(self.model_dir, exist_ok=True)
            except OSError as exc:
                # AI is optional: a bad model directory must not break editing.
                logger.warning("Cannot create AI model directory: %s", exc)

    def _parse_manifest(self, manifest_path, model_dir):
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("manifest.json 顶层必须是对象")
        missing = [k for k in REQUIRED_MANIFEST_FIELDS if k not in data]
        if missing:
            raise ValueError("缺少必备字段: {}".format(", ".join(missing)))
        prompt_types = data.get("prompt_types")
        if not isinstance(prompt_types, list):
            raise ValueError("prompt_types 必须是数组")
        input_size = data.get("input_size")
        if isinstance(input_size, bool) or not isinstance(input_size, int):
            raise ValueError("input_size 必须是正整数")
        spec = ModelSpec(
            name=data["name"],
            type=data["type"],
            encoder=data["encoder"],
            decoder=data["decoder"],
            input_size=input_size,
            prompt_types=[str(p) for p in prompt_types],
            threshold=data.get("threshold", 0.5),
            score_threshold=data.get("score_threshold", 0.0),
            auto_prompt=data.get("auto_prompt"),
            grid_size=data.get("grid_size", 4),
            model_dir=model_dir,
            manifest_path=manifest_path,
            mean=data.get("mean"),
            std=data.get("std"),
        )
        return spec

    def list_models(self):
        self.invalid_models = []
        specs = []
        try:
            names = sorted(os.listdir(self.model_dir))
        except OSError as exc:
            self.invalid_models.append({"path": self.model_dir, "errors": [str(exc)]})
            return specs
        for name in names:
            model_dir = osp.join(self.model_dir, name)
            if not osp.isdir(model_dir):
                continue
            manifest_path = osp.join(model_dir, "manifest.json")
            if not osp.isfile(manifest_path):
                self.invalid_models.append(
                    {
                        "path": model_dir,
                        "errors": ["缺少 manifest.json"],
                    }
                )
                continue
            try:
                spec = self._parse_manifest(manifest_path, model_dir)
                ok, errors = self.validate(spec)
                if not ok:
                    raise ValueError("; ".join(errors))
                if any(previous.name == spec.name for previous in specs):
                    raise ValueError("模型名称重复: {}".format(spec.name))
                specs.append(spec)
            except Exception as exc:
                message = str(exc)
                self.invalid_models.append(
                    {"path": model_dir, "errors": [message]}
                )
                logger.warning(
                    "Skipping invalid AI model %s: %s", model_dir, message
                )
        specs.sort(key=lambda s: s.name)
        return specs

    def get_model(self, name):
        for spec in self.list_models():
            if spec.name == name:
                return spec
        return None

    def validate(self, spec):
        errors = []
        if not isinstance(spec.name, str) or not spec.name.strip():
            errors.append("name 不能为空")
        if not isinstance(spec.type, str) or not spec.type.strip():
            errors.append("type 不能为空")
        if (
            isinstance(spec.input_size, bool)
            or not isinstance(spec.input_size, int)
            or spec.input_size <= 0
        ):
            errors.append("input_size 必须为正整数")
        if not spec.prompt_types:
            errors.append("prompt_types 不能为空")
        else:
            bad = [p for p in spec.prompt_types if p not in VALID_PROMPT_TYPES]
            if bad:
                errors.append("不支持的 prompt_types: {}".format(bad))
        for key in ("threshold", "score_threshold"):
            value = getattr(spec, key)
            if type(value) not in (int, float) or not math.isfinite(value):
                errors.append("{} 必须为有限数字".format(key))
        if isinstance(spec.threshold, (int, float)) and not (
            0.0 <= float(spec.threshold) <= 1.0
        ):
            errors.append("threshold 必须在 [0, 1] 范围内")
        if spec.auto_prompt is not None:
            if spec.auto_prompt not in VALID_AUTO_PROMPTS:
                errors.append(
                    "auto_prompt 必须为 grid、full 或 null"
                )
            if (
                isinstance(spec.grid_size, bool)
                or not isinstance(spec.grid_size, int)
                or spec.grid_size <= 0
            ):
                errors.append("grid_size 必须为正整数")
        for key in ("mean", "std"):
            value = getattr(spec, key)
            if value is not None:
                if (
                    not isinstance(value, list)
                    or len(value) != 3
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in value)
                ):
                    errors.append("{} 必须是 3 个数字组成的数组".format(key))
                elif key == "std" and any(v <= 0 for v in value):
                    errors.append("std 必须为正数")
        for field in ("encoder", "decoder"):
            try:
                resolve_model_file(spec, field)
            except AiModelError as exc:
                errors.append(exc.message)
        return (len(errors) == 0), errors

    def resolve_path(self, spec, field):
        return resolve_model_file(spec, field)

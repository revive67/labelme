import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple


class AiError(Exception):
    """Base exception for the AI assistant module."""

    code = "AI-E000"

    def __init__(self, message, code=None):
        self.message = str(message)
        # Older callers include a specific subcode (e.g. invalid manifest
        # vs failed model loading). Keep the typed code and display in sync.
        prefix = re.match(r"^(AI-E\d{3}):", self.message)
        if prefix and code is None:
            code = prefix.group(1)
        if code is not None:
            self.code = code
        if self.message.startswith("{}:".format(self.code)):
            text = self.message
        else:
            text = "{}: {}".format(self.code, self.message)
        super(AiError, self).__init__(text)


class AiDependencyError(AiError):
    code = "AI-E010"


class AiModelError(AiError):
    code = "AI-E003"


class AiInputError(AiError):
    code = "AI-E004"


class AiInferenceError(AiError):
    code = "AI-E004"


class AiAutoPromptError(AiError):
    code = "AI-E009"


class AiEmptyResultError(AiError):
    code = "AI-E006"


class AiSaveError(AiError):
    code = "AI-E008"


class AiState(str, Enum):
    IDLE = "idle"
    PROMPTING = "prompting"
    INFERRING = "inferring"
    PREVIEW = "preview"
    ERROR = "error"


@dataclass
class ModelSpec:
    name: str
    type: str
    encoder: str
    decoder: str
    input_size: int
    prompt_types: List[str]
    threshold: float = 0.5
    score_threshold: float = 0.0
    auto_prompt: Optional[str] = None
    grid_size: int = 4
    model_dir: Optional[str] = None
    manifest_path: Optional[str] = None
    mean: Optional[List[float]] = None
    std: Optional[List[float]] = None

    def to_dict(self):
        return {
            "name": self.name,
            "type": self.type,
            "encoder": self.encoder,
            "decoder": self.decoder,
            "input_size": self.input_size,
            "prompt_types": list(self.prompt_types),
            "threshold": self.threshold,
            "score_threshold": self.score_threshold,
            "auto_prompt": self.auto_prompt,
            "grid_size": self.grid_size,
        }


@dataclass
class Prompt:
    points: List[Tuple[float, float, int]] = field(default_factory=list)
    box: Optional[Tuple[float, float, float, float]] = None
    auto: bool = False
    strategy: Optional[str] = None

    def is_empty(self):
        return not self.points and self.box is None

    @property
    def kind(self):
        if self.auto:
            return "auto"
        if self.box is not None and not self.points:
            return "box"
        return "point"

    def to_metadata(self):
        if self.auto:
            data = {"kind": "auto", "strategy": self.strategy}
            if self.points:
                data["points"] = [
                    [float(x), float(y), int(label)]
                    for x, y, label in self.points
                ]
            if self.box is not None:
                data["box"] = [float(v) for v in self.box]
            return data
        if self.box is not None and not self.points:
            return {"kind": "box", "box": [float(v) for v in self.box]}
        data = {
            "kind": "point",
            "points": [
                [float(x), float(y), int(label)]
                for x, y, label in self.points
            ],
        }
        if self.box is not None:
            data["box"] = [float(v) for v in self.box]
        return data


@dataclass
class PredictionResult:
    mask: Any
    score: Optional[float]
    elapsed_ms: float
    model_name: str
    prompt: Optional[Prompt] = None


__all__ = [
    "AiError",
    "AiDependencyError",
    "AiModelError",
    "AiInputError",
    "AiInferenceError",
    "AiAutoPromptError",
    "AiEmptyResultError",
    "AiSaveError",
    "AiState",
    "ModelSpec",
    "Prompt",
    "PredictionResult",
]

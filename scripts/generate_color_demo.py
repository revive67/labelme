"""Build an offline, non-learned RGB nearest-prototype segmenter (opset 17)."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1] / "examples" / "ai_models"
SIZE = 128
value = h.make_tensor_value_info
image = value("image_embeddings", T.FLOAT, [SIZE, SIZE, 3])


def save_graph(folder, name, inputs, outputs, nodes, constants):
    initializers = [
        numpy_helper.from_array(np.asarray(data, dtype=dtype), name=key)
        for key, (data, dtype) in constants.items()
    ]
    graph = h.make_graph(nodes, name, inputs, outputs, initializers)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, folder / (name + ".onnx"))


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    save_graph(
        folder, "encoder", [value("image", T.FLOAT, [1, 3, SIZE, SIZE])],
        [image], [
            h.make_node("Gather", ["image", "batch"], ["chw"], axis=0),
            h.make_node("Transpose", ["chw"], ["image_embeddings"], perm=[1, 2, 0]),
        ], {"batch": (0, np.int64)},
    )
    nodes = []

    def op(kind, out, *inputs, **attrs):
        nodes.append(h.make_node(kind, list(inputs), [out], **attrs))

    # Gather each prompt's colour. Broadcast N x 1 x 1 x 3 against H x W x 3.
    op("Clip", "xy", "point_coords", "zero", "last")
    op("Gather", "yx", "xy", "reverse", axis=2)
    op("Cast", "pixels", "yx", to=T.INT64)
    op("GatherND", "colors", "image_embeddings", "pixels")
    op("Reshape", "prototypes", "colors", "color_shape")
    op("Sub", "delta", "image_embeddings", "prototypes")
    op("ReduceSumSquare", "distance", "delta", axes=[3], keepdims=0)
    op("Reshape", "labels", "point_labels", "label_shape")
    for group in ("fg", "bg"):
        op("Equal", group + "_valid", "labels", group + "_label")
        op("Where", group + "_dist", group + "_valid", "distance", "far")
        op("ReduceMin", group, group + "_dist", axes=[0], keepdims=0)
    # Reject colours further than 60 RGB units and ties with a background seed.
    op("Less", "near", "fg", "limit")
    op("Less", "preferred", "fg", "bg")
    op("And", "masks", "near", "preferred")
    save_graph(
        folder, "decoder", [image, value("point_coords", T.FLOAT, [1, "N", 2]),
                            value("point_labels", T.INT64, [1, "N"])],
        [value("masks", T.BOOL, [SIZE, SIZE])], nodes, {
            "zero": (0, np.float32), "last": (SIZE - 1, np.float32),
            "reverse": ([1, 0], np.int64), "color_shape": ([-1, 1, 1, 3], np.int64),
            "label_shape": ([-1, 1, 1], np.int64), "fg_label": (1, np.int64),
            "bg_label": (0, np.int64), "far": (4, np.float32),
            "limit": ((60 / 255) ** 2, np.float32),
        },
    )
    manifest = {
        "name": folder.name, "type": "sam_onnx", "input_size": SIZE,
        "encoder": "encoder.onnx", "decoder": "decoder.onnx",
        "prompt_types": ["point"], "mean": [0, 0, 0], "std": [1, 1, 1],
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    build(ROOT / "color_demo")
    sample = Image.new("RGB", (512, 384), "#f7f4ea")
    draw = ImageDraw.Draw(sample)
    draw.ellipse((44, 108, 212, 276), fill="#cb493c")
    draw.rounded_rectangle((300, 108, 468, 276), radius=22, fill="#df6753")
    sample.save(ROOT / "color_demo" / "sample.png")

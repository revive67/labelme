"""Generate the deterministic tiny_demo ONNX encoder/decoder pair.

The generated model is intentionally small and deterministic. It is used for
offline tests/demos of the AI assistant pipeline, not for real segmentation.
Given a foreground point it returns a square mask around that point; given a
box prompt (two corner points with labels 2 and 3) it returns a square mask
centred at the box centre.
"""

import argparse
import json
import os
import os.path as osp

import numpy as np
import onnx
from onnx import TensorProto
from onnx import helper
from onnx import numpy_helper


INPUT_SIZE = 256
MASK_SIZE = 256


def _init(name, array):
    return numpy_helper.from_array(np.asarray(array), name=name)


def build_encoder():
    inp = helper.make_tensor_value_info(
        "image", TensorProto.FLOAT, [1, 3, INPUT_SIZE, INPUT_SIZE]
    )
    out = helper.make_tensor_value_info(
        "image_embeddings", TensorProto.FLOAT, [1, 1, 1, 1]
    )
    node = helper.make_node(
        "ReduceMean",
        ["image"],
        ["image_embeddings"],
        axes=[1, 2, 3],
        keepdims=1,
    )
    graph = helper.make_graph(
        [node],
        "tiny_demo_encoder",
        [inp],
        [out],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def build_decoder():
    inp_emb = helper.make_tensor_value_info(
        "image_embeddings", TensorProto.FLOAT, [1, 1, 1, 1]
    )
    inp_coords = helper.make_tensor_value_info(
        "point_coords", TensorProto.FLOAT, [1, "N", 2]
    )
    inp_labels = helper.make_tensor_value_info(
        "point_labels", TensorProto.INT64, [1, "N"]
    )
    out_masks = helper.make_tensor_value_info(
        "masks", TensorProto.FLOAT, [1, 1, MASK_SIZE, MASK_SIZE]
    )
    out_iou = helper.make_tensor_value_info(
        "iou_predictions", TensorProto.FLOAT, [1, 1]
    )

    initializers = [
        _init("axes_sum_1", np.array([1], dtype=np.int64)),
        _init("tiny", np.array(1e-6, dtype=np.float32)),
        _init("range_start", np.array(0, dtype=np.int64)),
        _init("range_limit", np.array(MASK_SIZE, dtype=np.int64)),
        _init("range_delta", np.array(1, dtype=np.int64)),
        _init("radius", np.array(36.0, dtype=np.float32)),
        _init("half", np.array(0.5, dtype=np.float32)),
        _init("ten", np.array(10.0, dtype=np.float32)),
        _init("emb_scale", np.array(1e-6, dtype=np.float32)),
    ]

    nodes = [
        helper.make_node("Greater", ["point_labels", "zero_int64"], ["pos_mask"], name="pos_mask"),
        helper.make_node("Unsqueeze", ["pos_mask", "axes_2"], ["pos_mask_3d"], name="pos_mask_3d"),
        helper.make_node("Cast", ["pos_mask_3d"], ["pos_weight_bool"], to=TensorProto.FLOAT, name="pos_weight_bool"),
        helper.make_node("Mul", ["point_coords", "pos_weight_bool"], ["masked_coords"], name="masked_coords"),
        helper.make_node("ReduceSum", ["masked_coords", "axes_sum_1"], ["coord_sum"], keepdims=1, name="coord_sum"),
        helper.make_node("ReduceSum", ["pos_weight_bool", "axes_sum_1"], ["weight_sum"], keepdims=1, name="weight_sum"),
        helper.make_node("Max", ["weight_sum", "tiny"], ["weight_safe"], name="weight_safe"),
        helper.make_node("Div", ["coord_sum", "weight_safe"], ["center_3d"], name="center_3d"),
        helper.make_node("Reshape", ["center_3d", "shape_1_1_1_2"], ["center_4d"], name="center_4d"),
        helper.make_node("Gather", ["center_4d", "idx_0"], ["cx_4d"], axis=3, name="cx"),
        helper.make_node("Gather", ["center_4d", "idx_1"], ["cy_4d"], axis=3, name="cy"),
        helper.make_node("Range", ["range_start", "range_limit", "range_delta"], ["grid_int"], name="grid_int"),
        helper.make_node("Cast", ["grid_int"], ["grid_f"], to=TensorProto.FLOAT, name="grid_f"),
        helper.make_node("Unsqueeze", ["grid_f", "axes_x"], ["xs"], name="xs"),
        helper.make_node("Unsqueeze", ["grid_f", "axes_y"], ["ys"], name="ys"),
        helper.make_node("Sub", ["xs", "cx_4d"], ["dx"], name="dx"),
        helper.make_node("Abs", ["dx"], ["dx_abs"], name="dx_abs"),
        helper.make_node("Sub", ["ys", "cy_4d"], ["dy"], name="dy"),
        helper.make_node("Abs", ["dy"], ["dy_abs"], name="dy_abs"),
        helper.make_node("Less", ["dx_abs", "radius"], ["in_x"], name="in_x"),
        helper.make_node("Less", ["dy_abs", "radius"], ["in_y"], name="in_y"),
        helper.make_node("And", ["in_x", "in_y"], ["inside"], name="inside"),
        helper.make_node("Cast", ["inside"], ["inside_f"], to=TensorProto.FLOAT, name="inside_f"),
        helper.make_node("Sub", ["inside_f", "half"], ["centered"], name="centered"),
        helper.make_node("Mul", ["centered", "ten"], ["logits_base"], name="logits_base"),
        helper.make_node("ReduceMean", ["image_embeddings"], ["emb_mean"], keepdims=0, name="emb_mean"),
        helper.make_node("Mul", ["emb_mean", "emb_scale"], ["emb_bias"], name="emb_bias"),
        helper.make_node("Add", ["logits_base", "emb_bias"], ["masks"], name="masks"),
    ]

    initializers.extend(
        [
            _init("zero_int64", np.array(0, dtype=np.int64)),
            _init("axes_2", np.array([2], dtype=np.int64)),
            _init("shape_1_1_1_2", np.array([1, 1, 1, 2], dtype=np.int64)),
            _init("idx_0", np.array([0], dtype=np.int64)),
            _init("idx_1", np.array([1], dtype=np.int64)),
            _init("axes_x", np.array([0, 1, 2], dtype=np.int64)),
            _init("axes_y", np.array([0, 1, 3], dtype=np.int64)),
        ]
    )
    nodes.append(
        helper.make_node(
            "Constant",
            [],
            ["iou_predictions"],
            value=numpy_helper.from_array(
                np.array([[0.95]], dtype=np.float32), name="iou_const"
            ),
            name="iou",
        )
    )
    graph = helper.make_graph(
        nodes,
        "tiny_demo_decoder",
        [inp_emb, inp_coords, inp_labels],
        [out_masks, out_iou],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=osp.join(
            osp.dirname(osp.dirname(osp.abspath(__file__))),
            "examples",
            "ai_models",
            "tiny_demo",
        ),
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    onnx.save(build_encoder(), osp.join(args.out, "encoder.onnx"))
    onnx.save(build_decoder(), osp.join(args.out, "decoder.onnx"))
    manifest = {
        "name": "tiny_demo",
        "type": "sam_onnx",
        "encoder": "encoder.onnx",
        "decoder": "decoder.onnx",
        "input_size": INPUT_SIZE,
        "prompt_types": ["point", "box"],
        "threshold": 0.5,
        "score_threshold": 0.0,
        "auto_prompt": "grid",
        "grid_size": 4,
    }
    with open(
        osp.join(args.out, "manifest.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Wrote tiny_demo model to", args.out)


if __name__ == "__main__":
    main()

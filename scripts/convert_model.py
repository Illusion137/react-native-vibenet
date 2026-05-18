"""
Convert the VibeNet ONNX model to CoreML (iOS) and copy it for Android.

Requirements:
    pip install vibenet coremltools onnx onnx2torch torch torchvision

Usage:
    python3 scripts/convert_model.py
"""

import importlib.resources as resources
import os
import shutil

import coremltools as ct
import numpy as np
import onnx
import onnx2torch
import torch
from onnx import TensorProto, helper, numpy_helper

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir)

ios_output = os.path.join(repo_root, "ios", "vibenet.mlpackage")
android_output = os.path.join(repo_root, "android", "src", "main", "assets", "vibenet.onnx")


def get_initializer_map(model: onnx.ModelProto) -> dict:
    return {init.name: init for init in model.graph.initializer}


def replace_gelu_nodes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Gelu(x) = x * 0.5 * (1 + erf(x / sqrt(2))).  Uses ops from opset 9+."""
    graph = model.graph
    new_nodes = []
    new_initializers = list(graph.initializer)
    count = 0

    for node in graph.node:
        if node.op_type != "Gelu":
            new_nodes.append(node)
            continue

        x, y = node.input[0], node.output[0]
        p = f"_gelu{count}_"
        count += 1

        sqrt2 = p + "sqrt2"
        half = p + "half"
        one = p + "one"
        new_initializers.extend([
            numpy_helper.from_array(np.float32(2.0 ** 0.5), name=sqrt2),
            numpy_helper.from_array(np.float32(0.5), name=half),
            numpy_helper.from_array(np.float32(1.0), name=one),
        ])

        div_o, erf_o, add_o, mul1_o = p + "div", p + "erf", p + "add", p + "mul1"
        new_nodes.extend([
            helper.make_node("Div",  [x, sqrt2],  [div_o]),
            helper.make_node("Erf",  [div_o],     [erf_o]),
            helper.make_node("Add",  [erf_o, one],[add_o]),
            helper.make_node("Mul",  [add_o, half],[mul1_o]),
            helper.make_node("Mul",  [x, mul1_o], [y]),
        ])

    del graph.node[:]; graph.node.extend(new_nodes)
    del graph.initializer[:]; graph.initializer.extend(new_initializers)
    return model


def fix_reduce_mean_v18(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert ReduceMean nodes that have axes as an input (opset 18) back to
    attribute form (opset 13/17).  Also removes noop_with_empty_axes since
    opset 17 schema does not carry it."""
    graph = model.graph
    init_map = get_initializer_map(model)
    new_nodes = []

    for node in graph.node:
        if node.op_type != "ReduceMean":
            new_nodes.append(node)
            continue

        # Collect existing attributes, drop noop_with_empty_axes
        attrs = {a.name: a for a in node.attribute if a.name != "noop_with_empty_axes"}
        keepdims = attrs.get("keepdims")

        # In opset 18 the axes input is index 1
        axes_input = node.input[1] if len(node.input) > 1 else ""
        axes: list[int] = []
        if axes_input and axes_input in init_map:
            raw = numpy_helper.to_array(init_map[axes_input]).flatten().tolist()
            axes = [int(a) for a in raw]

        new_attr = []
        if keepdims:
            new_attr.append(keepdims)
        if axes:
            new_attr.append(helper.make_attribute("axes", axes))

        new_node = helper.make_node(
            "ReduceMean",
            inputs=[node.input[0]],
            outputs=list(node.output),
            name=node.name,
        )
        new_node.attribute.extend(new_attr)
        new_nodes.append(new_node)

    del graph.node[:]; graph.node.extend(new_nodes)
    return model


def fix_reshape_allowzero(model: onnx.ModelProto) -> onnx.ModelProto:
    """Set allowzero=0 on all Reshape nodes (onnx2torch doesn't support allowzero=1)."""
    for node in model.graph.node:
        if node.op_type != "Reshape":
            continue
        for attr in node.attribute:
            if attr.name == "allowzero":
                attr.i = 0
    return model


def set_opset(model: onnx.ModelProto, version: int) -> onnx.ModelProto:
    del model.opset_import[:]
    opset = model.opset_import.add()
    opset.domain = ""
    opset.version = version
    return model


with resources.path("vibenet.artifacts", "efficientnet_model.onnx") as onnx_path:
    onnx_path_str = str(onnx_path)

    print(f"Copying ONNX model for Android → {android_output}")
    os.makedirs(os.path.dirname(android_output), exist_ok=True)
    shutil.copy(onnx_path_str, android_output)

    print("Loading ONNX model...")
    onnx_model = onnx.load(onnx_path_str)

print(f"Model opset: {onnx_model.opset_import[0].version}")
print("Patching ONNX ops (Gelu + ReduceMean)...")
onnx_model = replace_gelu_nodes(onnx_model)
onnx_model = fix_reduce_mean_v18(onnx_model)
onnx_model = fix_reshape_allowzero(onnx_model)
onnx_model = set_opset(onnx_model, 17)

print("Checking patched ONNX model...")
onnx.checker.check_model(onnx_model)
print("ONNX check passed.")

print("Converting ONNX → PyTorch...")
torch_model = onnx2torch.convert(onnx_model)
torch_model.eval()

print("Tracing (input shape 1×128×500)...")
example_input = torch.zeros(1, 128, 500)
with torch.no_grad():
    traced = torch.jit.trace(torch_model, example_input)

print("Converting to CoreML...")
ml_model = ct.convert(
    traced,
    inputs=[
        ct.TensorType(
            name="x",
            shape=ct.Shape(shape=(1, 128, ct.RangeDim(lower_bound=1, upper_bound=20000))),
        )
    ],
    minimum_deployment_target=ct.target.iOS16,
    convert_to="mlprogram",
)

print(f"Saving CoreML model → {ios_output}")
if os.path.exists(ios_output):
    shutil.rmtree(ios_output)
ml_model.save(ios_output)

print("Done. Next step: pod install (iOS) or sync gradle (Android).")

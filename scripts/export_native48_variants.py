"""Export additional separator precisions without changing the 48 kHz enrollment graph."""
from pathlib import Path
import logging
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnx import helper, numpy_helper, TensorProto
import numpy as np

p = Path(__file__).resolve().parents[1] / "build/native48"
source = p / "chunk48_1.onnx"
logging.getLogger().setLevel(logging.ERROR)
quantize_dynamic(str(source), str(p / "chunk48_int8_full.onnx"),
                 weight_type=QuantType.QInt8, op_types_to_quantize=["LSTM", "MatMul", "Gemm"])
# Narrow only recurrent and affine operators with static weights. Retain
# FP32 reductions, spectral arithmetic, small epsilons and external state.
model = onnx.load(source)
graph = model.graph
params = {i.name: i for i in graph.initializer}
nodes = []
converted = set()
for i, node in enumerate(graph.node):
    if node.op_type not in ("LSTM", "MatMul", "Gemm") or node.input[1] not in params:
        nodes.append(node)
        continue
    for j, name in enumerate(node.input):
        if not name or (node.op_type == "LSTM" and j == 4):
            continue
        if name in params:
            if name not in converted:
                half = numpy_helper.to_array(params[name]).astype(np.float16)
                params[name].CopyFrom(numpy_helper.from_array(half, name))
                converted.add(name)
        else:
            pin = f"mixed_in_{i}_{j}"
            nodes.append(helper.make_node("Cast", [name], [pin], to=TensorProto.FLOAT16))
            node.input[j] = pin
    nodes.append(node)
    for j, name in enumerate(node.output):
        if name:
            pin = f"mixed_out_{i}_{j}"
            node.output[j] = pin
            nodes.append(helper.make_node("Cast", [pin], [name], to=TensorProto.FLOAT))
del graph.node[:]
graph.node.extend(nodes)
onnx.checker.check_model(model)
onnx.save(model, p / "chunk48_fp16.onnx")

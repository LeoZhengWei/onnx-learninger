from pathlib import Path

import onnx
from onnx import shape_inference

model = onnx.load(str(Path(__file__).resolve().parent / "campplus.onnx"))
onnx.checker.check_model(model)
inferred = shape_inference.infer_shapes(model)
g = inferred.graph
print("inputs:")
for i in g.input:
    print(" ", i.name, i.type.tensor_type.shape)
print("outputs:")
for o in g.output:
    print(" ", o.name, o.type.tensor_type.shape)
print("nodes", len(g.node))
print("first", g.node[0].op_type, "last", g.node[-1].op_type)

import onnx 
from onnx import TensorProto, helper

graph = helper.make_graph(
    [helper.make_node("Relu", ["X"], ["Y"])],
    "relu-example",
    [helper.make_tensor_value_info("X", TensorProto.FLOAT, shape=[None])],
    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, shape=[None])]
)

model = helper.make_model(graph)
onnx.save(model, "models/relu.onnx")
loaded_model = onnx.load("models/relu.onnx")
onnx.checker.check_model(loaded_model)
print("Model structure valid.")
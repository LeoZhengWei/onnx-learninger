import numpy
from onnx import numpy_helper, TensorProto
from onnx.helper import (
    make_model, make_node, set_model_props, make_tensor,
    make_graph, make_tensor_value_info)
from onnx.checker import check_model
from onnx.reference import ReferenceEvaluator

X = make_tensor_value_info("X", TensorProto.FLOAT, [None, None])
A = make_tensor_value_info("A", TensorProto.FLOAT, [None, None])
B = make_tensor_value_info("B", TensorProto.FLOAT, [None, None])
Y = make_tensor_value_info("Y", TensorProto.FLOAT, [None])
nodes=[]

node1 = make_node("MatMul", ["X", "A"], ["XA"])
nodes.append(node1)
node2 = make_node("Add", ["XA", "B"], ["Y"])
nodes.append(node2)

graph = make_graph(nodes, 'lr', [X, A, B], [Y])
onnx_model = make_model(graph)
check_model(onnx_model)
sess = ReferenceEvaluator(onnx_model)

x = numpy.random.rand(4, 2).astype(numpy.float32)
print(f"x.shape: {x.shape}, x: {x}")
a = numpy.random.rand(2, 1).astype(numpy.float32)
print(f"a.shape: {a.shape}, a: {a}")
b = numpy.random.rand(1).astype(numpy.float32)
print(f"b.shape: {b.shape}, b: {b}")
feeds = {'X': x, 'A': a, 'B': b}

print(sess.run(None, feeds))

import numpy
from onnx import numpy_helper, TensorProto, AttributeProto
from onnx.helper import (
    make_tensor_value_info, make_node, make_graph, make_model, make_opsetid, make_function, set_model_props, make_tensor
)
from onnx.checker import check_model

new_domain = 'custom'
opset_imports = [make_opsetid("", 14), make_opsetid(new_domain, 1)]

# 定义线性回归层的onnx_function
# 第一步是创建一个constant，等于function的输出参数
cst = make_node('Constant', [], ['B'])

att = AttributeProto()
att.name = 'value'

# 这行指出来自参数的值，命名其为function中的bias
att.ref_attr_name = 'bias'
att.type = AttributeProto.TENSOR
cst.attribute.append(att)

node1 = make_node('MatMul', ['X', 'A'], ['XA'])
node2 = make_node('Add', ['XA', 'B'], ['Y'])

linear_regression = make_function(
    new_domain,                     # domain name
    'LinearRegression',             # function name
    ['X', 'A'],                # input names
    ['Y'],                          # output names
    [cst, node1, node2],            # nodes
    opset_imports,                  # opset imports
    ["bias"]                        # attributes   
)

X = make_tensor_value_info('X', TensorProto.FLOAT, [None, None])
A = make_tensor_value_info('A', TensorProto.FLOAT, [None, None])
B = make_tensor_value_info('B', TensorProto.FLOAT, [None, None])
Y = make_tensor_value_info('Y', TensorProto.FLOAT, [None])

graph = make_graph(
    [make_node('LinearRegression', ['X', 'A'], ['Y1'], domain=new_domain, 
    bias=make_tensor('former_B', TensorProto.FLOAT, [1], [0.67])),
    make_node('Abs', ['Y1'], ['Y'])],
    'example',
    [X, A], [Y])

onnx_model = make_model(
    graph, opset_imports=opset_imports,
    functions=[linear_regression])
check_model(onnx_model)
import onnx
onnx.save(onnx_model, "models/12_funcion.onnx")
print(onnx_model)

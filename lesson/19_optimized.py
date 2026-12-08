def optimize_linear_regression():
    # 第一个优化
    import numpy
    from onnx import numpy_helper, TensorProto
    from onnx.helper import (
        make_model, make_node, set_model_props, make_tensor,
        make_graph, make_tensor_value_info, make_opsetid)
    from onnx.checker import check_model
    X = make_tensor_value_info('X', TensorProto.FLOAT, [None, None])
    A = make_tensor_value_info('A', TensorProto.FLOAT, [None, None])
    B = make_tensor_value_info('B', TensorProto.FLOAT, [None, None])
    Y = make_tensor_value_info('Y', TensorProto.FLOAT, [None])

    node01 = make_node('AddEyeLike', ['A'], ['A1'], domain='optimized')

    node2 = make_node('MatMul', ['X', 'A1'], ['XA1'])
    node3 = make_node('Add', ['XA1', 'B'], ['Y'])
    graph = make_graph([node01, node2, node3], 'lr', [X, A, B], [Y])

    onnx_model = make_model(graph, opset_imports=[
        make_opsetid('', 18), make_opsetid('optimized', 1)
    ])

    check_model(onnx_model)
    with open('models/19_linear_regression_improved.onnx', 'wb') as f:
        f.write(onnx_model.SerializeToString())


# evaluate model performence between 18 & 19
def linear_regression_result_compare():
    import numpy
    from onnx.reference import ReferenceEvaluator
    from onnx.reference.op_run import OpRun

    class AddEyeLike(OpRun):
        op_domain = "optimized"
        def _run(self, X, alpha=1):
            assert len(X.shape) == 2
            assert X.shape[0] == X.shape[1]
            X = X.copy()
            ind = numpy.diag_indices(X.shape[0])
            X[ind] += alpha
            return (X,)
    sess = ReferenceEvaluator("models/19_linear_regression_improved.onnx", verbose=2, new_ops=[AddEyeLike])
    x = numpy.random.randn(4, 2).astype(numpy.float32)
    a = numpy.random.randn(2, 2).astype(numpy.float32) / 10
    b = numpy.random.randn(1, 2).astype(numpy.float32)
    feeds = {'X': x, 'A': a, 'B': b}
    print(sess.run(None, feeds))

    sess0 = ReferenceEvaluator("models/18_linear_regression.onnx")
    sess1 = ReferenceEvaluator("models/19_linear_regression_improved.onnx", new_ops=[AddEyeLike])

    y0 = sess0.run(None, feeds)[0]
    y1 = sess1.run(None, feeds)[0]
    print(f"difference: {numpy.abs(y0 - y1).max()}")



# 性能比较
def benchmark_linear_regression():
    import timeit
    import numpy
    from onnx.reference import ReferenceEvaluator
    from onnx.reference.op_run import OpRun


    class AddEyeLike(OpRun):
        op_domain = "optimized"
        def _run(self, X, alpha=1):
            assert len(X.shape) == 2
            assert X.shape[0] == X.shape[1]
            X = X.copy()
            ind = numpy.diag_indices(X.shape[0])
            X[ind] += alpha
            return (X,)

    sess = ReferenceEvaluator("models/19_linear_regression_improved.onnx", verbose=2,new_ops=[AddEyeLike])

    x = numpy.random.randn(4, 100).astype(numpy.float32)
    a = numpy.random.randn(100, 100).astype(numpy.float32) / 10
    b = numpy.random.randn(1, 100).astype(numpy.float32)

    feeds = {'X': x, 'A': a, 'B': b}

    sess0 = ReferenceEvaluator("models/18_linear_regression.onnx")
    sess1 = ReferenceEvaluator("models/19_linear_regression_improved.onnx", new_ops=[AddEyeLike])

    y0 = sess0.run(None, feeds)[0]
    y1 = sess1.run(None, feeds)[0]
    print(f"difference: {numpy.abs(y0 - y1).max()}")
    print(f"time with EyeLike+Add: {timeit.timeit(lambda: sess0.run(None, feeds), number=1000)}")
    print(f"time with AddEyeLike: {timeit.timeit(lambda: sess0.run(None, feeds), number=1000)}")

if __name__ == "__main__":
    # 1. 建立优化后的模型
    # optimize_linear_regression()
    # 2. 比较优化前后的模型结果
    # linear_regression_result_compare()
    # 3. 比较优化前后的模型性能
    benchmark_linear_regression()
import numpy
import onnxruntime as ort

sess = ort.InferenceSession("practice/campplus.onnx", providers=["CPUExecutionProvider"])
print([i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
x = numpy.zeros((1, 50, 80), numpy.float32)
y = sess.run(None, {"x": x})[0]
print(y.shape)
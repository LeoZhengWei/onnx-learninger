from pathlib import Path

import numpy
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent / "campplus.onnx"
sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
print([i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
x = numpy.zeros((1, 50, 80), numpy.float32)
y = sess.run(None, {"x": x})[0]
print(y.shape)
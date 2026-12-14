from pathlib import Path

import numpy
import onnx
from onnx.reference import ReferenceEvaluator

model = onnx.load(str(Path(__file__).resolve().parent / "campplus.onnx"))
sess = ReferenceEvaluator(model, verbose=1)
x = numpy.zeros((1, 50, 80), numpy.float32)
y = sess.run(None, {"x": x})[0]
print(y.shape, y.dtype, y)
import numpy
import onnxruntime as ort
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
print(f"Path(__file__): {Path(__file__)}")
print(f"Path(__file__).resolve(): {Path(__file__).resolve()}")
print(f"Path(__file__).resolve().parents[0]: {Path(__file__).resolve().parents[0]}")
print(f"Path(__file__).resolve().parents[1]: {Path(__file__).resolve().parents[1]}")
print(ROOT)
sess = ort.InferenceSession(ROOT / "practice" / "onnx" / "campplus.onnx", providers=['CPUExecutionProvider'])
for T in (100, 373):
    x = numpy.random.randn(1, T, 80).astype(numpy.float32)
    y = sess.run(None, {"x": x})[0]
    print(f"y = {y}, y.shape = {y.shape}")
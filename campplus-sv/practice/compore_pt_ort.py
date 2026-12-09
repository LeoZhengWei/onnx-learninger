import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

p = sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_campplus import load_model
print(p)

torch.manual_seed(0)
model = load_model()
x = torch.randn(1, 200, 80)
with torch.inference_mode():
    ref = model(x).numpy()
sess = ort.InferenceSession("practice/campplus.onnx", providers=["CPUExecutionProvider"])
got = sess.run(None, {"x": x.numpy()})[0]
print("max_abs", np.max(np.abs(ref - got)))
print("shapes", ref.shape, got.shape)
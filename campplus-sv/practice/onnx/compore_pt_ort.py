import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

MODEL = Path(__file__).resolve().parent / "campplus.onnx"
p = sys.path.insert(0, str(MODEL.parent))
from export_campplus import load_model
print(p)

torch.manual_seed(0)
model = load_model()
x = torch.randn(1, 200, 80)
with torch.inference_mode():
    ref = model(x).numpy()
sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
got = sess.run(None, {"x": x.numpy()})[0]
print("max_abs", np.max(np.abs(ref - got)))
print("shapes", ref.shape, got.shape)
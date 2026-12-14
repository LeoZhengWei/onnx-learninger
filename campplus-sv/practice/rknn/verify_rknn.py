import sys
from pathlib import Path

import numpy as np
import torch
from rknn.api import RKNN

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from fbank import fbank, load_wav

ONNX = ROOT / "practice" / "onnx" / "campplus_t529.onnx"
RKNN_PATH = ROOT / "practice" / "rknn" / "campplus_t529_fp16.rknn"
T_FIXED = 529

rknn = RKNN(verbose=True)
rknn.config(target_platform="rk3588", float_dtype="float16")
ret = rknn.load_onnx(model=str(ONNX))
if ret != 0:
    raise RuntimeError(f"load_onnx failed: {ret}")
ret = rknn.build(do_quantization=False)
if ret != 0:
    raise RuntimeError(f"build failed: {ret}")
ret = rknn.export_rknn(str(RKNN_PATH))
if ret != 0:
    raise RuntimeError(f"export_rknn failed: {ret}")

ret = rknn.init_runtime()
if ret != 0:
    raise RuntimeError(f"init_runtime failed: {ret}")

def embed(name):
    feat = fbank(load_wav(str(ROOT / "audio" / name)))
    if feat.shape[0] < T_FIXED:
        pad = torch.zeros(T_FIXED - feat.shape[0], feat.shape[1])
        feat = torch.cat([feat, pad], dim=0)
    x = feat.unsqueeze(0).contiguous().numpy()
    outs = rknn.inference(inputs=[x])
    return np.array(outs[0]).reshape(-1)

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

a = embed("speaker1_a_cn_16k.wav")
b = embed("speaker1_b_cn_16k.wav")
c = embed("speaker2_a_cn_16k.wav")
print("input_name", "x")
print("input_shape", (1, T_FIXED, 80))
print("float_dtype", "float16")
print("target_platform", "rk3588")
print("same", cosine(a, b))
print("diff", cosine(a, c))
rknn.release()
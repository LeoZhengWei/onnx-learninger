import sys
from pathlib import Path

import numpy as np
import torch
from rknn.api import RKNN

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from fbank import fbank, load_wav

ONNX = ROOT / "practice" / "onnx" / "campplus_t529.onnx"
OUT_DIR = ROOT / "practice" / "rknn" 
RKNN_PATH = OUT_DIR / "campplus_t529_int8.rknn"
CALIB = OUT_DIR / "calib"
T_FIXED = 529
WAVS = [
    "speaker1_a_cn_16k.wav",
    "speaker1_b_cn_16k.wav",
    "speaker2_a_cn_16k.wav",
]

def fbank_529(name):
    feat = fbank(load_wav(str(ROOT / "audio" / name)))
    if feat.shape[0] < T_FIXED:
        pad = torch.zeros(T_FIXED - feat.shape[0], feat.shape[1])
        feat = torch.cat([feat, pad], dim=0)
    return feat.unsqueeze(0).contiguous().numpy().astype(np.float32)

CALIB.mkdir(parents=True, exist_ok=True)
lines = []
for name in WAVS:
    path = CALIB / (Path(name).stem + ".npy")
    np.save(path, fbank_529(name))
    lines.append(str(path))
dataset = OUT_DIR / "dataset.txt"
dataset.write_text("\n".join(lines) + "\n")

rknn = RKNN(verbose=True)
rknn.config(target_platform="rk3588")
ret = rknn.load_onnx(model=str(ONNX))
if ret != 0:
    raise RuntimeError(f"load_onnx failed: {ret}")
ret = rknn.build(do_quantization=True, dataset=str(dataset))
if ret != 0:
    raise RuntimeError(f"build failed: {ret}")
ret = rknn.export_rknn(str(RKNN_PATH))
if ret != 0:
    raise RuntimeError(f"expor_rknn failed: {ret}")
ret = rknn.init_runtime()
if ret != 0:
    raise RuntimeError(f"init_runtime failed: {ret}")

def embed(name):
    outs = rknn.inference(inputs=[fbank_529(name)])
    return np.array(outs).reshape(-1)

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

a = embed(WAVS[0])
b = embed(WAVS[1])
c = embed(WAVS[2])
print("rknn", RKNN_PATH)
print("same", cosine(a, b))
print("diff", cosine(a, c))
rknn.release()
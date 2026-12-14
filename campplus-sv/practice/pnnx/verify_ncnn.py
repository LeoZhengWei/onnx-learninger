import sys 
from pathlib import Path

import ncnn
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from fbank import fbank, load_wav


PARAM = ROOT / "practice" / "pnnx" / "campplus_t529.ncnn.param"
BIN = ROOT / "practice" / "pnnx" / "campplus_t529.ncnn.bin"
INPUT_NAME = "in0"
OUTPUT_NAME = "out0"

net = ncnn.Net()
net.load_param(str(PARAM))
net.load_model(str(BIN))

import torch
T_FIXED= 529
def embed(name):
    feat = fbank(load_wav(str(ROOT / "audio" / name)))
    # feat与ort相同，是(1, T, 80) 若param的Input维度顺序不同，在这里改排列，让80对准param里的mel维度。
    if feat.shape[0] < T_FIXED:
        pad = torch.zeros(T_FIXED - feat.shape[0], feat.shape[1])
        feat = torch.cat([feat, pad], dim=0)
    x = feat.unsqueeze(0).contiguous().numpy()
    import time
    ex = net.create_extractor()
    now = time.time()
    ex.input(INPUT_NAME, ncnn.Mat(np.ascontiguousarray(x)))
    ret, out = ex.extract(OUTPUT_NAME)
    t = time.time() - now
    print(f"time: {t * 1000} ms")
    if ret != 0:
        raise RuntimeError(f"ncnn.extract failed: {ret}")
    return np.array(out).reshape(-1)

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

a = embed("speaker1_a_cn_16k.wav")
b = embed("speaker1_b_cn_16k.wav")
c = embed("speaker2_a_cn_16k.wav")

print("same", cosine(a, b))
print("diff", cosine(a, c))
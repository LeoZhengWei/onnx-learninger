import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "practice"))
sys.path.insert(0, str(ROOT / "python"))

from wav_to_fbank import fbank, load_wav

sess = ort.InferenceSession(str(ROOT / "practice" / "onnx" / "campplus.onnx"), providers=["CPUExecutionProvider"])

def embed(name):
    feat = fbank(load_wav(str(ROOT / "audio" / name))).unsqueeze(0).contiguous().numpy()
    import time
    now = time.time()
    re = sess.run(None, {"x": feat})
    t1 = time.time() - now
    t = re[0]
    re = re[0][0]
    print(f"time: {t1 * 1000} ms")
    return re

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

a = embed("speaker1_a_cn_16k.wav")
b = embed("speaker1_b_cn_16k.wav")
c = embed("speaker2_a_cn_16k.wav")

print("same", cosine(a, b))
print("diff", cosine(a, c))
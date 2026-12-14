import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "practice"))
sys.path.insert(0, str(ROOT / "python"))

from wav_to_fbank import fbank, load_wav

wav = load_wav(str(ROOT / "audio" / "speaker1_a_cn_16k.wav"))
sess = ort.InferenceSession(str(ROOT / "practice" / "onnx" / "campplus.onnx"), providers=["CPUExecutionProvider"],)

def pct(samples, p):
    return float(np.percentile(samples, p))

def bench(fn, warmup=10, runs=50):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return pct(samples, 50), pct(samples, 95)

def run_fbank():
    return fbank(wav)

feat = run_fbank()
x = feat.unsqueeze(0).contiguous().numpy()

def run_ort():
    return sess.run(None, {"x": x})

f50, f95 = bench(run_fbank)
o50, o95 = bench(run_ort)
print("fbank_ms", "p50", f50, "p95", f95)
print("ort_ms", "p50", o50, "p95", o95)
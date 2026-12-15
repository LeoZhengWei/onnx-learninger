import sys
from pathlib import Path

import numpy as np
from transformers import WhisperFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "campplus-sv" / "python"))
from fbank import load_wav

wav = load_wav(str(ROOT / "campplus-sv" / "audio" / "speaker1_a_cn_16k.wav")).numpy()

official = WhisperFeatureExtractor.from_pretrained("Qwen/Qwen3-ASR-0.6B")
mine = WhisperFeatureExtractor(
    feature_size=128,
    sampling_rate=16000,
    hop_length=160,
    n_fft=400,
)
kw = dict(sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors="np")
a = official(wav, **kw)
b = mine(wav, **kw)
fa = np.asarray(a["input_features"])
fb = np.asarray(b["input_features"])
print("official", fa.shape)
print("mine", fb.shape)
print("max_abs", float(np.max(np.abs(fa - fb))))
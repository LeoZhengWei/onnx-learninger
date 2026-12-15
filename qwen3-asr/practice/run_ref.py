import torch
from pathlib import Path
from qwen_asr import Qwen3ASRModel

ROOT = Path(__file__).resolve().parents[2]
wav = ROOT / "campplus-sv" / "audio" / "speaker2_a_cn_16k.wav"
out = Path(__file__).resolve().parent / "smoke.txt"

model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-0.6B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
    max_new_tokens=64,
)
fe = model.processor.feature_extractor
print("sample_rate", fe.sampling_rate)
print("feature_size", fe.feature_size)
print("hop_length", fe.hop_length)
print("n_fft", fe.n_fft)
print("extractor", type(fe).__name__)

results = model.transcribe(audio=str(wav), language="Chinese", context="")
out.write_text(results[0].text + "\n", encoding="utf-8")
print("text", results[0].text)
print("saved", out)
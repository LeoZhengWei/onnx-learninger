import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from qwen_asr import Qwen3ASRModel
from transformers import WhisperFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "campplus-sv" / "python"))
from fbank import load_wav

wav = load_wav(str(ROOT / "campplus-sv" / "audio" / "speaker1_a_cn_16k.wav")).numpy()
target = 16000 * 2
valid_samples = min(wav.shape[0], target)
if wav.shape[0] < target:
    wav = np.pad(wav, (0, target - wav.shape[0]))
else: 
    wav = wav[:target]

fe = WhisperFeatureExtractor.from_pretrained("Qwen/Qwen3-ASR-0.6B")
feat = fe(wav, sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors="np")
features = feat["input_features"].astype(np.float32)
print("input_features", features.shape)
print("extractor_mask_sum", int(feat["attention_mask"].sum()))
print("valid_samples", valid_samples)

T = features.shape[-1]

class AudioEncoderOnnx(torch.nn.Module):
    def __init__(self, tower, length):
        super().__init__()
        self.tower = tower
        self.length = length
    
    def forward(self, input_features):
        feature_lens = torch.tensor([self.length], dtype=torch.long, device=input_features.device)
        out = self.tower(input_features[0], feature_lens=feature_lens)
        return out.last_hidden_state

asr = Qwen3ASRModel.from_pretrained("/datastore2/.cache/huggingface/hub/models--Qwen--Qwen3-ASR-0.6B/snapshots/5eb144179a02acc5e5ba31e748d22b0cf3e303b0", dtype=torch.float32, device_map="cpu")
tower = asr.model.thinker.audio_tower.eval()
tower.config._attn_implementation = "eager"
wrapper = AudioEncoderOnnx(tower, T)
out_path = Path(__file__).resolve().parent / "encoder_2s.onnx"

import torch.nn.utils.rnn as rnn_utils

def pad_sequence_fixed(sequences, batch_first=False, padding_value=0.0, padding_side="right"):
    sequences = list(sequences)
    lengths = [int(seq.shape[0]) for seq in sequences]
    if len(set(lengths)) != 1:
        raise RuntimeError(f"chunk lengths differ: {lengths}")
    stacked = torch.stack(sequences, dim=0)
    return stacked if batch_first else stacked.transpose(0, 1)

rnn_utils.pad_sequence = pad_sequence_fixed

torch.onnx.export(
    wrapper,
    torch.from_numpy(features),
    str(out_path),
    input_names=["input_features"],
    output_names=["audio_embeddings"],
    opset_version=17,
    dynamo=False,
)

model = onnx.load(str(out_path))
counts = {}
for node in model.graph.node:
    counts[node.op_type] = counts.get(node.op_type, 0) + 1
for name in ["Range", "If", "Loop", "NonZero"]:
    print(name, counts.get(name, 0))
for item in model.graph.input:
    dims = []
    for dim in item.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.dim_value else dim.dim_param)
    print("onnx_input", item.name, dims)
print("saved", out_path)
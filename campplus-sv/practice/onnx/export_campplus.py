import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
print(Path(__file__).resolve())
print(ROOT)
p = sys.path.insert(0, str(ROOT / "third_party" / "campplus"))
print(p)
from speakerlab.models.campplus.DTDNN import CAMPPlus

def load_model():
    model = CAMPPlus(
        feat_dim=80,
        embedding_size=192,
        growth_rate=32,
        bn_size=4,
        init_channels=128,
        config_str="batchnorm-relu",
        memory_efficient=False,
    )
    state = torch.load(ROOT / "weights" / "campplus_cn_common.bin", map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model

def export_campplus():
    model = load_model()
    dummy = torch.randn(1, 200, 80)
    out = ROOT / "practice" / "onnx" / "campplus.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(out),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x"],
        output_names=["embedding"],
        dynamic_axes={"x": {0: "N", 1: "T"}, "embedding": {0: "N"}},
    )
    print("wrote", out)

def export_campplus_ncnn():
    model = load_model()
    dummy = torch.randn(1, 529, 80)
    out = ROOT / "practice" / "onnx" / "campplus_t529.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(out),
        dynamo=False,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x"],
        output_names=["embedding"],
    )
    print("wrote", out)

def main():
    export_campplus_ncnn()

if __name__ == "__main__":
    main()
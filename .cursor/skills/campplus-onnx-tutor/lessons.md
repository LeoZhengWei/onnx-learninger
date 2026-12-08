# CAM++ ONNX 课表

练习目录一律是 `campplus-sv/practice/`。命令的当前目录是 `campplus-sv/`。

## 第 1 课：输入和输出

弄清这张网吃什么、吐什么。不导出，不推理。

让学生读：

- `weights/config.yaml`
- `third_party/campplus/speakerlab/models/campplus/DTDNN.py` 里的 `CAMPPlus.forward`
- `audio/` 里三个 wav 的文件名

讲清楚三句话：`forward` 收到 `(N, T, 80)`，转置成 `(N, 80, T)`；时间维最后被 `StatsPool` 收掉；输出是 192 维 embedding，不是说话人编号。

提问：

1. `(N, T, 80)` 里每一维是什么？80 是从哪个配置项来的？
2. 为什么输出形状里没有 `T`？
3. 三条示例音频里，哪两条应该是同一个人？

## 第 2 课：导出一张动态图

让学生自己导出，并说出输入输出的名字和动态轴。

先确认 `weights/campplus_cn_common.bin` 存在。不存在就停下，告诉学生权重不在仓库里，不能继续导出。

让学生把下面抄到 `practice/export_campplus.py`。`load_model` 与 `python/export_onnx.py` 里的构造参数保持一致，不要改 `memory_efficient`。

```python
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "campplus"))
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

def main():
    model = load_model()
    dummy = torch.randn(1, 200, 80)
    out = ROOT / "practice" / "campplus.onnx"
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

if __name__ == "__main__":
    main()
```

运行：`python practice/export_campplus.py`

跑通的标志：生成 `practice/campplus.onnx`，终端打印该路径。

提问：

1. `dummy` 的形状是什么？它的第 1 维为什么可以不是将来真实语音的 `T`？
2. `dynamic_axes` 里 `embedding` 为什么只标了第 0 维？
3. 输入张量在文件里的名字是 `x` 还是 `input`？输出呢？

## 第 3 课：用学过的工具看图

用 ONNX 的检查和形状推理读刚刚导出的文件，不跑数值。

抄到 `practice/inspect_campplus.py`：

```python
import onnx
from onnx import shape_inference

model = onnx.load("practice/campplus.onnx")
onnx.checker.check_model(model)
inferred = shape_inference.infer_shapes(model)
g = inferred.graph
print("inputs:")
for i in g.input:
    print(" ", i.name, i.type.tensor_type.shape)
print("outputs:")
for o in g.output:
    print(" ", o.name, o.type.tensor_type.shape)
print("nodes", len(g.node))
print("first", g.node[0].op_type, "last", g.node[-1].op_type)
```

运行：`python practice/inspect_campplus.py`

跑通的标志：`check_model` 不抛异常；输入名 `x`，输出名 `embedding`；`x` 有三个维，其中两维是动态的；`embedding` 最后一维是 192。

提问：

1. 形状里的动态维在打印结果中长什么样？它对应 `dynamic_axes` 的哪个名字？
2. `checker` 通过，是否表示声纹余弦已经正确？
3. 这张图的节点是你在 `lesson/` 里用 `make_node` 一个个搭的，还是 `torch.onnx.export` 生成的？

## 第 4 课：ReferenceEvaluator 走一步

用 `onnx.reference.ReferenceEvaluator` 对一个假 fbank 做一次前向，并打开 `verbose`。只为看执行顺序，不作为部署结果。

抄到 `practice/ref_eval.py`：

```python
import numpy
import onnx
from onnx.reference import ReferenceEvaluator

model = onnx.load("practice/campplus.onnx")
sess = ReferenceEvaluator(model, verbose=1)
x = numpy.zeros((1, 50, 80), numpy.float32)
y = sess.run(None, {"x": x})[0]
print(y.shape, y.dtype)
```

运行：`python practice/ref_eval.py`

若整网太慢或某个算子没有参考实现，让学生把报错原文贴出来，再决定只看第 3 课的图，跳过数值执行。不要改成 ONNX Runtime 来假装这一课通过。

跑通的标志：打印 `(1, 192)` 和 `float32`。`verbose=1` 几乎没有中间日志。

提问：

1. `sess.run(None, {"x": x})` 里的 `None` 表示返回什么？
2. 把 `verbose` 改成 4 时，多出来的输出是最终 embedding，还是节点执行过程？
3. 为什么这一课的结果还不能拿来判断两条语音是不是同一个人？

## 第 5 课：InferenceSession

用 ONNX Runtime 跑同一个假输入。对照第 4 课：这里要序列化后的模型路径，并指定 `CPUExecutionProvider`。

抄到 `practice/ort_eval.py`：

```python
import numpy
import onnxruntime as ort

sess = ort.InferenceSession("practice/campplus.onnx", providers=["CPUExecutionProvider"])
print([i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
x = numpy.zeros((1, 50, 80), numpy.float32)
y = sess.run(None, {"x": x})[0]
print(y.shape)
```

运行：`python practice/ort_eval.py`

跑通的标志：输入名列表是 `['x']`，输出名列表是 `['embedding']`，结果形状 `(1, 192)`。全零 fbank 的向量没有声纹意义。

提问：

1. 创建会话时传的是 `ModelProto` 还是文件路径？`ReferenceEvaluator` 呢？
2. `providers` 在选择什么？这里为什么写 `CPUExecutionProvider`？
3. 把 `x` 换成 `(1, 80, 50)` 会怎样？这和 `forward` 里的 `permute` 有什么关系？

## 第 6 课：和 PyTorch 对拍

同一份随机 fbank，分别进 PyTorch 和 ONNX Runtime，看最大绝对误差。误差大约在 `1e-5` 这一量级才算这一课通过；大于 `1e-4` 先查是不是没加载同一套权重。

抄到 `practice/compare_pt_ort.py`：

```python
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_campplus import load_model

torch.manual_seed(0)
model = load_model()
x = torch.randn(1, 200, 80)
with torch.inference_mode():
    ref = model(x).numpy()
sess = ort.InferenceSession("practice/campplus.onnx", providers=["CPUExecutionProvider"])
got = sess.run(None, {"x": x.numpy()})[0]
print("max_abs", np.max(np.abs(ref - got)))
print("shapes", ref.shape, got.shape)
```

运行：`python practice/compare_pt_ort.py`

提问：

1. 最大绝对误差比的是哪个张量？形状是多少？
2. 为什么要固定 `manual_seed`，并且 PyTorch 和 Runtime 吃同一份 `x`？
3. 误差通过，是否说明任意两条语音的余弦阈值 0.31 已经验证过了？

## 第 7 课：语音到 fbank

ONNX 图不含特征提取。学生读 `python/fbank.py` 的 `load_wav` 和 `fbank`，再把一条 wav 变成 `x`。

抄到 `practice/wav_to_fbank.py`：

```python
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from fbank import fbank, load_wav

wav = load_wav(str(ROOT / "audio" / "speaker1_a_cn_16k.wav"))
feat = fbank(wav)
print("wav", tuple(wav.shape), "fbank", tuple(feat.shape), feat.dtype)
x = feat.unsqueeze(0).contiguous().numpy()
print("model input", x.shape)
```

运行：`python practice/wav_to_fbank.py`

跑通的标志：wav 是一维；fbank 是 `(T, 80)`；送给模型的 `x` 是 `(1, T, 80)`。`T` 大约是数百帧（这条音频约 3.7 秒，10 ms 一帧）。

提问：

1. `load_wav` 拒绝什么样的文件？
2. fbank 最后减去的均值是按每一帧减，还是按整句、每个 mel 维减？
3. 计时 embedding 时为什么不能把 fbank 的时间算进去？

## 第 8 课：判断是不是同一个人

两条语音各算一个 embedding，再算余弦。阈值用 0.31。

抄到 `practice/verify.py`：

```python
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from fbank import fbank, load_wav

sess = ort.InferenceSession(str(ROOT / "practice" / "campplus.onnx"), providers=["CPUExecutionProvider"])

def embed(name):
    feat = fbank(load_wav(str(ROOT / "audio" / name))).unsqueeze(0).contiguous().numpy()
    return sess.run(None, {"x": feat})[0][0]

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

a = embed("speaker1_a_cn_16k.wav")
b = embed("speaker1_b_cn_16k.wav")
c = embed("speaker2_a_cn_16k.wav")
print("same", cosine(a, b))
print("diff", cosine(a, c))
```

运行：`python practice/verify.py`

跑通的标志：同一人的余弦高于 0.31，不同人的余弦低于 0.31。参考量级是同一人约 0.69，不同人约 -0.08；学生的数应接近，不必逐位相同。

提问：

1. 余弦是在 192 维 embedding 上算的，还是在 fbank 上算的？
2. 0.31 是网络的一个输出，还是模型卡上另定的判定阈值？
3. 同一人的分数高于阈值、不同人的分数低于阈值，这两个条件各自挡住什么错误？

## 第 9 课：一个会话，两种长度

创建一次 `InferenceSession`，先后喂 `T=100` 和 `T=373` 的 fbank。观察输出的时间维没有变长。

抄到 `practice/two_lengths.py`：

```python
import numpy
import onnxruntime as ort

sess = ort.InferenceSession("practice/campplus.onnx", providers=["CPUExecutionProvider"])
for T in (100, 373):
    x = numpy.random.randn(1, T, 80).astype(numpy.float32)
    y = sess.run(None, {"x": x})[0]
    print("T", T, "y", y.shape)
```

运行：`python practice/two_lengths.py`

跑通的标志：两次都打印 `(1, 192)`，且只构造了一次会话。

提问：

1. 哪一维变了，哪一维被 `dynamic_axes` 允许变化？
2. 若导出时不给 `x` 标动态轴，第二次 `run` 会发生什么？
3. 输出的第 0 维叫 `N`。把输入改成 `(2, 100, 80)` 时，输出第 0 维应是多少？

## 第 10 课：部署时会话里有什么

读 `cpp/main.cpp` 里加载模型、填输入名、取输出的那一段，不要求学生编译。把部署时必须固定的四件事写进 `practice/NOTES.md`，自己写，不抄整份 C++。

四件事是：模型文件路径、执行提供者（CPU）、输入名 `x` 及其形状 `(N, T, 80)`、输出名 `embedding` 及其形状 `(N, 192)`。

让学生用自己的话写完后，把 `NOTES.md` 的内容贴回对话。导师只对照这四件，不替他改文件。

提问：

1. C++ 和 Python 是否必须各导出一张 ONNX？
2. fbank 应该放进 ORT 会话里面，还是会话外面？
3. 第 5 课的 `providers=["CPUExecutionProvider"]` 对应部署时的哪个选择？

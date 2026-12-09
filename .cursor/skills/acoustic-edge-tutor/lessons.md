# 声学端侧课表

声纹第 1–10 课的练习目录是 `campplus-sv/practice/`，命令的当前目录是 `campplus-sv/`。第 10 课通过之前不上 NCNN、RKNN、Jetson。

第 11 课起不再附整段脚本。上课时导师把这一课要用的片段放进对话，学生自己抄。下面只固定要弄清的事、跑通的标志和提问。数字没有写死的，用学生自己的输出，不许编阈值。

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

## 第 11 课：把时间拆开

同一条 wav，分别量 fbank 和 ORT 会话。预热 10 次，正式 50 次，各报 P50 和 P95。两段时间不准加在一起再叫模型延迟。

跑通的标志：笔记里有两行毫秒，输入就是第 8 课用过的那条 wav。

提问：

1. 为什么 fbank 的时间不能算进「这张 ONNX 变快了」？
2. 只报平均、不报 P50/P95，会把哪种抖动藏起来？
3. 预热的那 10 次为什么不进 P50？

## 第 12 课：声纹转 NCNN

把已经对上余弦的 ONNX 转成 NCNN，用同一份 fbank 算 embedding，再算三条 wav 的余弦。

跑通的标志：同一人仍高于 0.31，不同人仍低于 0.31。转换命令和 param/bin 路径写进笔记。

提问：

1. NCNN 推理时加载的是 `.onnx`，还是转换后的参数文件？
2. 输入形状仍是 `(1, T, 80)` 吗？若工具改了布局，哪一维是 mel？
3. 余弦还在阈值两侧，是否说明每一维绝对误差都和 ORT 一样小？

## 第 13 课：声纹转 RKNN FP16

在 x86 上用 rknn-toolkit2，`target_platform='rk3588'`，先 FP16。PC 仿真吃同一份 fbank，余弦对照 ORT。

跑通的标志：仿真余弦仍在阈值两侧。说明里有输入名、形状、`float_dtype`。不在板上装 toolkit。

提问：

1. toolkit2 和板上的 librknnrt 各在哪台机器上跑？
2. 这一步的校准数据为什么还用不上？
3. fbank 这次进了 RKNN 图里，还是仍在图外？

## 第 14 课：RK3588 上计时

把第 13 课的 `.rknn` 放到 RK3588，用 librknnrt 量推理 P50/P95。fbank 仍在 CPU，单独一行。

跑通的标志：表上有板端一行。余弦用板上输出再算一次，仍看 0.31。

提问：

1. 板上比 PC 仿真快，能否代替余弦检查？
2. 板端时间应该含 fbank 吗？
3. 这份 `.rknn` 为什么不能直接拿到 Jetson 上跑？

## 第 15 课：Jetson NX 上的第一组 GPU 数字

先让学生运行并贴出 `jetson_release`（或能区分 Xavier NX / Orin NX 的等效输出），以及 ORT 的 CUDA provider 是否可用。然后用 ORT CUDA FP16 跑同一份 fbank。

跑通的标志：笔记里有板子型号、CUDA/TensorRT 主版本、GPU 上的 P50/P95，余弦仍对照 ORT CPU 的黄金 embedding。这一课不生成 TensorRT engine。

提问：

1. Xavier NX 和 Orin NX 的 engine 为什么不能互换？这一课既然没建 engine，要防的是哪一步？
2. `providers` 里 CUDA 和 CPU 同时存在时，实际跑在哪个上面？你怎么从输出确认？
3. FP16 的余弦若仍过阈值，绝对误差变大说明什么已经变了、什么还没变？

## 第 16 课：声纹 INT8 的闸门

只在第 14 课 FP16 余弦成立之后做。校准集是多条语音的 fbank。量化后重算三条示例的余弦。

跑通的标志二选一，都算通过：同一人仍高于 0.31 且不同人仍低于 0.31，表上留下 INT8 行；或者同一人低于 0.31，撤回 INT8，笔记里留下失败时的余弦。

提问：

1. 校准集为什么是 fbank，不是 wav，也不是图片？
2. 绝对误差到了个位数，余弦仍过阈值，这次部署算通过还是算失败？按这一课的标志回答。
3. ASR 为什么这一月不跟着做 INT8？

## 第 17 课：ASR 先出参考文本

跑通 SenseVoice-Small 的 ONNX。写好 10 条场景短句和一份热词表，先用 5 条写出参考文本并存文件。确认采样率、fbank 和 CMVN。

跑通的标志：5 段文本、10 条文本和热词表都落盘。笔记里写明采样率、特征维数、归一化是这份模型自己的。

提问：

1. 这 5 段文本是黄金结果。后面换后端时要比的是文本，还是比 embedding？
2. CAM++ 的整句均值为什么不能直接用到 SenseVoice 上？
3. 热词表改变的是模型权重，还是解码或后处理？

## 第 18 课：ASR 的特征对齐

按第 17 课记下来的参数提 fbank，和官方特征比最大绝对误差。

跑通的标志：误差数字写进笔记。对不齐就停在这一课。

提问：

1. 你对的是网络输出，还是网络输入？
2. 窗长、移帧、预加重、归一化，哪几项和 CAM++ 不同？
3. 特征没对齐就去转 RKNN，板上的字错了应先查哪里？

## 第 19 课：固定长度，清点动态算子

用 Netron 或 ONNX API 列出 `Range`、`If`、`Loop`、`NonZero`。把 encoder 的时间维固定成导出时的帧数。

跑通的标志：算子清单，以及一份输入形状已经固定的 encoder ONNX。CTC 不进这张图。

提问：

1. 长度固定之后，短音频要补什么？补进去的帧参不参与解码，你准备怎么标？
2. `Range` 这类算子依赖的是输入的形状，还是输入里的数值？
3. 解码为什么这一课留在 CPU？

## 第 20 课：字错误率

ORT 上对锁死的 10 条场景短句做 CTC 解码，和参考文本算字错误率。再按热词表记命中了几条。

跑通的标志：无热词 CER、热词命中条数、10 条识别文本。这是 ASR 的黄金结果。

提问：

1. CER 的分子分母分别是什么？你这次用的单位是字还是词？
2. 热词命中率和 CER 为什么要分开记？热词变好时 CER 可能怎样？
3. 文本和参考一致，是否说明可以开始 INT8？对照计划回答。

## 第 21 课：ASR 转 NCNN 或留下算子名

整图转 NCNN。两天内转不通：把第一个失败算子和报错原文记下来，改为只转 encoder，解码仍用第 20 课的 CPU 实现。用同一 10 条音频对文本。

跑通的标志：10 条文本和 CER，以及「整图」或「只 encoder」的明确结论。

提问：

1. 文本和 ORT 不一致时，你先重转模型，还是先查 fbank？
2. 只转 encoder 之后，哪个数字还代表 NPU/NCNN，哪个数字代表 CPU？
3. 失败算子为什么要连节点名一起记？

## 第 22 课：ASR 上板

RKNN FP16 沿用第 21 课的结论，两天封顶。转不上 encoder 就改 Paraformer 分图。Jetson 用 ORT CUDA FP16 报整句 P50/P95。两端都用第 20 课的 10 条文本对照。

跑通的标志：ASR 表上有 ORT CPU 的 CER 和热词命中率，加上至少一个板端的整句延迟和对应 CER。没有 TensorRT 也算通过。

提问：

1. 板端 CER 变差，延迟行还能不能保留？条件是什么？
2. 这一课为什么仍然不做 ASR 的 INT8？
3. Jetson 上的 provider 你怎么证明不是悄悄落回了 CPU？

## 第 23 课：TTS 的黄金波形

用 CosyVoice2-0.5B。固定一句场景话术和一段参考音频，官方实现写出 24 kHz wav，并留下 speech token 和 CAM++ embedding。

跑通的标志：可播放的 wav。旁边写着采样率、文本、参考音频、token 和 embedding 的路径。

提问：

1. speech token 和 CAM++ embedding 在 Flow/HiFT 图内还是图外？
2. 这句文本和这段参考音频为什么要固定，不能每次换一句再比速度？
3. 黄金结果是梅尔谱、音色 embedding，还是波形？

## 第 24 课：RTF 和三段时间

对第 23 课这句，分开量文本前端或 LLM token、Flow、HiFT。RTF = 音频秒数 / 推理秒数。预热和次数与第 11 课相同。合成 wav 与参考音频再算一次 CAM++ 余弦。

跑通的标志：Flow、HiFT 的毫秒，只含这两段的 RTF，含文本前端的 RTF，以及一条音色余弦。

提问：

1. 只含 Flow+HiFT 的 RTF 和含 LLM 的 RTF，汇报「声码器变快」时要用哪一个？为什么两个都留？
2. 音色余弦为什么不套用声纹课的 0.31？
3. 把写文件的时间算进推理，会误伤哪种优化？

## 第 25 课：TTS 转 NCNN

先把 HiFT 转 NCNN，输入用第 23 课的特征，输出波形相对黄金 wav 算最大绝对误差，并听一遍这句还在不在。Flow 这一课不要求转成。

跑通的标志：误差数字、听感一句、NCNN 的推理 P50。转失败则停在报错原文，不换模型。

提问：

1. 最大绝对误差小，是否等于听感一定正常？你这一课还要求了什么？
2. 波形采样率和模型内部帧移，哪个决定 wav 头里的采样率？
3. 误差很大时，先查 token，还是先查 NCNN 的输入布局？

## 第 26 课：TTS 转 RKNN，允许拒绝

HiFT 转 RKNN FP16，PC 仿真对黄金波形。Flow 最多再试两天。失败就把第一个不支持的算子、节点名和报错原文写入说明，交付改记 NCNN。

跑通的标志：仿真误差一行，或一份拒绝记录。拒绝也算这一课通过。

提问：

1. 拒绝之后，RK3588 上这句语音靠哪个后端出波形？
2. 为什么不为了转 RKNN 去换一个扩散模型或零样本模型？
3. 仿真通过之后，板上还要补的是哪一个数？

## 第 27 课：TTS 上 Jetson

Jetson 上 Flow+HiFT 走 ORT CUDA FP16，报这两段的 RTF 和含文本前端的 RTF，并给相对黄金 wav 的最大绝对误差。板子是 Orin NX 且内存够，再记一列完整链路首包时间；Xavier NX 用第 23 课已经生成的 token，不加载 0.5B LLM。

跑通的标志：与第 24 课同一口径的两个 RTF，外加误差。听一遍。

提问：

1. RTF 小于 1 表示什么？
2. GPU 上的波形和 CPU 黄金 wav 对的是整段样本，还是梅尔谱？
3. 这一课仍不要求 TensorRT。什么条件下下个月才值得转 engine？

## 第 28 课：三张表，五句话

学生自己写一页：三个模型各五行，覆盖输入、输出、时间花在哪、现在用的后端、精度付了什么。数字必须能指回前面各课的笔记。讲不清的行删掉。

跑通的标志：学生把这一页贴回对话。导师只核对有没有黄金指标、时间有没有拆开、失败的算子在不在。不替他重写。

提问：

1. 三张表里，哪一行是黄金结果，哪一行是板端结果？
2. 声纹的 INT8 是留下了还是撤回了？依据是哪一个余弦？
3. ASR 或 TTS 若只有 NCNN、没有 RKNN，这句话应该怎么说才和笔记一致？

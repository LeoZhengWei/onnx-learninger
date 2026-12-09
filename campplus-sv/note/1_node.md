# CAMPPlus.forward()
## forward(x)，输入的维度是什么
x的维度是(N, T, 80)
N是这一批的语音条数，即为Batch数
T是这一条语音被切成了多少帧，fbank大约每10ms(帧移)取一帧，每帧25ms，返回形状是(T, 80)，语音越长，T越长。
## 为什么输出不再有T了
StatsPool沿着最后一维（时间）做了两件事后，把这一维消掉了
```py
def statistics_pooling(x, dim=-1, keepdim=False, unbiased=True, eps=1e-2):
    mean = x.mean(dim=dim)
    std = x.std(dim=dim, unbiased=unbiased)
    stats = torch.cat([mean, std], dim=-1)
```
每个通道在全部帧上变成一个均值和一个标准差，再拼起来。不管多少帧，最后每一条音频输出都是一个192特征量的向量

## 导出时
### dummy的形状是什么？第一维为什么可以不是将来的真实语音的T？
A: dummy 的形状是 (1, 200, 80)：1 条语音、200 帧、80 维 mel。这 200 只是导出时用来走一遍网络的例子。dynamic_axes 把 x 的第 1 维标成了 T，所以真正推理时可以换成别的帧数。
### dynamic_axes里embedding为什么指只标了第0维度？
A: embedding 只标第 0 维，因为那一维是 N，一次可以送多条语音。第 1 维固定是 192：StatsPool 已经把 T 收成每个通道的均值和标准差，输出里没有时间维可标。
### 输入张量在文件里的名字是x还是input?输出呢？
A: 输入名是 x，输出名是 embedding。

## ref_eval
### sess.run(None, {"x": x}) 里的 None 表示返回什么？
A: None表示返回所有的输出；
### 把 verbose 改成 4 时，多出来的输出是最终 embedding，还是节点执行过程？
A: 结点执行过程；

## ort
### 创建会话时传的是 ModelProto 还是文件路径？ReferenceEvaluator 呢？
A: InferenceSession 接收的是文件路径。ReferenceEvaluator 接收的是 onnx.load 得到的 ModelProto。
### providers 在选择什么？这里为什么写 CPUExecutionProvider？
A: providers 选择执行后端。这里的 CPUExecutionProvider 表示用 CPU 上的算子来算。
### 把 x 换成 (1, 80, 50) 会怎样？这和 forward 里的 permute 有什么关系？
换成 (1, 80, 50) 会对不上固定的最后一维 80。permute 已经导出成图里的第一个 Transpose，它在会话内部才发生，所以送进 run 的仍然是 (N, T, 80)。

## compare
### 最大绝对误差比的是哪个张量？形状是多少？
比的是两个 embedding，形状都是 (1, 192)。
### 为什么要固定 manual_seed，并且 PyTorch 和 Runtime 吃同一份 x？
manual_seed 让这份随机 fbank 可以复现。对拍真正要求的是 PyTorch 和 ONNX Runtime 吃同一份 x，比的才是同一次计算的差别。
### 误差通过，是否说明任意两条语音的余弦阈值 0.31 已经验证过了？
不能。这里只证明同一条随机输入上两边数值接近，没有两条真实语音，也没有和阈值 0.31 比过余弦。
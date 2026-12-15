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

## ncnn
### 1. NCNN 推理时加载的是 .onnx，还是转换后的参数文件？
A: NCNN推理时加载的是转换后的参数文件bin和param，bin文件存的是参数，param记录了各个层算子对应的配置信息；
### 2. 输入形状仍是 (1, T, 80) 吗？若工具改了布局，哪一维是 mel？这次实际送进去的帧数是多少？
A: 输入形状是（1，529，80），我不知道工具是否改动了布局，怎么看，实际送进去的帧数是529；
### 3. 余弦还在阈值两侧，是否说明每一维绝对误差都和 ORT 一样小？
A: 余弦还在 0.31 两侧，只能说明同一人和不同人仍然分得开，不能说明 192 维里每一维的绝对误差都和 ORT 一样小。

## rknn
### 1. Q: toolkit2 和板上的 librknnrt 各在哪台机器上跑？
A: toolkit2 在 x86 上做转换和 PC 仿真。librknnrt 在 RK3588 上跑。
### 2. Q: 这一步的校准数据为什么还用不上？
A: 这次是 FP16，build 里 do_quantization=False，关掉的是 INT8。校准数据是一组和输入同形状的样本，用来给 INT8 统计每层的数值范围。FP16 不用这份数据。
### 3. Q: fbank 这次进了 RKNN 图里，还是仍在图外？
A: 仍在图外。图只吃已经算好的特征，输入名是 x，形状是 (1, 529, 80)。

## rknn
### 安装环境
#### 1. rknntool-runtime
```sh
cd /data/program/rknn

wget -O rknn_toolkit_lite2-2.5.0-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl \
  https://ghfast.top/https://github.com/airockchip/rknn-toolkit2/raw/master/rknn-toolkit-lite2/packages/rknn_toolkit_lite2-2.5.0-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl

python -m pip install rknn_toolkit_lite2-2.5.0-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
```
#### 2. librknnrt.so
```sh
cd /data/program/rknn

wget -O librknnrt.so \
  https://ghfast.top/https://github.com/airockchip/rknn-toolkit2/raw/v2.5.0/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so

sudo cp librknnrt.so /usr/lib/librknnrt.so
sudo chmod 755 /usr/lib/librknnrt.so
```
### Q: 板上比 PC 仿真快，能否代替余弦检查？
A: 不能。时间变短只说明耗时变了。要判断是不是同一个人，还得用板上的 embedding 算余弦，再和 0.31 比。
### Q: 板端时间应该含 fbank 吗？
A: RKNN 推理那一行不含 fbank。fbank 在 CPU 上单独一行。端到端可以把两行相加，这个和不能叫成 NPU 变快了。
### Q: 这份 .rknn 为什么不能直接拿到 Jetson 上跑？
A: 它是给 RK3588 的 RKNPU 编译的。Jetson 上没有这块 NPU，librknnrt 也跑不起来。

## jetson
板子：Orin NX 16GB。CUDA 12.6，TensorRT 10.3。
providers：['CUDAExecutionProvider', 'CPUExecutionProvider']
CUDA FP16：P50 约 23.95 ms，P95 约 28.68 ms
cos_vs_cpu：0.999993
同一人：0.697（高于 0.31）
不同人：-0.050（低于 0.31）
### Q: Xavier NX 和 Orin NX 的 engine 为什么不能互换？这一课要防的是哪一步？
A: engine 是按当前这块 GPU 编译出来的文件，两块板的 GPU 不一样，文件不能拷来拷去。这一课的 providers 只有 CUDA 和 CPU。要防的是把 TensorrtExecutionProvider 写进这个列表：写进去之后，第一次 run 会在这块 Orin 上编译并生成 engine。
### Q: providers 里 CUDA 和 CPU 同时存在时，实际跑在哪个上面？怎么确认？
A: 跑在 CUDA 上。打印出来的 providers 第一个是 CUDAExecutionProvider，CPU 只是它后面的后备。
### Q: FP16 的余弦仍过阈值时，绝对误差变大说明什么变了、什么没变？
A: 变的是 CUDA FP16 和 CPU FP32 这两条 192 维向量的数值。没变的是它们和 0.31 的哪一侧：同一人仍高于阈值，不同人仍低于阈值。

## rknn int8
INT8：campplus_t529_int8.rknn
同一人：0.699（高于 0.31）
不同人：-0.017（低于 0.31）
结论：留下 INT8
### Q: 校准集为什么是 fbank，不是 wav，也不是图片？
A: 校准集必须和模型输入相同。这张图吃的是 fbank 得到的 (1, 529, 80)，所以校准文件是这个 feat。wav 还没变成这个形状，图片是视觉模型的输入。
### Q: 绝对误差到了个位数，余弦仍在阈值两侧，这次算通过还是失败？
A: 通过。这一课看的是同一人高于 0.31、不同人低于 0.31。绝对误差到个位数，不单独判失败。
### Q: ASR 为什么这一月不跟着做 INT8？
A: 这个月 INT8 只做声纹。ASR 这一月交的是字错误率和热词命中率，计划写明不做 INT8。
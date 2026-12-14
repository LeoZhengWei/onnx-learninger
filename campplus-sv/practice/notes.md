# deployment
## 声纹模型
1. 模型文件路径，onnx模型存放的位置
2. 执行提供者（CPU），该推理使用的后端加速器
3. 输入名x及其形状（N，T，80）
4. embedding及其形状（N，192）
## 压力测试
第 1 题和第 3 题对了。fbank 是进会话之前的特征时间，不能算进「ONNX 变快了」。预热那 10 次含有第一次执行时的准备，不代表后面的热推理，所以不进 P50。
第 2 题的方向反了。P95 不是用来消掉少量特别慢的那几次，它就是把这截慢尾巴亮出来的。想一下：50 次里大多数大约 12 毫秒，有 2 次到了 40 毫秒。平均数可能仍在 13 毫秒附近。只报这个平均数时，被藏住的是哪一种？
wav (59444,) fbank (370, 80) torch.float32
model input (1, 370, 80)
fbank_ms p50 0.3084865165874362 p95 0.3353132051415741
ort_ms p50 12.96274142805487 p95 13.077512918971479
## 模型转换
conda activate pnnx
``` ssh
pnnx practice/onnx/campplus_t529.onnx inputshape=[1,529,80]f32 fp16=1
param practice/pnnx/campplus_t529.ncnn.param
bin practice/pnnx/campplus_t529.ncnn.bin 
```

## jetson-orin-nx
### 结果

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
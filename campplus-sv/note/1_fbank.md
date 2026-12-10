# fbank
本笔记记录fbank从加载wav文件到提取wav文件中mel特征的全过程；
结合代码wav_to_fbank.py完成
## load_wav()
本函数读入一个wav文件的位置，转换为一个float32类型np数组，在返回时将所有帧除32768完成归一化，最后返回一个torch的tensor数组
## fbank
### 接收参数
· wav: torch.Tensor         对应wav文件的Tensor数组
· sample_rate: int = 16000  文件采样率
· num_mel: int = 80         需要的num_mel特征数
### 处理过程
#### 1. 预处理原始音频tensor
计算帧长和帧移动，然后按滑动窗口分帧，在整体上减去均值
```py
frame_len = int(sample_rate * 0.025)    # 帧长
frame_shift = int(sample_rate * 0.010)  # 帧移
frames = wav.unfold(0, frame_len, frame_shift).to(torch.float32)
frames = frames - frames.mean(dim=1, keepdim=True)
```
1. 帧长：一帧的采样点数量
2. 帧移：每一帧采样点的滑动窗口的距离，即下一帧距离上一帧的位置
3. frames按照帧长和帧移动进行滑动窗口处理原始tensor，变成一个(原始wav长度 / 160，400) -> (59444 / 160, 400) -> (370, 400) 的tensor
4. 将帧的所有采样点减去当前窗口的平均值，进行帧内去直流，消除0Hz附近能量
#### 2. 预加重、加窗
```py
pre = frames.clone()
pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
pre[:, 0] = frames[:, 0] - 0.97 * frames[:, 0]
n = torch.arange(frame_len, dtype=torch.float32)
window = torch.pow(0.5 - 0.5 * torch.cos(2.0 * math.pi * n / (frame_len - 1)), 0.85)
pre = pre * window
```
1. 第一个元素 * 0.03，后续每个元素减去左侧紧挨着的元素*0.97，只有第一个元素减去本身，预加重是一个一阶高通滤波器，把高通抬起来，让高低频能量更均衡，后续特征更稳定；这里pre也是(370, 400)
2. 计算窗口，先算出一条长度为400的权重povey窗window，广播乘到pre的每一帧上；后面的rfft会把这400点当成‘无限循环信号里面的一个周期’，分帧是强制切开，一帧的第一个点和最后一个点通常对不上，拼回去就会有一个台阶；加窗就是把两头压成0，拼乘周期信号时，两端都在0上相接，台阶消失。代价是频率分辨率变粗一点；真实频率会略微摊在相邻的FFT频点上。
#### 3. FFT与功率谱
```py
fft_len = 1
while fft_len < frame_len:
    fft_len *= 2
padded = torch.nn.functional.pad(pre, (0, fft_len - frame_len))
power = torch.fft.rfft(padded).abs.pow(2)[:, : fft_len // 2]
```
1. fft在长度为2的幂次时速度最快，故补tensor的长度到512后面补0，padded的维度变成（370，512）
2. 将补充到的padded进行rfft处理，每个点对应一个平吕，使用abs().pow(2)得到每个频率的能量，这就是线性功率谱;
3. power的维度为(370, 256)
#### 4. _mel_banks() 
梅尔滤波器组_mel_banks
##### 输入：
1. num_bins: int
2. fft_len: int
3. sample_rate: int
4. low_hz: float
5. high_hz: float
##### 返回：
1. torch.Tensor
##### 处理流程
使用HTK标准的公式，计算出一个mel_bank刻度出来
```py
num_fft_bins = fft_len // 2
if high_hz <= 0.0:
    high_hz = 0.5 * sample_rate
mel_low = 1127.0 * math.log(1.0 + low_hz / 700.0)
mel_high = 1127 .0 * math.log(1.0 + high_hz / 700.0)
mels = torch.linspace(mel_low, mel_high, num_bins + 2)
fft_bin_width = sample_rate / fft_len
fft_mels = 1127.0 * torch.log1p(torch.arange(num_fft_bins, dtype=torch.float32) * fft_bin_width / 700.0)
banks = torch.zeros(num_bins, num_fft_bins)
for i in range(num_bins):
    left, center, right = mels[i], mels[i+1], mels[i+2]
    up = (fft_mels - fft) / (center - left)
    down = (right - fft_mels) / (right - center)
    banks[i] = torch.clamp(torch.minimum(up, down), min=0.0)
return banks
```
1. 取FFT正频率侧的bin数量（和前面rfft取一般功率谱对应）
2. high_hz兜底：如果传入 <= 0，上限设为奈奎斯特频率sample_rate / 2
3. mel_low / mel_high，使用经典Mel公式，把起止Hz转到Mel感知尺度；
4. mels = torch.linspace(..., num_bins + 2) 在Mel轴上均匀生成num_bins + 2个点：每一个三角滤波器需要左端点，右端点，N个滤波器一共要N+2个瞄点。
5. fft_bin_width = sample_rate / fft_len
每个FFTbin对应的Hz宽度；然后把每一个FFT bin的频率也换算成Mel，存到fft_mels。
6. 循环构造三角窗
· left: 三角左端点（0）
· center: 三角顶点（1）
· right：三角右端点（0）
· up：上升沿斜率；
· down：下降沿斜率
· min(up, down)得到三角形状；
· clamp（min=0）：小于0的地方全部置0。
· 结果banks[i]就是第i个Mel滤波器在各个FFTbin上的权重
7. 返回的banks 为功率谱，大小为[80, 256]
##### 5. 功率谱 * Mel滤波器组，计算每个Mel通道的能量
```py
    eps = torch.finfo(torch.float32).eps
    feat = torch.log(torch.clamp(power @ _BANKS.T, min=eps))
    feat = feat - feat.mean(dim=0, keepdim=True)
    return feat.contiguous()
```
1. feat = power[370, 256] * _BANKS.T[256, 80] => [370, 80], 最小值取eps
2. feat = feat - feat.mean(dim=0, keepdim=True)
# 02 · 模型结构

配置文件：`configs/model/dystar-detr-s3-p2-simam.yaml`，共 33 层，`nc = 10`（VisDrone）。

## 2.1 Backbone：StarNet-S3

```yaml
[-1, 1, starnet_s3, [False]]
```

`StarNet(base_dim=32, depths=[2,2,8,4], mlp_ratio=4)`。stem 为 `ConvBN(3→32, k=3, s=2) + ReLU6`；每个 `Block` 由 7×7 depthwise 卷积与两条 1×1 分支逐元素相乘构成，激活为 ReLU6。`forward` 返回 `[stem, s0, s1, s2, s3]`，YAML 使用后四个。

| Stage | 结构 | 通道 | 深度 | 分辨率 |
|---|---|---|---|---|
| 0 | `ConvBN(k3,s2)` + 2× `Block` | 64 | 4 | 160×160 |
| 1 | `ConvBN(k3,s2)` + 2× `Block` | 128 | 8 | 80×80 |
| 2 | `ConvBN(k3,s2)` + 8× `Block` | 256 | 16 | 40×40 |
| 3 | `ConvBN(k3,s2)` + 4× `Block` | 512 | 32 | 20×20 |

四个阶段分别引出 P2 / P3 / P4 / P5，经 1×1 卷积统一到 256 通道（层 5–8）。

## 2.2 Neck：去 AIFI 的四尺度双向融合

原版 RT-DETR 的 hybrid encoder 由 AIFI 与 CCFM 组成。本模型整体移除 AIFI 与 P6，仅保留双向融合，decoder 直接消费四个尺度。

**Top-down 路径**

| 层 | 操作 | 输出 |
|---|---|---|
| 9–12 | `Upsample(×2) → Cat[9,6] → C3k2(256, n=3) → SimAM` | P4 |
| 13–16 | `Upsample(×2) → Cat[13,7] → C3k2(256, n=3) → SimAM` | P3 |
| 17–20 | `Upsample(×2) → Cat[17,8] → C3k2(256, n=3) → SimAM` | P2 |

**Bottom-up 路径**

| 层 | 操作 | 输出 |
|---|---|---|
| 21–24 | `Conv(256,k3,s2) → Cat[21,16] → C3k2(256, n=3) → SimAM` | P3 |
| 25–28 | `Conv(256,k3,s2) → Cat[25,12] → C3k2(256, n=3) → SimAM` | P4 |
| 29–32 | `Conv(256,k3,s2) → Cat[29,5] → C3k2(256, n=3) → SimAM` | P5 |

SimAM 共 6 个，固定在每次融合的末端（层 12 / 16 / 20 / 24 / 28 / 32），即送入 decoder 前的最后一步。

SimAM 计算（`ultralytics/nn/modules/block.py`）：

```
n = w·h − 1
y = (x − μ)² / (4·(Σ(x − μ)² / n + λ)) + 0.5
out = x · sigmoid(y)          λ = 1e-4
```

## 2.3 Decoder

```yaml
[[20, 24, 28, 32], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]
```

| 参数 | 值 |
|---|---|
| 输入尺度 | P2 / P3 / P4 / P5，各 256 通道 |
| 输入分辨率 | 160×160 / 80×80 / 40×40 / 20×20 |
| 总 token 数 | 25600 + 6400 + 1600 + 400 = 34000 |
| `num_queries` | 300 |
| `num_decoder_layers` | 3 |
| 注意力头数 | 8 |
| `d_ffn` | 1024 |
| `eval_idx` | −1 |
| `learnt_init_query` | False |
| 输出 | `[1, 300, 14]`（4 框坐标 + 10 类分数） |

`enc_output` 由四个尺度的特征经 `input_proj` 投影并展平后拼接而成；`TopK` 位于 encoder 输出端，按分数选取 300 个 token 作为 decoder 查询的初始位置参考。归一化方式：backbone 与 neck 使用 BatchNorm，decoder 使用 LayerNorm。

# 02 · 模型结构

模型定义集中在 `configs/model/dystar-detr-s3-p2-simam.yaml`（33 层）。本文按 YAML 层号逐段说明，并给出与导出图的对应关系。YAML 层号与 ONNX 节点前缀（`/model.N`）并不一一对应，图重写一律以“节点名 + 输出 shape”双重对齐，不依赖层号。

## 2.1 Backbone：StarNet-S3

```
starnet_s3 → StarNet(base_dim=32, depths=[2,2,8,4], mlp_ratio=4)
```

| 阶段 | 结构 | 输出通道 | stride | 分辨率 |
|---|---|---|---|---|
| stem | `ConvBN(3→32, k=3, s=2)` + `ReLU6` | 32 | 2 | 320×320 |
| stage 0 | `ConvBN(k=3, s=2)` + 2× `Block` | 64 | 4 | 160×160 |
| stage 1 | 同上 + 2× `Block` | 128 | 8 | 80×80 |
| stage 2 | 同上 + 8× `Block` | 256 | 16 | 40×40 |
| stage 3 | 同上 + 4× `Block` | 512 | 32 | 20×20 |

`Block` 的主体是 7×7 depthwise 卷积 + 两条 1×1 分支 + 逐元素 `Mul`，激活统一 `ReLU6`。`forward` 返回 `[stem, s0, s1, s2, s3]`，YAML 只用后四个（层 1–4）。

四个 `Conv(256, k=1)` adapter（YAML 层 5–8）把 512 / 256 / 128 / 64 统一到 256 通道：

```
层 5 ← stage3 (P5, 20×20)
层 6 ← stage2 (P4, 40×40)
层 7 ← stage1 (P3, 80×80)
层 8 ← stage0 (P2, 160×160)   # 关键层：P2 接入
```

`ReLU6` 在导出图中落为 `Clip(0, 6)`，对 INT8 友好——饱和点固定，不需要额外校准上限。

## 2.2 Neck：去 AIFI 的双向融合

```
Top-down（层 9–20）
  9  Upsample(nearest, ×2)      10 Concat([9, 6])     11 C3k2(256)   12 SimAM   → P4
 13  Upsample(nearest, ×2)      14 Concat([13, 7])    15 C3k2(256)   16 SimAM   → P3
 17  Upsample(nearest, ×2)      18 Concat([17, 8])    19 C3k2(256)   20 SimAM   → P2

Bottom-up（层 21–32）
 21  Conv(256, k=3, s=2)        22 Concat([21, 16])   23 C3k2(256)   24 SimAM   → P3
 25  Conv(256, k=3, s=2)        26 Concat([25, 12])   27 C3k2(256)   28 SimAM   → P4
 29  Conv(256, k=3, s=2)        30 Concat([29, 5])    31 C3k2(256)   32 SimAM   → P5
```

要点：

- **无 AIFI、无 P6**。原版 RT-DETR 的 hybrid encoder 由 AIFI + CCFM 组成，此处整体去掉，只保留双向融合，因此 decoder 直接消费 4 个尺度而不是 3 个。
- **C3k2(256)** 每个融合输出各一个，YAML 的 `n=3` 即每组 3 个 bottleneck，其余参数取实现默认值。
- **SimAM 共 6 个**，位置固定在每次融合的末尾（层 12/16/20/24/28/32），即“送 decoder 前的最后一步”。

SimAM 实现（`ultralytics/nn/modules/block.py:548`）：

```
n = w·h − 1
y = (x − μ)² / ( 4·( Σ(x − μ)² / n + λ ) ) + 0.5
out = x · sigmoid(y)
λ = 1e-4
```

μ 与 Σ 都在 H、W 两个空间轴上做全局归约，因此每个通道得到一个标量能量，整个模块没有可训练参数。导出图中这 6 个模块的前缀为 `/model.{8,12,16,20,24,28}`，与 YAML 层号不同——这是 GraphSurgeon 按子图顺序重命名的结果，图重写按 shape 对齐（160/80/40/20 分别对应 `.16/.20/.24/.28`）。

## 2.3 Decoder：RTDETRDecoder

YAML 末层写作 `[nc, 256, 300, 4, 8, 3]`，`parse_model` 插入 `ch` 后实际参数为：

| 参数 | 值 | 说明 |
|---|---|---|
| `nc` | 10 | VisDrone |
| `ch` | 4 × 256 | P2 / P3 / P4 / P5 |
| `hd` | 256 | 隐层维度 |
| `nq` | 300 | queries |
| `ndp` | 4 | 每 query 每层采样点数 |
| `nh` | 8 | 注意力头数 |
| `ndl` | **3** | decoder 层数 |
| `d_ffn` | 1024 | FFN 隐层 |
| `eval_idx` | −1 | 用最后一层输出算 loss / 导出 |
| `learnt_init_query` | False | 初始 query 为固定内容嵌入 |
| `nd` | 100 | denoising 组数，仅训练期；导出图不含 |
| `TopK` | 300 | 与 `nq` 相等，导出后为恒等选择 |

**token 总数**：

```
160² + 80² + 40² + 20² = 25600 + 6400 + 1600 + 400 = 34000
```

其中 P2 占 75.3%。这是 decoder 耗时（162–179 ms）远高于常规三尺度 RT-DETR（8400 token）的根本原因：自注意力的 query 数是 300 不变，但每个 decoder 层的**跨尺度采样**要在 34000 个位置上做 4 点双线性插值，共 8 头 × 300 query × 4 点 × 4 尺度。

## 2.4 导出后的关键 shape

| 名称 | shape | 说明 |
|---|---|---|
| `images` | `1×3×640×640` | 输入，fp32（编译后 int8） |
| `/model.16/Mul_1_output_0` | `1×256×160×160` | P2（SimAM 输出） |
| `/model.20/Mul_1_output_0` | `1×256×80×80` | P3 |
| `/model.24/Mul_1_output_0` | `1×256×40×40` | P4 |
| `/model.28/Mul_1_output_0` | `1×256×20×20` | P5 |
| `output0` / `pred_logits` | `1×300×14` | 前 4 为 `cxcywh`（归一化），后 10 为类别分数 |

`pred_logits` 中的类别分量已是 sigmoid 后的概率，板端直接与置信度阈值比较，不需要再做激活。

## 2.5 与基线的结构差异

| 项 | RT-DETR-R18 基线 | DyStar-DETR-S3 |
|---|---|---|
| 骨干 | ResNet-18 | StarNet-S3（depthwise + 逐元素乘） |
| 编码器 | AIFI + CCFM | 去 AIFI，纯双向融合 |
| 尺度 | P3/P4/P5（8400 token） | P2/P3/P4/P5（34000 token） |
| 注意力 | 无 | 6 × SimAM（无参） |
| 融合块 | CSPRepLayer | C3k2(256)，3 bottleneck |
| queries / 层数 | 300 / 3 | 300 / 3 |

结构改动的净效果见 `docs/07-accuracy.md`：AP +4.31、AP50 +5.59，代价是 token 数 ×4、单帧耗时上升。

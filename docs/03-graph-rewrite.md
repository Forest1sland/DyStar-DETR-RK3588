# 03 · ONNX 导出、A/B 切分与算子重写

## 3.1 导出约束

```
yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=False dynamic=False
```

| 约束 | 原因 |
|---|---|
| `opset=17` | RKNN 2.5.0 对 17 的支持最完整；18 的 `ReduceSum` 语义变化会破坏 SimAM 折叠的匹配。 |
| `simplify=False` | 图重写按固定节点名（`/model.15/Slice`、`/model.29/.../ReduceMean`）匹配。`onnxslim` 会融合/改名，匹配立刻失败。 |
| `dynamic=False` | decoder 的锚点与位置编码在导出时按 640×640 固化；动态轴会得到一个“能跑但全错”的图。 |

导出结果：`images [1,3,640,640] → output0 [1,300,14]`，817–820 节点（同源两次导出的差异），文件 64,400,309 B。

## 3.2 A/B 切分点

切分点的选择由**数据类型边界**决定，而不是按模块名切。

**Model A（`cut_prefix`）**

- 输入：`images`，`1×3×640×640`，编译后 int8。
- 输出：`spec.frontier` 四个张量。

| 名称 | shape | ONNX dtype | RKNN 运行时 dtype |
|---|---|---|---|
| `/model.16/Mul_1_output_0` | `1×256×160×160` | fp32 | int8，scale 0.0510027，zp −123 |
| `/model.20/Mul_1_output_0` | `1×256×80×80` | fp32 | int8，scale 0.051534，zp −123 |
| `/model.24/Mul_1_output_0` | `1×256×40×40` | fp32 | int8，scale 0.093022，zp −125 |
| `/model.28/Mul_1_output_0` | `1×256×20×20` | fp32 | **fp16**（运行时 scale=1 / zp=0，`shared=1`） |

`Mul_1` 正是每个 SimAM 的最后一乘（`out = x · sigmoid(y)`），所以切在它之后等价于切在“融合 + 注意力”之后、decoder 之前。

**Model B（`cut_decoder`）**

- 输入：4 路 `1×256×{160,80,40,20}`，fp16。C++ 不查询名称，按索引绑定。
- 输出：`1×300×14`，fp32。

## 3.3 生效的五项前缀重写

### (1) 空间统计折叠 — `graph/simam.py:fold_spatial_statistics`

导出的 SimAM 是一串通用算子，RKNN 会把它拆成多次全局归约。折叠后：

| 原节点 | 替换 | 说明 |
|---|---|---|
| `ReduceMean(axes=[2,3], keepdims=1)` | `GlobalAveragePool` | NPU 原生算子，一次完成 |
| `Pow(x, 2)` | `Mul(x, x)` | 去掉幂运算 |
| `ReduceSum(axes=[2,3])` | 删除 | 与上一步的池化合并 |
| `Div(total, area−1)` | `GlobalAveragePool(Mul)` × `area/(area−1)` | 池化给的是 `total/area`，乘修正因子还原无偏方差 |
| `Div_1(a, b)` | `Reciprocal(b)` + `Mul` | 为下一步的倒数替换留出接口 |

前置校验（不满足即抛错，不静默跳过）：7 个节点的算子类型、`axes == [2,3]`、`keepdims == 1`、幂指数为 2、`divisor == area − 1`、`ReduceSum` 只有一个消费者。

`area` 优先由 `mean.input[0]` 的静态 shape 得到；若导出器在 `Resize` 处丢了空间维，则回退到 `divisor + 1`，并要求输入 shape 全静态。

### (2) NPU 倒数近似 — `graph/simam.py:approximate_reciprocal`

INT8 除法在 SimAM 的分母上精度塌陷（分母动态范围跨越 4 个数量级），但直接用 `Div` 又会被工具链回退到 CPU。方案是**保留在 NPU 上但不用除法**：

```
x (1×1×1×256)
  → Reshape(1,1,1,256)
  → Conv(weight=24×1×1×1, bias=24)     # 24 段斜率/截距
  → Clip(0, 1)                          # 得到 24 个斜坡基函数
  → Conv(weight=1×24×1×1, bias=1)      # 加权求和 → 1/x 的初值
  → Newton ×2:  e ← e · (2 − x·e)
  → Reshape(1,256,1,1)
```

断点 `L_k = 4e-4 · 2^k`，`k = 0..24`，覆盖 `[4e-4, 6710.9]`；分段线性在每个断点上精确等于 `1/x`，段内为线性插值，两次 Newton 迭代把相对误差压到 1e-3 以下。`Clip(0,1)` 让每个基函数只在自身区间内非零，因此整个表达式只含 `Conv / Clip / Mul / Sub / Reshape`——全部是 NPU 原生算子。

替代选项（`--reciprocal direct`）保留精确 `Div` 并整体留在 FP16 SimAM 子图内，精度更高但慢。

### (3) 上采样前投影拆分 — `graph/neck.py:project_before_upsample`

Top-down 的三个融合点原本是：

```
Resize(low) ─┐
             ├─ Concat(256+256) ─ Conv(256→256, 1×1) ─ out
lateral ─────┘
```

640 通道的 `Concat` 在 NC1HWC2 下会产生非对齐的跨块搬运。改写为：

```
low     ─ Conv(weight[:, :256],   1×1) ─ Resize ─┐
                                                  ├─ Add ─ out
lateral ─ Conv(weight[:, 256:],   1×1) ──────────┘
```

低分辨率分支的卷积在**上采样之前**执行，计算量只有原来的 1/4；`Concat` 完全消失。三个融合点分别位于 `/model.{5,9,13}` 的 `Resize`、`/model.{6,10,14}` 的 `Concat`、`/model.{7,11,15}/cv1/conv/Conv`。

### (4) P2 投影拆解 — `graph/neck.py:split_p2_projection`

P2 的 1×1 投影输入是 `1×256` 与 4 段 `1×128` 的拼接（共 640 通道）：

```
Concat(5 段, 640ch) ─ Conv(640→256, 1×1)
```

改为五段分段卷积再累加，通道切分为 `0 / 256 / 384 / 512 / 640`：

```
branch0: Conv(feature[:,   0:256], weight[:,   0:256])  + bias
branch1: Conv(feature[:, 256:384], weight[:, 256:384])
branch2: Conv(feature[:, 384:512], weight[:, 384:512])
branch3: Conv(feature[:, 512:640], weight[:, 512:640])
out = ((branch0 + branch1) + branch2) + branch3
```

640 通道张量不再实体化。该 pass 依赖导出图保留 `/model.15/Slice` 与 `/model.15/Slice_1` 这对互补切片；若导出器已把 P2 分支折叠成单一 `Concat`，`split_p2_projection` 会明确报错（见 §3.6）。

### (5) 注意力重打包 — `graph/attention.py:repack_attention`

每个 decoder 层原先对四个尺度各做一次 `Slice → Reshape → Transpose(0,2,1)`，即 4 次 256×H×W 的整块搬运。改写为：

```
Transpose(0,2,3,1)  ×1        # 一次性转成 channel-last
Slice(axis=3)       ×4        # 四个尺度在最后一维上切片，天然连续
Reshape             ×4        # 回到 [H, C, N]
```

三层合计：大 Transpose 从 12 个降到 3 个（净减 9 个），采样偏移的 `Mul(0.5)` / `Div(4)` 折进 `MatMul`/`Add` 的常量（每层 2 处，共 6 处），四尺度加权求和改为逐尺度 `Slice → Mul → ReduceSum(axis=-1) → Add`（每层 1 处，共 3 处）。

## 3.4 Decoder 侧的三项重写

`graph/decoder.py` 提供三种模式，最终产物用的是 `reference`：

| 模式 | 改动 | 效果 |
|---|---|---|
| `reference` | 仅切分，不改图 | 最终 `decoder_fp16.rknn` 用的就是这一档 |
| `per-scale` | 每层 `value_proj` 的 GEMM 拆成每尺度一个 1×1 Conv（`kernel = weight[:, :, None, None]`）+ `Reshape([8, 32, size, size])` | 150q 上单帧 −12 ms |
| `folded` | 再把每尺度的 `input_proj` 1×1 权重折进 value 权重（`w @ w_prev`，bias `w @ b_prev + b`） | 150q 上再 −3 ms |

`--fold-box-logit` 把 bbox 头的 `Log(p / (1−p))` 链（`Sigmoid → Clip → Sub → Div → Clip → Clip → Log`）折叠成单个 `Clip(−bound, bound)`，`bound = log((1−ε)/ε)`；在两条裁剪尾之外，逆 sigmoid 恒等于 logit 本身，因此折叠只在被裁剪的尾部引入至多 `−log(1−ε)` 的偏差。

**这三项在 150q/2L 上做过 ONNX 级等价验证（`max|Δ| = 1.5e-7`），但最终 300q/3L 的 `decoder_fp16.rknn` 未应用**：该产物构建于重写脚本适配 300q 之前。

## 3.5 重写的验证方式

所有 pass 都遵循同一模式：**先校验结构，再改图，最后 `onnx.checker.check_model`**。校验失败抛 `ValueError`，绝不部分应用。

在 `artifacts/onnx/rtdetr_fp32_nogrid.onnx`（300q，64,734,078 B）上做过节点级比对——把重构后的 pass 与原脚本分别跑一遍，逐节点比较 `name|op_type|inputs|outputs` 的 SHA-256：

| Pass | 节点数 | 摘要 |
|---|---|---|
| `fold_spatial_statistics` | 1903 | 两侧一致，FP16 岛清单一致（6 个） |
| `cut_prefix`（`--reciprocal npu`，不含 P2 拆解） | 473 | 两侧一致 |
| `repack_attention`（`per_scale_sum=True`） | 1891 | 两侧一致，`changes = {transposes: 9, offsets: 6, stacks: 3}` |

## 3.6 已知的图结构差异

同一份权重用不同导出器/参数导出的两张图，P2 分支结构不同：

| 图 | `/model.15/Slice` | `--split-p2` |
|---|---|---|
| 150q/2L 导出（最终 Model A 的来源） | 存在 | 可用 |
| 300q/3L 导出（`rtdetr_fp32_nogrid.onnx`） | 不存在（已被折叠成单一 Concat） | 报错，需省略该参数 |

因此重现最终 Model A 时，必须使用保留 Slice 结构的那份导出；若手上只有 300q 导出，省略 `--split-p2` 后其余四项重写仍然生效，性能差异约 1 ms 量级。这一点在 `neck.py:split_p2_projection` 的入口处显式检查并给出可读错误，而不是抛 `KeyError`。

# 03 · ONNX 导出、模型切分与算子重写

## 3.1 导出约束

| 项 | 取值 | 原因 |
|---|---|---|
| opset | 17 | RKNN-Toolkit2 2.5.0 的算子集覆盖 |
| `simplify` | False | 图重写按固定节点名匹配，简化会融合并重命名节点 |
| `dynamic` | False | 全静态 shape，避免 RKNN 动态维度 |
| 输入 | `images [1,3,640,640]` fp32 | 导出后由量化配置折叠归一化 |
| 输出 | `[1,300,14]` | 4 框坐标 + 10 类分数 |

导出命令：

```bash
python -m dystar.cli export --config configs/model/dystar-detr-s3-p2-simam.yaml \
    --output artifacts/onnx/model.onnx
```

## 3.2 模型切分

切分点为四个 SimAM 输出，即 neck 送入 decoder 的四路特征：

| 张量 | 节点名 | Shape |
|---|---|---|
| P2 | `/model.16/Mul_1_output_0` | 1×256×160×160 |
| P3 | `/model.20/Mul_1_output_0` | 1×256×80×80 |
| P4 | `/model.24/Mul_1_output_0` | 1×256×40×40 |
| P5 | `/model.28/Mul_1_output_0` | 1×256×20×20 |

- **Model A**：输入至上述四个张量，1 输入 4 输出；
- **Model B**：以上述四个张量为输入，1 输出 `[1,300,14]`。

```bash
python -m dystar.cli split --source artifacts/onnx/model.onnx --output-dir artifacts/split
```

## 3.3 Model A 的四项重写

所有 pass 遵循同一流程：先校验结构，再改图，最后执行 `onnx.checker.check_model`。校验失败抛出 `ValueError`，不做部分应用。

### (1) SimAM 空间统计折叠

`graph/simam.py:fold_spatial_statistics`

| 原节点 | 替换 |
|---|---|
| `ReduceMean(axes=[2,3], keepdims=1)` | `GlobalAveragePool` |
| `Pow(x, 2)` | `Mul(x, x)` |
| `ReduceSum(axes=[2,3])` | 删除，与池化合并 |
| `Div(total, area−1)` | `GlobalAveragePool(Mul) × area/(area−1)` |
| `Div_1(a, b)` | `Reciprocal(b)` + `Mul` |

前置校验覆盖 7 个节点的算子类型、`axes == [2,3]`、`keepdims == 1`、幂指数为 2、`divisor == area − 1`、`ReduceSum` 单消费者。`area` 优先取自 `mean.input[0]` 的静态 shape，缺失时回退到 `divisor + 1`。

### (2) NPU 倒数近似

`graph/simam.py:approximate_reciprocal`

INT8 除法在 SimAM 分母上精度不足（分母动态范围跨越 4 个数量级），而 `Div` 会被工具链回退到 CPU。实现改为保留在 NPU、不使用除法：

```
x (1×1×1×256)
  → Reshape(1,1,1,256)
  → Conv(24×1×1×1, bias=24)      # 24 段斜坡基函数
  → Clip(0, 1)
  → Conv(1×24×1×1, bias=1)       # 初值
  → Newton ×2:  e ← e · (2 − x·e)
  → Reshape(1,256,1,1)
```

断点 `L_k = 4e-4 · 2^k`，`k = 0..24`，覆盖 `[4e-4, 6710.9]`；分段线性在每个断点精确等于 `1/x`，两次 Newton 迭代将相对误差压至 1e-3 以下。整个表达式只含 `Conv / Clip / Mul / Sub / Reshape`，全部为 NPU 原生算子。

### (3) 上采样前投影拆分

`graph/neck.py:project_before_upsample`

原结构：

```
Resize(low) ─┐
             ├─ Concat(512ch) ─ Conv(512→256, 1×1) ─ out
lateral ─────┘
```

改为：

```
low     ─ Conv(w[:, :256], 1×1) ─ Resize ─┐
                                           ├─ Add ─ out
lateral ─ Conv(w[:, 256:], 1×1) ──────────┘
```

低分辨率分支的卷积提前到上采样之前，计算量为原来的 1/4；640 通道 `Concat` 消除。三个融合点位于 `/model.{5,9,13}` 的 `Resize`、`/model.{6,10,14}` 的 `Concat`、`/model.{7,11,15}/cv1/conv/Conv`。

### (4) P2 投影拆解

`graph/neck.py:split_p2_projection`

P2 的 1×1 投影输入为 `1×256` 与四段 `1×128` 的拼接（共 640 通道）：

```
Concat(5 段, 640ch) ─ Conv(640→256, 1×1)
```

改为五段分段卷积后累加，通道切分为 `0 / 256 / 384 / 512 / 640`：

```
branch0: Conv(feature[:,   0:256], w[:,   0:256]) + bias
branch1: Conv(feature[:, 256:384], w[:, 256:384])
branch2: Conv(feature[:, 384:512], w[:, 384:512])
branch3: Conv(feature[:, 512:640], w[:, 512:640])
out = ((branch0 + branch1) + branch2) + branch3
```

640 通道张量不再实体化。该 pass 依赖导出图保留 `/model.15/Slice` 与 `/model.15/Slice_1` 这对互补切片。

## 3.4 重写验证

节点级比对在 300q 导出图上执行，逐节点比较 `name | op_type | inputs | outputs` 的 SHA-256：

| Pass | 节点数 | 结果 |
|---|---|---|
| `fold_spatial_statistics` | 1903 | 与参考实现一致，FP16 岛清单一致（6 个） |
| `cut_prefix` | 473 | 与参考实现一致 |

## 3.5 Decoder 图

Model B 使用 `reference` 模式：仅切分，不改图。`graph/decoder.py` 另提供 `per-scale` 与 `folded` 两种重写模式（逐尺度 `value_proj`、`input_proj` 权重折叠）以及 `--fold-box-logit`（bbox 头的逆 sigmoid 链折叠为 `Clip(−bound, bound)`，`bound = log((1−ε)/ε)`），用于进一步降低 decoder 计算量；当前交付产物为 `reference`。

# Ultralytics 侧修改点

本仓库不 vendor 整个框架。模型定义依赖一份基于 **Ultralytics 8.0.201** 的轻量定制分支；缺少这些修改，`configs/model/dystar-detr-s3-p2-simam.yaml` 无法被 `parse_model` 解析，导出的图也不具备可部署形状。

复现方式二选一：

1. 以 `ultralytics==8.0.201` 为基线，按下表在对应文件中补齐实现；
2. 直接使用你自己的定制分支，只把 `configs/`、`src/`、`runtime/` 接到本仓库。

无论哪种方式，导出的 ONNX 必须满足 `docs/03` §3.1 的约束（`opset=17`、`simplify=False`、`dynamic=False`）。

## 修改点

| 文件 | 修改内容 | 为什么部署侧依赖它 |
|---|---|---|
| `ultralytics/nn/backbone/starnet.py` | 新增 `StarNet` 与工厂函数 `starnet_s3`：`base_dim=32, depths=[2,2,8,4], mlp_ratio=4`；stem 为 `ConvBN(3→32,k3,s2)+ReLU6`；每个 `Block` 为 7×7 depthwise + 双 1×1 分支 + 逐元素 `Mul`；`forward` 返回 `[stem, s0, s1, s2, s3]` | 决定四个特征层的通道（64/128/256/512）与分辨率（160/80/40/20），即 Model A 的输出 shape |
| `ultralytics/nn/modules/block.py` | 新增 `class SimAM`（约第 548 行）：`e_lambda=1e-4`，`n = w·h − 1`，`y = (x−μ)²/(4(Σ(x−μ)²/n + λ)) + 0.5`，`out = x·sigmoid(y)` | 导出的 6 个 SimAM 子图是混合量化的 FP16 岛屿；公式一旦变化，`fold_spatial_statistics` 的节点匹配即失败 |
| `ultralytics/nn/modules/head.py` | `RTDETRDecoder` 支持 4 尺度输入（`ch` 为长度 4 的列表），`eval_idx=-1`，`learnt_init_query=False` | Model B 的输入个数、`d_ffn=1024`、输出 `[1,300,14]` 均由它决定 |
| `ultralytics/nn/modules/utils.py` | 导出期兼容性修改（原始 diff 未随仓库保留）。可观察的约束是：导出图不得出现秩 > 4 的中间张量 | RKNN 不接受秩 6 张量；不满足时编译期直接失败 |
| `ultralytics/nn/modules/transformer.py` | 导出期兼容性修改（同上）。可观察的约束是：注意力中的 `Transpose` 必须落在 `Reshape` 之前，使 `repack_attention` 能匹配到固定的 `Slice → Reshape → Transpose(0,2,1)` 模式 | 决定注意力重打包是否可用；不匹配时该 pass 会明确报错而非静默跳过 |

`utils.py` 与 `transformer.py` 的改动只影响导出图的结构，不改变训练数值。若使用自己的分支，请以“导出图满足上述两条约束”为准，而不是逐行比对。

## 与训练无关但需注意

- 模型 YAML 里的 `C3k2`、`SimAM` 必须在 `ultralytics/nn/tasks.py:parse_model` 的模块表中注册，否则加载时报 `KeyError`。
- `nc` 固定为 10（VisDrone）。换数据集时同步改 `configs/data/*.yaml` 与 `ModelSpec.num_classes`，后者会影响 `runtime` 的输出解析（`n_elems % (4+nc) == 0`）。
- 训练使用 `stretch=True` 的几何增广，这是运行时必须 `RTDETR_STRETCH=1` 的原因（见 `docs/07` §7.5）。

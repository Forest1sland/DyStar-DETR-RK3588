# Ultralytics 侧修改点

本仓库不包含完整的训练框架。模型定义依赖一份基于 `ultralytics==8.0.201` 的定制分支；`configs/model/dystar-detr-s3-p2-simam.yaml` 需要以下模块与导出行为才能被 `parse_model` 解析并生成可部署的图。

## 修改点

| 文件 | 修改内容 | 部署侧依赖 |
|---|---|---|
| `ultralytics/nn/backbone/starnet.py` | 新增 `StarNet` 与工厂函数 `starnet_s3`：`base_dim=32`、`depths=[2,2,8,4]`、`mlp_ratio=4`；stem 为 `ConvBN(3→32, k3, s2) + ReLU6`；每个 `Block` 为 7×7 depthwise + 双 1×1 分支 + 逐元素 `Mul`；`forward` 返回 `[stem, s0, s1, s2, s3]` | 决定四个特征层的通道（64/128/256/512）与分辨率（160/80/40/20），即 Model A 的输出 shape |
| `ultralytics/nn/modules/block.py` | 新增 `class SimAM`：`e_lambda=1e-4`，`n = w·h − 1`，`y = (x−μ)²/(4(Σ(x−μ)²/n + λ)) + 0.5`，`out = x·sigmoid(y)` | 6 个 SimAM 子图是混合量化的 FP16 岛；公式变化会使 `fold_spatial_statistics` 的节点匹配失败 |
| `ultralytics/nn/modules/head.py` | `RTDETRDecoder` 支持 4 尺度输入（`ch` 为长度 4 的列表），`eval_idx=-1`，`learnt_init_query=False` | 决定 Model B 的输入个数、`d_ffn=1024` 与输出 `[1,300,14]` |
| `ultralytics/nn/modules/utils.py` | 导出兼容：图中不得出现秩大于 4 的中间张量 | RKNN 不接受秩 6 张量，编译期会直接失败 |
| `ultralytics/nn/modules/transformer.py` | 导出兼容：注意力中的 `Transpose` 位于 `Reshape` 之前 | `repack_attention` 依赖固定的 `Slice → Reshape → Transpose(0,2,1)` 模式 |

`utils.py` 与 `transformer.py` 的修改只影响导出图结构，不改变训练数值。使用其他分支时，以“导出图满足上述两条约束”为准。

## 注册与配置

- `C3k2`、`SimAM` 需在 `ultralytics/nn/tasks.py:parse_model` 的模块表中注册。
- `nc` 固定为 10（VisDrone）。更换数据集时同步修改 `configs/data/*.yaml` 与 `ModelSpec.num_classes`；后者影响运行时输出解析（`n_elems % (4+nc) == 0`）。
- 训练使用 `stretch=True` 的几何变换，运行时必须启用 `RTDETR_STRETCH=1`。

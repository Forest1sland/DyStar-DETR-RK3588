# 04 · RKNN 编译与混合量化

## 4.1 工具链

| 组件 | 版本 |
|---|---|
| rknn-toolkit2 | 2.5.0 |
| librknnrt（板端） | 2.5.0 |
| NPU driver | 0.9.8 |
| 目标平台 | rk3588 |

`runtime/include/rknn_api.h` 为 2.3.2 头文件，仅用于编译期符号声明；链接与运行均使用 2.5.0。2.3.2 的运行时没有 GPU 版 `GridSample`，链接旧库会使 decoder 回退 CPU。

## 4.2 Model A：混合量化

### 配置

| 参数 | 值 |
|---|---|
| `target_platform` | `rk3588` |
| `mean_values` | `[[0, 0, 0]]` |
| `std_values` | `[[255, 255, 255]]` |
| `optimization_level` | 3 |
| `quantized_dtype` | `w8a8` |
| `quantized_method` | `channel` |
| `custom_string` | `dystar-v1` |

选用 `w8a8` 与 per-channel 尺度：StarNet 的 depthwise / pointwise 卷积各输出通道激活范围差异显著，per-tensor 尺度会造成明显精度损失。`optimization_level=3` 在该图上安全，因为 Model A 无动态 shape、无 `GridSample`。

### 混合精度清单

| 子图 | 位置 | 精度 |
|---|---|---|
| SimAM ×6 | 层 12 / 16 / 20 / 24 / 28 / 32 的完整子图 | FP16 |
| P5 通路输出 | 层 32 输出，256×20×20 | FP16 |
| 其余全部算子 | backbone、neck 卷积与融合 | INT8 |

SimAM 的输出是 sigmoid 门控并逐元素乘回特征图，门控量化到 8 bit 会使小幅激活归零。6 个子图通过 `hybrid_quantization_step1(custom_hybrid=...)` 声明为 FP16 岛，每个岛以该子图的输入张量与输出张量成对指定。

### 校准

| 项 | 值 |
|---|---|
| 校准集 | VisDrone 训练集图像，32 张 |
| 输入处理 | toolkit 读取原图并拉伸至 640×640，套用上述 mean / std |
| `proposal` | False |

```bash
python -m dystar.cli compile-prefix --source artifacts/split/prefix.onnx \
    --output artifacts/prefix_hybrid.rknn --calib dataset/images --calib-count 32
```

编译分两步：`hybrid_quantization_step1` 产出 `prefix.model / prefix.data / prefix.quantization.cfg`，`hybrid_quantization_step2` 完成编译并导出 `.rknn`。产物缺失时构建脚本抛出 `RuntimeError`。

## 4.3 Model B：FP16

| 参数 | 值 |
|---|---|
| `target_platform` | `rk3588` |
| `optimization_level` | 0 |
| `op_target` | `{"GridSample": "gpu", "Mul": "npu"}` |
| `disable_rules` | `["squeeze_nd_mul", "fuse_mul_into_gemm"]` |
| `do_quantization` | False |
| `custom_string` | `dystar-v1` |

不设 `mean_values` / `std_values`：Model B 的输入是 256 通道特征，不是图像。

`op_target` 将 4 点双线性采样交给 Mali-G610（OpenCL），注意力权重乘法保留在 NPU。INT8 `GridSample` 无 kernel，工具链会回退 CPU 或展开为 `Gather/Scatter` 链；整体 INT8 量化的 decoder 在当前工具链下不可运行。两项 `disable_rules` 阻止工具链改变张量秩，保证交接层可以按固定布局解析。

```bash
python -m dystar.cli compile-decoder --source artifacts/split/decoder.onnx \
    --output artifacts/decoder_fp16.rknn
```

## 4.4 版本一致性

两个模型写入相同的 `custom_string`（`dystar-v1`）。运行时启动时读取 `RKNN_QUERY_CUSTOM_STRING` 并比较，不一致即拒绝启动，避免 A/B 版本错配导致的静默错误输出。

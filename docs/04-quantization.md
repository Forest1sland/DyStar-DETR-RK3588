# 04 · RKNN 编译、异构调度与混合量化

## 4.1 版本矩阵

| 组件 | 版本 | 位置 |
|---|---|---|
| `rknn-toolkit2` | 2.5.0 | x86_64 Linux 编译机 |
| `librknnrt` | 2.5.0 | 板端 `/usr/lib/librknnrt.so` |
| `librga` | 1.10.1 | 板端 `/usr/lib/aarch64-linux-gnu/librga.so` |
| OpenCL | Mali 驱动 shim | 板端 `$HOME/opencl_shim`（`LD_LIBRARY_PATH` 必须包含） |
| 内核 / 系统 | Debian 12, ROCK 5B | — |

`runtime/CMakeLists.txt` 显式把运行时指向系统库：

```cmake
set(RKNN_RT_LIB "/usr/lib/librknnrt.so" CACHE FILEPATH "RKNN runtime library")
```

原因：仓库里 vendored 的 `include/rknn_api.h` 对应 2.3.2，而 2.3.2 的运行时**没有 GPU 版 GridSample**；若链接到它，decoder 会静默回退 CPU 并慢一个数量级。头文件可以旧，库必须是 2.5.0。

## 4.2 Model A 编译参数

`src/dystar/build/prefix.py:compile_prefix`

```python
rknn.config(
    target_platform   = "rk3588",
    mean_values       = [[0, 0, 0]],
    std_values        = [[255, 255, 255]],
    optimization_level= 3,
    quantized_dtype   = "w8a8",
    quantized_method  = "channel",
    custom_string     = "dystar-v1",
)
# disable_rules 未设置；op_target 未设置
```

| 参数 | 取值 | 理由 |
|---|---|---|
| `mean/std` | `0 / 255` | 与运行时的 `x/255` 归一化一致，使量化零点落在 int8 的 −128 |
| `optimization_level` | 3 | prefix 无动态 shape、无 GridSample，可放心让工具链激进融合 |
| `quantized_dtype` | `w8a8` | 权重与激活都量化 |
| `quantized_method` | `channel` | 逐输出通道；StarNet 的 depthwise/pointwise 通道间动态范围差异极大，per-tensor 会明显掉点 |
| `custom_string` | `dystar-v1` | A/B 版本锁，运行时不匹配即拒绝启动 |

编译流程（两阶段，中间产物必须落盘）：

```
load_onnx("prefix.onnx")
  → hybrid_quantization_step1(dataset="calibration.txt",
                              proposal=False,
                              custom_hybrid=fp16_blocks)
      ⇒ prefix.model / prefix.data / prefix.quantization.cfg
  → hybrid_quantization_step2("prefix.model", "prefix.data", "prefix.quantization.cfg")
  → export_rknn("prefix_hybrid.rknn")
```

`proposal=False` 表示不使用工具链的建议混合精度列表，FP16 岛屿完全由 `fold_spatial_statistics()` 返回的 6 个 `[首张量, 末张量]` 区间决定。

产物：`prefix_hybrid.rknn`，16.1 MB，运行时 build id `dystar-v1`。

## 4.3 混合精度清单（结构化核对）

`prefix.quantization.cfg` 只有两个顶层段：`custom_quantize_layers`（143 行）与 `quantize_parameters`（7319 行）。

`custom_quantize_layers` 中的 **142 个张量全部为 `float16`**，且全部落在 6 个 SimAM 模块内：

| 模块（ONNX 前缀） | 分辨率 | FP16 张量数 |
|---|---|---|
| `/model.8` | 160×160 | 22 |
| `/model.12` | 80×80 | 24 |
| `/model.16` | 160×160 | 25 |
| `/model.20` | 80×80 | 25 |
| `/model.24` | 40×40 | 23 |
| `/model.28` | 20×20 | 23 |
| **合计** | | **142** |

覆盖的张量形如 `ReduceMean/pool_2conv0`、`ReduceMean_output_0`、`Sub_output_0`、`Pow_output_0`、`Div/pool_2conv0`、`Mul_output_0`——即整个方差/归一化子图，与 `docs/03` 中折叠后的算子一一对应。

**`/model.0`（StarNet 骨干）不在 `custom_quantize_layers` 中**，其全部张量由 `quantize_parameters` 以 int8（逐层/逐通道）量化。

结论：**Model A = INT8 w8a8 卷积 + 6 个 SimAM 子图 FP16 + P5 输出 FP16**。

需要区分“子图内 FP16”与“图输出 FP16”：SimAM 子图内部按 FP16 执行，但它作为图输出时，P2–P4 会被重新量化成 INT8（因此有 `scale=0.05` 这类量化参数），只有 P5 保留 FP16 直通。板端实际观测到的量化参数与之一致：

```
feat0 256x160x160  scale=0.0510027 zp=-123  (6,553,600 B)
feat1 256x80x80    scale=0.051534  zp=-123
feat2 256x40x40    scale=0.093022  zp=-125
feat3 256x20x20    scale=1         zp=0     (FP16 直通，FD 共享)
feat bytes=8,929,280
```

## 4.4 Model B 编译参数

`src/dystar/build/decoder.py:compile_decoder`

```python
rknn.config(
    target_platform    = "rk3588",
    optimization_level = 0,
    op_target          = {"GridSample": "gpu", "Mul": "npu"},
    disable_rules      = ["squeeze_nd_mul", "fuse_mul_into_gemm"],
    custom_string      = "dystar-v1",
)
rknn.build(do_quantization=False)
```

| 参数 | 取值 | 理由 |
|---|---|---|
| `optimization_level` | 0 | 实测 `3` 反而把 decoder 从 183 ms 拖到 205 ms：更激进的融合引入了额外的 layout 转换 |
| `op_target` | `GridSample → gpu` | 4 点双线性采样在 NPU 上无原生实现，交给 Mali GPU |
| `op_target` | `Mul → npu` | 注意力权重的逐元素乘留在 NPU，避免与 GPU 之间来回搬 |
| `disable_rules` | `squeeze_nd_mul` | 阻止工具链改 4D 乘法的秩，否则交接层的 NC1HWC2 布局不再成立 |
| `disable_rules` | `fuse_mul_into_gemm` | 同上：融合后张量形状变化，C++ 侧按 `n_elems % 14` 识别输出会失配 |
| `do_quantization` | `False` | 见下 |

**为什么 decoder 不量化：**

1. `GridSample` 没有 INT8 kernel。工具链要么回退 CPU，要么展开成 `Gather/Scatter` 链——后者实测 787/831 ms，比 FP16 慢 4–5 倍。
2. 全 `w8a8` decoder 能编译成功，但 `rknn_run` 时崩溃：`std::out_of_range: map::at`。原因是注意力掩码与多尺度偏移共享了无法调和的量化参数。
3. GPU 版 GridSample 若数值偏差过大同样不可用：早期把 GridSample 整体放 GPU 后，输出 `mean|Δ| = 0.45`，分数塌陷；最终配置通过 `Mul → npu` 把权重乘法留在 NPU 才恢复。

产物：`decoder_fp16.rknn`，15.6 MB，纯 FP16、未量化。

## 4.5 校准集

`src/dystar/build/calibration.py:write_calibration_list`

- 来源：`datasets/VisDrone2019-DET-train/images/*.jpg`
- 抽样：`np.linspace(0, N−1, count)` 等距取 32 张。VisDrone 的帧是时序连续的，取前 N 张会只校准到一条序列，激活范围偏移。
- 分辨率：按**原始分辨率**写入清单，由工具链缩放到 640×640（stretch），与线上 `RTDETR_STRETCH=1` 完全一致。这是量化后精度没有塌陷的前提——若校准用 letterbox 而线上用 stretch，输入分布就错位了。

## 4.6 编译期失败与放弃的配置

| 配置 | 结果 |
|---|---|
| decoder 全 INT8 `w8a8` | 编译通过，`rknn_run` 崩溃（`map::at`） |
| decoder `optimization_level=3` | 183 → 205 ms，退化 |
| `build_int8h.py` 的 `custom_hybrid` 变体 | 工具链拒绝 |
| 640×384 输入的 prefix | `--split-p2-projection` 报 `KeyError: '/model.15/Slice'`（新导出图无该结构） |
| GridSample 用 Gather 复刻 | 787 / 831 ms |

这些配置的脚本与日志作为负结果保留在项目历史中，不进入本仓库主线。

# 05 · 板端 C++ 部署、零拷贝与底层优化

## 5.1 环境与编译配置

```cmake
set(CMAKE_CXX_STANDARD 17)
add_compile_options(-fopenmp -O3 -Wall -Wno-unused-parameter -Wno-unused-variable)
add_compile_definitions(RTDETR_INPUT_SIZE=640)

target_link_libraries(rtdetr_pipeline
    /usr/lib/librknnrt.so            # 2.5.0，必须覆盖 vendored 的 2.3.2
    /usr/lib/aarch64-linux-gnu/librga.so
    drm pthread gomp dl m ${OpenCV_LIBS})
```

| 依赖 | 用途 |
|---|---|
| `librknnrt 2.5.0` | 唯一带 GPU GridSample 的运行时 |
| `librga 1.10.1` | 硬件缩放 + 色彩空间转换 |
| `libdrm` | `CREATE_DUMB` / `MAP_DUMB` 分配可被 RGA 与 NPU 共享的缓冲 |
| `gomp` + `-fopenmp` | 交接层的通道并行反量化（15.3 ms → 3.7–4.6 ms） |
| `opencl_shim`（运行时） | Mali OpenCL 入口，缺失则 GridSample 回退 CPU |

`-fopenmp` 与 `gomp` 在原工程里是用 `sed` 注入的，本仓库已固化进 `CMakeLists.txt`。

**锁频**：压测前**必须**锁频，否则所有数字都不可复现。只把 CPU governor 设成 `performance` 是不够的——Mali 与 NPU 走 devfreq，默认 `simple_ondemand` / `rknpu_ondemand`，空载停在 300 MHz（Mali 上限 1.0 GHz），单帧均值会被放大 1.49×。

本 BSP 内核的 devfreq 节点**没有** `userspace` governor 和 `set_freq`，所以通行的「切 userspace 再写频率」写法会静默失败。可靠做法是把 `min_freq` 抬到 `max_freq`：

```bash
sudo scripts/lock_freq.sh once     # 锁频，返回后开始压测
sudo scripts/lock_freq.sh restore  # 复原为 ondemand / 300 MHz 下限
```

锁频成功时脚本会打印每个节点的 `min_freq` 与 `cur_freq`（均应为 1000000000）。锁频脚本不参与编译。

## 5.2 输入预处理

`runtime/src/rga_utils.cc` + `runtime/src/drm_alloc.cc`

```
cv::Mat(BGR, 任意尺寸)
   → RGA imresize   （RTDETR_STRETCH=1：直接拉伸到 640×640；
                      否则：等比缩放 + 居中补零）
   → RGA imcvtcolor （BGR → RGB）
   → DmaBuffer（行 stride 按 64 B 对齐）
```

- `DmaBuffer` 由 `DRM_IOCTL_MODE_CREATE_DUMB` + `MAP_DUMB` + `mmap` 获得；`heap=true` 时退化为 `malloc`（无 DRM/PRIME），**默认即 heap**，只有 `RTDETR_DST=dma` 才走 DMA 堆。
- letterbox 模式下，画布尺寸/偏移（`last_w/h/l/t`）变化时用 `memset` 清零，避免上一帧的残留像素被当作 padding。
- RGA 失败自动回退 OpenCV CPU 实现，并计入 `cpu_fallback_frames` 计数。

**输入并非零拷贝。** `split_detector.cc:infer()` 的第一段是：

```cpp
const uint8_t* s = (const uint8_t*)input->ptr;
uint8_t* d = (uint8_t*)a_in_mem_->virt_addr;
for (size_t i = 0; i < n; ++i) d[i] = (uint8_t)(s[i] ^ 0x80u);   // n = 640*640*3
```

每帧固定 **1,228,800 B** 的拷贝 + 符号位翻转。原因：RGA 只产出 uint8，而 RKNN 输入要求 int8 且 `zp = −128`，`x ^ 0x80` 正好等价于 `x − 128`。循环可被编译器自动向量化，但拷贝本身省不掉——这是当前唯一一处“可以省但没省”的全图搬运。

## 5.3 A → B 交接层

`runtime/src/split_detector.cc`

### 初始化

1. 查询 Model A 的原生输出属性，用 `is_dense_packed()` 校验是否稠密打包：
   - INT8：`dims = [1, C/16, H, W, 16]`，1 B/元素；
   - FP16：`dims = [1, C/8, H, W, 8]`，2 B/元素。
2. 四路输出全部满足才绑定原生内存（`rknn_create_mem` + `rknn_set_io_mem(pass_through=1)`）；任一路不满足则整体回落 `rknn_outputs_get` + `dequant_nchw()`。
3. Model B 的四个输入逐个 `rknn_set_io_mem`。

### 运行时同步点

```
rknn_run(A)
  → for each output: rknn_mem_sync(A, out, FROM_DEVICE)     # 逐输出，非批量
  → 交接
  → rknn_run(B)
  → rknn_outputs_get(B, want_float=1)
```

`FROM_DEVICE` 必须在 `rknn_run` 返回之后、CPU 读取之前；`TO_DEVICE` 必须在 CPU 写完 Model B 输入之后、`rknn_run(B)` 之前。

### 当 Model A 同时输出 INT8 与 FP16 时，交接代码如何分别处理

这是整条链路唯一按 dtype 分叉的地方，分叉依据是**原生属性**而不是张量名或索引：

```cpp
for (int i = 0; i < a_out_; ++i) {
    if (packed && a_native_out_[i].type == RKNN_TENSOR_FLOAT16) {
        rknn_mem_sync(b_ctx_, b_in_mem_[i], RKNN_MEMORY_SYNC_TO_DEVICE);
        continue;                                  // ① FP16：零拷贝直通
    }
    const float scale = a_out_attrs_[i].scale;
    const float bias  = -(float)a_out_attrs_[i].zp * scale;
    __fp16* dst = (__fp16*)b_in_mem_[i]->virt_addr;
    if (packed) {
        dequant_packed(src, dst, H, W, C, scale, bias);   // ② INT8：NEON 反量化
        rknn_mem_sync(b_ctx_, b_in_mem_[i], RKNN_MEMORY_SYNC_TO_DEVICE);
    } else {
        dequant_nchw(a_out_raw_[i].data(), dst, H, W, C, scale, bias);
    }
}
```

**① FP16 路（P5，20×20）**

- 初始化阶段：`b_in_mem_[i] = rknn_create_mem_from_fd(b_ctx_, output.fd, output.virt_addr, bytes, output.offset)` —— Model B 的输入直接引用 Model A 输出所在的同一块 DMA。前置条件是 `output.fd >= 0 && output.offset == 0`（否则报 `cannot share native output`）。
- 运行时：CPU 完全不碰数据，只做一次 `TO_DEVICE` 同步。
- 判定依据：`a_native_out_[i].type == RKNN_TENSOR_FLOAT16`，与 `feat3` 的 `scale=1 / zp=0` 互为印证。

**② INT8 路（P2–P4）**

- 初始化阶段：`b_in_mem_[i] = rknn_create_mem(b_ctx_, bytes)`，独立缓冲。
- 运行时：`dequant_packed()` 把 NC1HWC2(block 16, int8) 读成连续 16 通道一组，`dequantize8()` 用 NEON 完成 `int8 → int16 → int32 → fp32 → fma(scale, bias) → fp16`，再按 block 8 写成 Model B 需要的 NC1HWC2(fp16)：

```cpp
static float16x8_t dequantize8(int8x8_t input, float32x4_t scale, float32x4_t bias) {
    const int16x8_t widened = vmovl_s8(input);
    const auto lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(widened)));
    const auto hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(widened)));
    return vcvt_high_f16_f32(vcvt_f16_f32(vfmaq_f32(bias, lo, scale)),
                             vfmaq_f32(bias, hi, scale));
}
```

`dequant_packed()` 的外层对 `channel` 以 16 为步长做 `#pragma omp parallel for schedule(static)`，把 P2 的 160×160×256 摊到 4 个线程；`15.3 ms → 3.7–4.6 ms` 的收益全部来自这里。

- 反量化参数取自 **standard attr**（`a_out_attrs_[i].scale/zp`），而非 native attr：native 侧的 `scale/zp` 在打包布局下不保证逐通道对齐，standard 侧才是量化时写入的原始值。
- 布局重排是“读 16 写 8×2”：`low = dst + channel*plane`，`high = low + 8*plane`，两段各写 8 通道，正好匹配 `[C/8, H, W, 8]`。

### 打印与自检

析构时输出一行汇总（`calls_` 为调用次数，取均值）：

```
[split timing] packed=1 shared=1 backbone=128.4ms read=0.2ms bridge=4.1ms decoder=170.3ms n=60
```

`RTDETR_SPLIT_DEBUG=1` 时，前两次调用会打印 Model B 四路输入的 fp16 最小/最大值与输出分数范围，用于快速判断反量化是否错位。

## 5.4 并发与多核流水线

`runtime/src/pipeline.cc`

```
push_frame ─► q_raw_(cap 16) ─► worker_pre ×2 ─► q_npu_(cap 16) ─► worker_npu ×3 ─► q_post_(cap 16) ─► worker_post ×1
```

| 项 | 取值 | 说明 |
|---|---|---|
| 队列容量 | `queue_cap = 16` | 三级相同，`BoundedQueue` 用 `condition_variable` 做背压 |
| 默认 worker | pre 2 / npu 3 / post 1 | `PipelineConfig` 默认值，可由 `-p/-P` 覆盖 |
| RGA 池 | `num_npu + 4` | 每个预处理线程独占一个 RGA 句柄 |
| 绑核 | `--cores split` | 单 worker → `CORE_0_1_2`；多 worker → `idx % 3` 分别绑 `CORE_0/1/2` |
| Context | **每 worker 独立 `init` 一份 A/B** | 未使用 `rknn_dup_context` |

**没有用 `rknn_dup_context`**：三个 NPU worker 各自加载 16.1 MB + 15.6 MB 权重，换来的是完全无锁的并行执行。代价是 DRAM 占用与权重带宽 ×3——这也是 4/5 worker 反而退化到 341/400 ms 的直接原因。

`worker_npu` 内的 `SplitDetector` 是**栈上对象**，随线程生命周期创建/销毁，因此每个 worker 的 `rknn_context`、`rknn_mem`、输入缓冲互不共享；`[split timing]` 每个 worker 各打一行。

## 5.5 后处理与其他运行时细节

- **后处理**：`worker_post` 只做 `decode_count()`——逐 query 取 10 类最大分，与阈值比较并计数。无 NMS、无框解码（坐标已是归一化 `cxcywh`，由调用方决定是否映射回像素）。
- **输出识别**：`SplitDetector::init()` 用 `n_elems % 14 == 0` 找到 `[300,14]` 输出并令 `queries_ = n_elems/14`，不依赖张量名；同时支持 boxes/logits 分离布局（`RKNNDetector` 路径）。
- **缓冲复用**：`b_out_buf_` 在 `init()` 时按 `n_elems` 一次性 `assign`，每帧 `rknn_outputs_get` 以 `is_prealloc=1` 直接写入，无每帧分配。
- **帧缓冲生命周期**：`push_frame` 只做 `cv::Mat` 浅拷贝，要求调用方在帧回来之前不修改源图；`FrameBundle` 用 `shared_ptr` 在三个队列间传递，`inflight_` 计数用于 `wait_idle()`。
- **服务化**（`runtime/tools/detect_server.cc`）：`dup(STDOUT)` 保留二进制通道，`dup2(/dev/null)` 吞掉 RKNN 日志。协议为 stdin `640×640×3` RGB 字节 → stdout `int32 n` + `n*4` float（`cxcywh`）+ `n*10` float（分数）。

## 5.6 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `RTDETR_STRETCH` | 未设 | `1` 时直接拉伸到 640×640。**必须设**，否则 letterbox 使 AP50 从 48.81 掉到 34.29 |
| `RTDETR_PACKED_BRIDGE` | 未设 | `1` 时启用原生 NC1HWC2 交接与 FP16 共享。**不是可选项**：`=0`（或未设）时 `feat3`（`scale=1, zp=0`）没有标量交接路径，启动即失败（`split_detector.cc:240`），代码里不存在“回落 NCHW”的分支 |
| `OMP_NUM_THREADS` | 由系统定 | 建议 4（A76 大核数）。实测该值只影响单帧均值的尾部（4 线程均值 217–242 ms 抖动），`--latency` 最优值与 3 worker 吞吐（9.82/9.83 FPS）不受影响 |
| `RTDETR_DST` | `heap` | `dma` 时输入缓冲走 DRM/PRIME |
| `RTDETR_NO_RGA` | 未设 | 强制走 OpenCV 预处理，用于定位 RGA 问题 |
| `RTDETR_SPLIT_DEBUG` | 未设 | 打印前两帧的交接张量范围 |
| `LD_LIBRARY_PATH` | — | 必须包含 `$HOME/opencl_shim` |

## 5.7 命令行

```
rtdetr_pipeline --prefix <A.rknn> --decoder <B.rknn> --images <list.txt>
                -n 3 --cores split --frames 200 --warmup 20 [--latency]
```

| 参数 | 含义 |
|---|---|
| `-n / --npu` | NPU worker 数 |
| `-p / -P` | 预处理 / 后处理 worker 数 |
| `--cores` | `split` / `auto` / `all` |
| `--frames` | 参与统计的帧数（默认 200） |
| `--warmup` | 预热帧数（默认 20） |
| `--latency` | 单帧串行延迟模式（默认取 25 次） |

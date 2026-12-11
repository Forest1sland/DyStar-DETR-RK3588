# 01 · 系统架构

## 1.1 端到端数据流

```
输入图像 1920×1080 BGR (cv::Mat, CPU)
   │
   ├─ [RGA]  imresize → imcvtcolor(BGR→RGB)
   │        写入 DmaBufferPool 预分配缓冲
   │        输出 NHWC uint8 640×640×3，RGB
   ▼
符号位翻转 (CPU, 标量)  d[i] = s[i] ^ 0x80
   │        写入 NPU 输入内存（rknn_set_io_mem 绑定，pass_through=1）
   ▼
Model A（NPU ×3, INT8）
   │        输入 [1,3,640,640] int8, NHWC, zp=-128, scale=1/255
   │        输出 4 路特征，NC1HWC2：
   │          feat0 256×160×160  int8   feat1 256×80×80  int8
   │          feat2 256×40×40    int8   feat3 256×20×20  fp16（P5 岛）
   ▼
交接层 (CPU, NEON + OpenMP)
   │        fp16 路：fd 共享，零拷贝
   │        int8 路：反量化 x·scale + (−zp·scale) 并重排为 NC1HWC2
   │        写入 Model B 输入内存（rknn_set_io_mem 绑定）
   ▼
Model B（NPU + Mali-G610, FP16）
   │        输入 4 路特征，fp16
   │        GridSample 由 OpenCL 调度至 Mali-G610
   │        输出 [1,300,14] fp16
   ▼
后处理 (CPU)
   │        置信度过滤、框解码、按分数取前 300
   ▼
检测结果（框 + 类别 + 分数）
```

## 1.2 执行单元与数据类型

| 阶段 | 执行单元 | 张量形状 | 内存布局 | 数据类型 |
|---|---|---|---|---|
| 预处理 | RGA | 640×640×3 | NHWC | uint8 |
| 输入绑定 | NPU 输入内存 | 1×640×640×3 | NHWC | int8 |
| Model A | NPU ×3 | 1×3×640×640 | NC1HWC2（原生） | int8 / fp16 |
| 交接 | CPU | 4 路 256×H×W | NC1HWC2 | int8 → fp16 |
| Model B | NPU + Mali | 4 路 256×H×W | NC1HWC2 | fp16 |
| 输出 | CPU | 1×300×14 | — | fp16 → fp32 |

## 1.3 进程与线程模型

单进程，三阶段有界队列流水线：

```
reader ── q_raw(cap=16) ── preprocess ×2 ── q_npu(cap=16) ── NPU worker ×3
                                                              │
                                                    q_post(cap=16)
                                                              │
                                                      postprocess ×1
```

- 队列容量由 `-q` 指定，默认 16；`push` 在队列满时阻塞，形成反压。
- NPU worker 数量由 `-n` 指定，默认 3；`--cores split` 时按 `idx % 3` 绑定 `CORE_0 / CORE_1 / CORE_2`，`auto` 与 `all` 分别对应 `RKNN_NPU_CORE_AUTO` 与三核共享。
- 每个 worker 持有独立的 Model A / Model B 上下文（`rknn_init` 各自加载），因此内存占用随实例数线性增长。

## 1.4 启动校验

`SplitDetector::init()` 按固定顺序校验，任一失败即终止启动：

1. 初始化两个模型，查询输入输出数量；
2. 校验 `a_in == 1` 且 `a_out == b_in`；
3. 读取两个模型的 `RKNN_QUERY_CUSTOM_STRING`，两者必须相同（`dystar-v1`），防止 A/B 版本错配；
4. 查询全部张量属性，打印每路特征的 `scale` 与 `zp`；
5. 校验 Model B 输入 shape 与 Model A 输出 shape 一致（`dims[1..3]` 对调比较，因一侧 NCHW、一侧 NC1HWC2）；
6. 打包交接：`prepare_packed_outputs()` 校验四路原生布局均为 dense packed，并绑定原生输出内存；
7. 输入绑定：Model A 输入必须为 `INT8 / NHWC / zp=-128 / scale=1/255`，据此启用符号位翻转路径；
8. 绑定四路 decoder 输入内存，其中 fp16 路通过 `rknn_create_mem_from_fd` 与 Model A 输出共享。

## 1.5 内存路径

| 缓冲 | 分配方式 | 生命周期 |
|---|---|---|
| 预处理输出 | `DmaBufferPool`（DRM 或 heap） | 池化复用，引用计数归零后回收 |
| Model A 输入 | `rknn_create_mem` | 进程生命周期 |
| Model A 输出 | `rknn_create_mem` | 进程生命周期 |
| Model B 输入 | fp16 路 fd 共享；int8 路 `rknn_create_mem` | 进程生命周期 |
| Model B 输出 | `rknn_outputs_get` | 每帧 |

DMA 同步点：Model A 输出 `RKNN_MEMORY_SYNC_FROM_DEVICE`；Model B 输入 `RKNN_MEMORY_SYNC_TO_DEVICE`。共享缓冲在两处各同步一次，保证跨上下文可见性。

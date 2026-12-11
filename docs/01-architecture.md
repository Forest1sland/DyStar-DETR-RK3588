# 01 · 端到端数据流与执行单元

本文按执行顺序拆解一帧图像在 RK3588 上的完整路径，逐段给出**执行单元、张量 shape、内存布局、数据类型**。所有数值取自最终生效代码与板端日志，不含推测。

## 1.1 参与运行的文件

| 环节 | 文件 | 角色 |
|---|---|---|
| 模型定义 | `configs/model/dystar-detr-s3-p2-simam.yaml` | 33 层，300q / 3L |
| 图重写 | `src/dystar/graph/{simam,neck,decoder,attention}.py` | 六个 pass |
| 形状契约 | `src/dystar/graph/spec.py` | 输入/输出/特征层名与尺寸 |
| RKNN 编译 | `src/dystar/build/{prefix,decoder,calibration}.py` | 混合量化与 FP16 编译 |
| 板端入口 | `runtime/src/main.cc` | 压测与演示 |
| 板端服务 | `runtime/tools/detect_server.cc` | stdin/stdout 二进制协议 |
| 板端流水线 | `runtime/src/pipeline.cc` | 三队列、多 worker |
| 板端推理 | `runtime/src/split_detector.cc` | A→B 交接、NEON 反量化 |
| 预处理 | `runtime/src/rga_utils.cc`、`runtime/src/drm_alloc.cc` | RGA 缩放/转色、DMA 缓冲 |
| 构建 | `runtime/CMakeLists.txt` | `-O3 -fopenmp`，C++17 |

历史备份（`split_detector.cc.bak`）、TensorRT 实验（`cpp/cuda_preprocess.cu`、`trt_main.cpp`）、未修改的第三方 `ultralytics` 源码均不参与最终链路。

## 1.2 逐段数据流

| # | 环节 | 执行单元 | shape | 布局 | dtype |
|---|---|---|---|---|---|
| 0 | 图像输入（`detect_server` 从 stdin 读 640×640×3 RGB 原始字节；`main` 路径接受任意尺寸 `cv::Mat` BGR） | CPU | 640×640×3 | HWC | uint8 |
| 1 | RGA `imresize`（`RTDETR_STRETCH=1` 时直接拉伸；否则 letterbox 居中补零）+ `imcvtcolor` BGR→RGB | RGA（失败回退 OpenCV CPU） | 640×640×3 | 行 stride 64 B 对齐 | uint8 |
| 2 | 符号位翻转 `d[i] = s[i] ^ 0x80`，写入 RKNN 输入内存 | CPU（可自动向量化） | 640×640×3 = 1,228,800 B | NHWC | int8（zp=−128，scale=1/255） |
| 3 | Model A：StarNet-S3 + 四尺度 Neck | NPU ×3 | 输入 `1×3×640×640` | 内部 NC1HWC2 | int8 w8a8 |
| 4 | Model A 四路输出 | NPU → CPU | `1×256×160×160`、`1×256×80×80`、`1×256×40×40`、`1×256×20×20` | 原生 NC1HWC2 | P2–P4 int8，P5 fp16 |
| 5 | 交接层：INT8 反量化 + 通道重排；P5 直接共享 DMA | CPU（NEON + OpenMP） | 同上 | NC1HWC2（block 8） | fp16 |
| 6 | Model B：RTDETR decoder 3 层 / 300 queries | NPU + Mali GPU | 4 × `1×256×H×W` | NC1HWC2 | fp16 |
| 7 | 输出 | NPU → CPU | `1×300×14` | NCHW | fp32（`want_float=1`） |
| 8 | 后处理：拆 boxes(4) + logits(10)，逐 query 取最大类并与阈值比较 | CPU | 300×14 → n×(4+10) | — | fp32 |

链路中**没有 NMS**（RT-DETR 本身 NMS-free），也**没有 letterbox 逆变换**：`RTDETR_STRETCH=1` 下预测框的归一化坐标直接对应原图。

## 1.3 各段的内存布局细节

**输入（第 3 段）**：`split_detector.cc:prepare_buffers()` 校验 `a_native_in_` 必须是 `RKNN_TENSOR_INT8`、`zp == -128`、`fmt == RKNN_TENSOR_NHWC`、`size_with_stride == 640*640*3`、`|scale − 1/255| < 1e-8`。任一条不满足直接拒绝启动——符号位翻转只在上述编码下与 `(x/255 − 0.5)/0.5` 等价。

**中间特征（第 4 段）**：Model A 输出被绑定为原生张量（`rknn_mem_sync` 路径）。`is_dense_packed()` 用五维 dims 与 `size_with_stride` 双重校验是否稠密打包：

- INT8：`dims = [1, C/16, H, W, 16]`，每元素 1 B；
- FP16：`dims = [1, C/8, H, W, 8]`，每元素 2 B。

任一输出不满足即整体退回 `rknn_outputs_get` + NCHW 逐元素反量化（`dequant_nchw()`），正确性不变、耗时上升。

**交接缓冲（第 5 段）**：Model B 的四个输入由 `rknn_set_io_mem` 绑定。P5 走 `rknn_create_mem_from_fd` 共享 Model A 的同一块 DMA；P2–P4 使用独立 `rknn_create_mem` 缓冲，由 `dequant_packed()` 写入。

**解码输出（第 7 段）**：`rknn_outputs_get` 以 `want_float=1` 取回 fp32。C++ 不查询张量名，而是按 `n_elems % 14 == 0` 识别 `[300,14]`；`combined_idx_` 由此确定。

## 1.4 启动与校验顺序

`SplitDetector::init()` 的顺序是刻意设计的：

1. 分别 `rknn_init` 两个模型，查询 in/out 数量；
2. 校验 `a_in == 1`、`a_out == b_in`——数量不符即失败；
3. 读取两个 `RKNN_QUERY_CUSTOM_STRING`，非空且不相等则拒绝启动（防止 A/B 版本错配，build id 为 `dystar-v1`）；
4. 查询全部输入/输出 attr，打印每路特征的 `scale` / `zp`；
5. 校验 Model B 输入 shape 与 Model A 输出 shape 一致（`dims[1..3]` 对调比较，因一侧 NCHW、一侧 NC1HWC2）；
6. `RTDETR_PACKED_BRIDGE=1` 时走原生 NC1HWC2 打包交接；**没有标量回落**——`=0` 时 `feat3`（`scale=1, zp=0`）在 `prepare_buffers` 里被判为不可用，启动直接失败（`split_detector.cc:240`）；
7. 输入零拷贝只接受一种编码：`INT8 / NHWC / zp=-128 / scale=1/255`（`split_detector.cc:258-266`）。量化参数不满足即 `unsupported native image encoding`，所以 Model A 必须是 INT8 输入的 hybrid 模型，纯 FP16 编译的 prefix 无法接入这条路径；
8. 绑定输入内存与四个 decoder 输入内存。

第 3 步是唯一的“版本锁”：只要 A 或 B 之一被重新编译而另一份没跟上，进程会在启动时报错，而不是在推理时输出垃圾。

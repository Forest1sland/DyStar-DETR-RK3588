# 05 · C++ 运行时

## 5.1 依赖

| 依赖 | 版本 / 说明 |
|---|---|
| librknnrt | 2.5.0（系统库） |
| librga | 1.10.1 |
| OpenCV | 4.x（图像与视频读取） |
| libdrm | DMA 缓冲分配 |
| OpenCL | Mali-G610 驱动；`$HOME/opencl_shim` 提供 `clImportMemoryARM` |
| CMake | 3.10+ |
| 编译器 | 支持 C++17 与 OpenMP 的 aarch64 g++ |

`LD_LIBRARY_PATH` 必须包含 `$HOME/opencl_shim`，否则 decoder 的 `GridSample` 无法在 GPU 上初始化。

## 5.2 构建

```bash
cd runtime
mkdir -p build && cd build
cmake .. && make -j4
```

编译选项（`runtime/CMakeLists.txt`）：

```
C++17
-fopenmp -O3 -Wall -Wno-unused-parameter -Wno-unused-variable
-DRTDETR_INPUT_SIZE=640
```

链接：`librknnrt`、`librga`、`libdrm`、`pthread`、`gomp`、`dl`、`m`、OpenCV。

## 5.3 命令行

```
-m, --model       RKNN 模型路径（必填）
    --decoder     decoder 模型路径；指定后启用 A/B 拆分流水线
-i, --image       单张图像输入
    --image-list  图像列表，每行一个路径
-v, --video       视频输入（OpenCV/FFmpeg 软解）
-F, --fps         视频播放限速，0 表示全速
-n, --npu         NPU worker 数（默认 3）
-p, --pre         预处理线程数（默认 2）
-P, --post        后处理线程数（默认 1）
-q, --queue       队列容量（默认 16）
-N, --frames      统计帧数（默认 200）
    --warmup      预热帧数（默认 20）
    --cores       split | auto | all（默认 split）
-c, --conf        置信度阈值（默认 0.45）
    --latency     单帧串行模式，输出端到端延迟
```

## 5.4 环境变量

| 变量 | 取值 | 作用 |
|---|---|---|
| `RTDETR_STRETCH` | `1` | 直接拉伸到 640×640。必须启用：训练使用拉伸几何，letterbox 属分布外输入 |
| `RTDETR_PACKED_BRIDGE` | `1` | 启用原生 NC1HWC2 打包交接。P5 输出为 `scale=1, zp=0`，只能走打包路径 |
| `OMP_NUM_THREADS` | 建议 4 | bridge 反量化的 OpenMP 线程数 |
| `RTDETR_DST` | `heap`（默认）/ `dma` | 预处理输出缓冲的分配方式 |
| `RTDETR_NO_RGA` | 未设 | 设置后强制走 CPU 预处理，用于定位 RGA 问题 |
| `RTDETR_SPLIT_DEBUG` | 未设 | 打印前两帧交接张量的数值范围 |
| `LD_LIBRARY_PATH` | — | 必须包含 `$HOME/opencl_shim` |

## 5.5 锁频

板端默认 DVFS 下 Mali-G610 空载 300 MHz、NPU 由 `rknpu_ondemand` 调节、DDR 空载 1.56 GHz，延迟随负载状态变化。`scripts/lock_freq.sh` 将各 devfreq 节点的 `min_freq` 抬到 `max_freq`：

```bash
sudo scripts/lock_freq.sh once      # 锁定并返回
sudo scripts/lock_freq.sh restore   # 恢复设备默认
```

锁定后：CPU `performance`（1.8 / 2.3 / 2.3 GHz）、NPU 1.0 GHz、Mali 1.0 GHz、DDR 2.112 GHz。脚本同时打印各节点 `cur_freq` 作为记录。

## 5.6 输入路径

1. RGA 执行 `imresize` 与 `imcvtcolor(BGR→RGB)`，目标为 `DmaBufferPool` 预分配缓冲；
2. 符号位翻转：`d[i] = s[i] ^ 0x80`，将 uint8 RGB 转为 `zp=-128` 的 INT8 表示，写入绑定的 NPU 输入内存；
3. 输入内存通过 `rknn_set_io_mem` 绑定，`pass_through=1`，避免 `rknn_inputs_set` 的格式转换。

`DmaBufferPool` 以引用计数复用缓冲；RGA 不可用时回退 OpenCV，两条路径输出同格式。

## 5.7 交接层

Model A 输出四路特征，按原生类型分两种处理：

- **FP16 路（P5）**：通过 `rknn_create_mem_from_fd` 与 Model B 输入共享同一块内存，零拷贝；
- **INT8 路（P2/P3/P4）**：`dequant_packed` 以 NEON 反量化 `x·scale + (−zp·scale)`，输出 NC1HWC2 布局的 FP16，写入 Model B 输入缓冲；外层 `#pragma omp parallel for` 按行并行。

同步点：Model A 输出 `RKNN_MEMORY_SYNC_FROM_DEVICE`，Model B 输入 `RKNN_MEMORY_SYNC_TO_DEVICE`。共享缓冲在两处各同步一次。

## 5.8 并发与调度

- 三阶段流水线：preprocess ×2 → NPU ×3 → postprocess ×1，队列容量 16，满队列阻塞形成反压；
- 每个 NPU worker 持有独立的 A/B 上下文，`rknn_set_core_mask` 按 `idx % 3` 绑定 `CORE_0/1/2`；
- `--cores all` 使每个上下文使用三核，`auto` 交由运行时选择；
- 后处理为置信度过滤与框解码，RT-DETR 输出已由 `TopK` 选出 300 个查询，无需 NMS。

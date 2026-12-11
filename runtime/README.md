# runtime · 板端 C++ 推理

ROCK 5B / RK3588 上的双模型流水线：RGA 预处理 → Model A（backbone + neck）→ NEON 交接 → Model B（decoder）→ 后处理。

## 源码结构

| 文件 | 职责 |
|---|---|
| `include/types.h` | `FrameBundle`、`DmaBuffer`、时间戳与检测结果结构 |
| `include/drm_alloc.h` / `src/drm_alloc.cc` | DRM dumb buffer 与 heap 分配，64 B stride 对齐 |
| `include/rga_utils.h` / `src/rga_utils.cc` | RGA 缩放、转色、letterbox；失败回退 OpenCV |
| `include/split_detector.h` / `src/split_detector.cc` | A→B 双模型执行、原生内存绑定、NEON 反量化、分段计时 |
| `include/rknn_detector.h` / `src/rknn_detector.cc` | 单模型整图执行路径 |
| `include/pipeline.h` / `src/pipeline.cc` | 三队列流水线、worker、绑核、统计 |
| `src/main.cc` | 参数解析、图像列表、压测输出 |
| `tools/detect_server.cc` | stdin/stdout 二进制服务，独立编译 |
| `include/rknn_api.h` | RKNN SDK 2.3.2 头文件，仅用于编译期声明；链接库为 2.5.0 |

## 编译

```bash
sudo apt install build-essential cmake libopencv-dev librga-dev libdrm-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

`CMakeLists.txt` 固定 `C++17`、`-O3 -fopenmp`、`RTDETR_INPUT_SIZE=640`，链接 `librknnrt`、`librga`、`drm/pthread/gomp/dl/m` 与 OpenCV。

`detect_server` 不在默认 target 中，需要时单独编译：

```bash
g++ -O3 -std=c++17 -fopenmp -DRTDETR_INPUT_SIZE=640 \
    -Iinclude tools/detect_server.cc src/drm_alloc.cc src/rga_utils.cc \
    src/split_detector.cc src/pipeline.cc \
    -o build/detect_server \
    /usr/lib/librknnrt.so /usr/lib/aarch64-linux-gnu/librga.so \
    -ldrm -lpthread -lgomp -ldl -lm $(pkg-config --libs opencv4)
```

## 运行

```bash
export LD_LIBRARY_PATH=$HOME/opencl_shim:$LD_LIBRARY_PATH
export RTDETR_STRETCH=1 RTDETR_PACKED_BRIDGE=1 OMP_NUM_THREADS=4

./build/rtdetr_pipeline -m prefix_hybrid.rknn --decoder decoder_fp16.rknn \
    --image-list list.txt -n 3 --cores split -N 200 --warmup 20
```

`LD_LIBRARY_PATH` 未包含 `opencl_shim` 时，`GridSample` 回退 CPU，decoder 段由 108.8 ms 恶化到数百毫秒。

## 线程模型

```
main ─► q_raw(16) ─► pre×2 ─► q_npu(16) ─► npu×3 ─► q_post(16) ─► post×1
```

- 每个 NPU worker 构造独立的 `SplitDetector`，各自 `rknn_init` 两份模型。
- `--cores split` 且 worker 数大于 1 时按 `idx % 3` 绑定 `CORE_0/1/2`；单 worker 使用 `CORE_0_1_2`。
- 队列满时阻塞生产者，形成反压；`wait_idle()` 用于统计收尾。

## 输入契约

- `detect_server`：stdin 为 `640×640×3` RGB 字节；stdout 为 `int32 n` + `n*4` float（归一化 `cxcywh`）+ `n*10` float（类别分数）。
- `rtdetr_pipeline`：`--image-list` 为一行一个路径，图像尺寸任意，内部由 RGA 拉伸至 640×640。
- `RTDETR_STRETCH` 必须设为 `1`；未设置时走 letterbox，属于分布外输入，AP50 由 48.81 降至 34.29。

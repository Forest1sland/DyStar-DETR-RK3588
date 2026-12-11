# runtime · 板端 C++ 推理

ROCK 5B / RK3588 上的双模型流水线：RGA 预处理 → Model A（backbone+neck）→ NEON 交接 → Model B（decoder）→ 后处理。

## 源码地图

| 文件 | 职责 |
|---|---|
| `include/types.h` | `FrameBundle`、`DmaBuffer`、时间戳与检测结果结构 |
| `include/drm_alloc.h` / `src/drm_alloc.cc` | DRM dumb buffer 与 heap 回退，64 B stride 对齐 |
| `include/rga_utils.h` / `src/rga_utils.cc` | RGA 缩放 / 转色 / letterbox，失败回退 OpenCV |
| `include/split_detector.h` / `src/split_detector.cc` | A→B 双模型执行、原生内存绑定、NEON 反量化、分段计时 |
| `include/rknn_detector.h` / `src/rknn_detector.cc` | 单模型路径（历史保留，最终链路未使用） |
| `include/pipeline.h` / `src/pipeline.cc` | 三队列流水线、worker、绑核、统计 |
| `src/main.cc` | 参数解析、图像列表、压测输出 |
| `tools/detect_server.cc` | stdin/stdout 二进制服务（独立编译，见下） |
| `include/rknn_api.h` | Rockchip RKNN SDK 随附的公开头文件（2.3.2），仅用于编译期声明；**链接的库必须是 2.5.0** |

## 编译

```bash
sudo apt install build-essential cmake libopencv-dev librga-dev libdrm-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
```

`CMakeLists.txt` 已固定 `-O3 -fopenmp`、`C++17`、`RTDETR_INPUT_SIZE=640`，并链接 `/usr/lib/librknnrt.so`、`librga.so`、`drm/pthread/gomp/dl/m`、OpenCV。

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

./build/rtdetr_pipeline --prefix prefix_hybrid.rknn --decoder decoder_fp16.rknn \
    --images list.txt -n 3 --cores split --frames 200 --warmup 20
```

缺失 `opencl_shim` 时 GridSample 会回退 CPU，decoder 从 ~170 ms 恶化到数百 ms——这是部署第一检查项。

## 线程模型

```
main ─► q_raw(16) ─► pre×2 ─► q_npu(16) ─► npu×3 ─► q_post(16) ─► post×1
```

- 每个 `npu` worker 在栈上构造自己的 `SplitDetector`，独立 `rknn_init` 两份模型，无共享 context（未使用 `rknn_dup_context`）。
- `--cores split` 且 worker > 1 时按 `idx % 3` 绑 `CORE_0/1/2`；单 worker 用 `CORE_0_1_2`。
- 队列满即阻塞生产者，形成背压；`wait_idle()` 用于统计收尾。

## 输入契约

- `detect_server`：stdin 为 `640×640×3` **RGB** 字节；stdout 为 `int32 n` + `n*4` float（归一化 `cxcywh`）+ `n*10` float（分数）。
- `rtdetr_pipeline`：`--images` 为一行一个路径，图像可为任意尺寸（内部由 RGA 拉伸）。
- `RTDETR_STRETCH` 未设时走 letterbox，精度会显著下降（见 `docs/07` §7.5）；生产环境必须设为 `1`。

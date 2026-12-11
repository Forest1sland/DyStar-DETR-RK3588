# 实测数据

两份机器可读的结果，口径与 `docs/06`、`docs/07` 完全一致。

## `accuracy.csv`

COCO bbox，`maxDets = [1, 10, 500]`，548 张 val，640×640 拉伸，单位 %。

| 模型 | AP | AP50 | AP75 | APs | APm | APl | 协议 |
|---|---|---|---|---|---|---|---|
| `rtdetr-r18-baseline` | 26.14 | 43.74 | 26.43 | 18.34 | 35.72 | 40.21 | COCO |
| `dystar-pytorch-fp32` | 30.45 | 49.33 | 31.49 | 22.72 | 40.88 | 40.67 | COCO |
| `dystar-onnx-fp32` | 30.45 | 49.33 | 31.49 | 22.72 | 40.89 | 40.69 | COCO |
| `dystar-rknn-300q3l` | 30.01 | 48.81 | 30.97 | 22.34 | 40.29 | 41.75 | COCO |
| `dystar-rknn-150q2l` | 28.25 | 45.58 | — | — | — | — | COCO |
| `dystar-pytorch-letterbox` | 19.73 | 34.29 | — | — | — | — | COCO（分布外） |
| `dystar-ultralytics-val` | 33.10 | 52.30 | — | — | — | — | Ultralytics（不可比） |

`dystar-ultralytics-val` 仅作对照保留，不参与任何结论（见 `docs/07` §7.2）。

## `benchmark_ladder.csv`

阶段 0–8 全部取自**未锁频**时期，阶段 0 为均值、其余为最优值；阶段 0–1 为 300q/3L，阶段 2–6 为 150q/2L。各阶段来自不同构建，仅示趋势，**不可逐行相减**。`clock` 列标注该行来自 `dvfs` 还是 `pinned`，`artifact` 列标注对应 `.rknn` 是否还在板上。

| 阶段 | 单帧 | 说明 |
|---|---|---|
| 0 · 整模型 FP16 | 465 ms | 起点，产物已丢失（同配置全锁重测 321.9 ms） |
| 1 · A/B 拆分 | 351 ms | prefix 161.5 / bridge 15.3 / decoder 193.4，产物已丢失 |
| 2 · 150q/2L | 300.4 ms | 精度代价 −1.76 AP，产物已丢失 |
| 3 · + per-scale | 287.7 ms | decoder 125.4，产物已丢失 |
| 4 · + folded | 284.1 ms | decoder 115.5，产物已丢失 |
| 5 · + NPU 倒数 / P2 拆分 | 278.4 ms | backbone 144 → 134，产物已丢失 |
| 6 · + bridge OpenMP | 272.7 ms | bridge 15.5 → 8.65，产物已丢失 |

阶段 1–6 的 `.rknn` 已不在板上，**无法在锁频后重测**，只能作为历史趋势保留。失败分支也留在表内（`decoder_int8_experiment`、`decoder_o3_experiment`），用于避免重复踩坑。

## 基线对照（同一次锁频会话）

| 构建 | 单帧均值 | 单帧最优 | 1 worker | 3 worker |
|---|---|---|---|---|
| FP32 ONNX（ORT CPUEP，intra=8） | 1424.2 ms | — | 0.70 FPS | — |
| 整模型 FP16（300q/3L） | 321.9 ms | 320.2 ms | 2.93 FPS | 6.38 FPS |
| 整模型 FP16（`l1`，300q/1L） | 284.6 ms | 283.5 ms | 3.34 FPS | 7.26 FPS |
| 整模型 FP16（`q150l2`，150q/2L） | 290.7 ms | 289.7 ms | 3.32 FPS | 7.03 FPS |
| **最终双模型拆分** | **215.0 ms** | **214.7 ms** | **4.32 FPS** | **9.88 FPS** |

ONNX 基线同样受 DDR 影响：历史 1556.8 / 1569 ms 是 `dmc_ondemand`（1.56 GHz）下测的，锁 DDR 到 2.112 GHz 后为 1424.2 ms。两个 FP16 单模型变体**不是**阶梯 2–6 的 INT8 拆分档，不能替代剪枝档对比。

## 最终版分段（300q/3L）

`--latency` 单帧串行，n=25，CPU/NPU/GPU/DDR 全部锁频：

| 段 | 耗时 | 占比 |
|---|---|---|
| backbone | 99.2 ms | 47% |
| read | 0.1 ms | 0.1% |
| bridge | 2.8 ms | 1.3% |
| decoder | 108.8 ms | 52% |
| **端到端** | **215.0 均值 / 214.7 最优** | |

同条件 FP16 整模型：321.9 均值 / 320.2 最优 → 延迟收益 1.50× / 1.49×。

并发（吞吐模式，`-N 120`，不可与上表延迟混引）：1/2/3/4/5 worker 为 4.32 / 7.19 / 9.88 / 10.19 / 10.53 FPS。同 3 worker 下 FP16 整模型 6.38 FPS，最终版 1.55×。

## 测试条件

ROCK 5B（RK3588），Debian 12；`RTDETR_STRETCH=1`、`RTDETR_PACKED_BRIDGE=1`、`OMP_NUM_THREADS=4`；120 图列表，`--warmup 20`。

**必须全锁，含 DDR**：`sudo scripts/lock_freq.sh once`（CPU `performance`，NPU/GPU `min_freq = max_freq = 1.0 GHz`，DDR 2.112 GHz）。只锁 NPU/GPU 时 `dmc_ondemand` 停在 1.56 GHz，均值在 217.7–241.7 ms 漂、整模型 FP16 被压低到 356.4 ms，会把拆分收益虚报成 1.57×。详见 `docs/06` §6.0。

未开启逐层 profiler，因此没有 `PERF_DETAIL` 层级别数据。

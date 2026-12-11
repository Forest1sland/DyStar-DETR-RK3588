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

单帧 best-case，板上实测。阶段 2–6 为 150q/2L，阶段 0–1 为 300q/3L；两组不可直接相减。

| 阶段 | 单帧 | 说明 |
|---|---|---|
| 0 · 整模型 FP16 | 465 ms | 起点 |
| 1 · A/B 拆分 | 351 ms | prefix 161.5 / bridge 15.3 / decoder 193.4 |
| 2 · 150q/2L | 300.4 ms | 精度代价 −1.76 AP |
| 3 · + per-scale | 287.7 ms | decoder 125.4 |
| 4 · + folded | 284.1 ms | decoder 115.5 |
| 5 · + NPU 倒数 / P2 拆分 | 278.4 ms | backbone 144 → 134 |
| 6 · + bridge OpenMP | 272.7 ms | bridge 15.5 → 8.65 |

失败分支也保留在表内（`decoder_int8_experiment`、`decoder_o3_experiment`），用于避免重复踩坑。

## 最终版分段（300q/3L）

| 段 | 耗时 | 占比 |
|---|---|---|
| backbone | 124 – 131 ms | 40 – 42% |
| read | 0.2 – 0.3 ms | <0.1% |
| bridge | 3.7 – 4.6 ms | 1.2 – 1.5% |
| decoder | 162 – 179 ms | 52 – 57% |
| **端到端** | **312.67 均值 / 278.36 最优** | |

并发：1 worker 3.86 FPS，3 worker 9.22 FPS，4/5 worker 退化（341 / 400 ms）。

## 测试条件

ROCK 5B（RK3588），Debian 12，定频；`RTDETR_STRETCH=1`、`RTDETR_PACKED_BRIDGE=1`、`OMP_NUM_THREADS=4`；220 图列表，`N=60`，`--warmup 20`，`--latency n=25`。未开启逐层 profiler，因此没有 `PERF_DETAIL` 层级别数据。

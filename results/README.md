# 实测数据

两份机器可读结果，口径与 `docs/06`、`docs/07` 一致。

## accuracy.csv

COCO bbox，`maxDets = [1, 10, 500]`，548 张 VisDrone 验证图，640×640 拉伸，单位 %。

| 模型 | AP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|
| RT-DETR-R18 基线 | 26.14 | 43.74 | 26.43 | 18.34 | 35.72 | 40.21 |
| DyStar · PyTorch FP32 | 30.45 | 49.33 | 31.49 | 22.72 | 40.88 | 40.67 |
| DyStar · ONNX FP32 | 30.45 | 49.33 | 31.49 | 22.72 | 40.89 | 40.69 |
| DyStar · RKNN 300q/3L | 30.01 | 48.81 | 30.97 | 22.34 | 40.29 | 41.75 |

## benchmarks.csv

ROCK 5B，CPU `performance`、NPU 与 Mali 1.0 GHz、DDR 2.112 GHz；120 张图；延迟为 `--latency`（n=25）均值 / 最优，吞吐为 `-N 120 --warmup 20`。

| 构建 | 单帧均值 | 单帧最优 | 单实例 | 三实例 | 五实例 |
|---|---|---|---|---|---|
| FP32 ONNX（ORT intra=8） | 1424.2 ms | — | 0.70 FPS | — | — |
| 整模型 FP16 RKNN | 321.9 ms | 320.2 ms | 2.93 FPS | 6.38 FPS | — |
| 双模型拆分 | 215.0 ms | 214.7 ms | 4.32 FPS | 9.88 FPS | 10.53 FPS |

## 测试条件

- 延迟与吞吐使用不同计时口径，不可互推；`[stage] e2e` 在吞吐模式下含排队时间。
- 锁频通过 `scripts/lock_freq.sh once` 完成，覆盖 CPU、NPU、Mali 与 DDR 四个域。
- 逐层 profiler 未启用，故无层级别耗时数据。

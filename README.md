# DyStar-DETR · RK3588 异构部署

**面向无人机小目标检测的四尺度 RT-DETR，及其在 Rockchip RK3588 上的 INT8 / FP16 异构推理实现。**

DyStar-DETR 以 RT-DETR 为基线，将骨干替换为 StarNet-S3，去除编码器中的 AIFI，把 P2 高分辨率特征接入双向融合neck，并在每个融合输出上插入 SimAM 无参注意力。模型在 VisDrone2019-DET 上训练。本仓库不包含训练框架，而是完整记录该模型从 PyTorch 导出、ONNX 图重写、RKNN 混合量化到板端 C++ 零拷贝推理的全部工程实现，并给出可复现的精度与性能数据。

> 本仓库为部署工程实现，非论文投稿代码。所有指标均在同一份权重、同一套 548 张验证图像、同一输入几何下测得；跨评测器的数字不作混用（见 [§6](#6-精度)）。

---

## 1. 结果概览

| 项目 | 配置 |
|---|---|
| 检测器 | DyStar-DETR-S3（RT-DETR + StarNet-S3 + P2 四尺度 + SimAM） |
| 输入 / 输出 | `1×3×640×640` → `1×300×14`（300 queries，前 4 为归一化 `cxcywh`，后 10 为类别分数） |
| 数据集 | VisDrone2019-DET（10 类） |
| 部署平台 | ROCK 5B / RK3588（3× Cortex-A76 + 3× NPU core + Mali-G610） |
| 精度协议 | COCO bbox，`maxDets = [1, 10, 500]`，548 张 val，640×640 拉伸 |
| 精度 | **AP 30.01 / AP50 48.81**（RKNN） · AP 30.45 / AP50 49.33（PyTorch、ONNX FP32） |
| 延迟 | **214.7 ms（最优）/ 215.0 ms（均值）** 单帧端到端（`--latency`，n=25，CPU/NPU/GPU/DDR 全锁） |
| 吞吐 | **9.88 FPS**（3 实例 1:1:1 绑核） · 4.32 FPS（单实例） · 10.53 FPS（5 实例） |
| 量化代价 | AP −0.44 / AP50 −0.52（相对 FP32 ONNX） |

---

## 2. 主要特性

- **两段式模型切分**：骨干+neck（Model A，INT8 w8a8 + FP16 SimAM）与 decoder（Model B，纯 FP16，`GridSample` 派发至 Mali GPU）分别编译，避免 decoder 全 INT8 的运行时崩溃。
- **结构化混合量化**：6 个 SimAM 子图共 142 个张量以 `custom_hybrid` 保持 FP16，P5 输出以 FP16 直通；其余卷积全部 INT8 per-channel。
- **面向 NPU 的图重写**：空间统计折叠、SimAM 倒数的 24 段分段线性近似、P2 640 通道投影拆解、上采样前投影拆分、注意力重打包。所有重写均以节点名与 shape 双重校验，结构不符即报错而非静默降级。
- **零拷贝交接**：Model A 的 FP16 输出通过 `rknn_create_mem_from_fd` 直接映射为 Model B 的输入；INT8 输出经 NEON 反量化并按 `NC1HWC2` 重排后写入 Model B 的输入缓冲。
- **三队列流水线**：预处理 / NPU / 后处理三级有界队列，默认 2/3/1 worker，按 `idx % 3` 将三个 NPU 实例分别绑定到三个核心。
- **可复现的评测**：仓库自带 COCO 协议评测器，直接消费板端导出的 `predictions.raw`，与 `pycocotools` 结果逐位一致。

---

## 3. 系统架构

```
 输入 640×640×3 uint8 (RGB)
        │
        │  RGA imresize(stretch) + imcvtcolor(BGR→RGB)
        ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ Model A · prefix_hybrid.rknn        16.1 MB   build id:dystar-v1
 │ StarNet-S3 + 四尺度 Neck             NPU ×3    INT8 w8a8
 │ 输入  [1,3,640,640]  int8  NHWC  zp=-128 scale=1/255
 │ 输出  P2 [1,256,160,160] int8  scale 0.0510027 zp -123
 │       P3 [1,256, 80, 80] int8  scale 0.051534  zp -123
 │       P4 [1,256, 40, 40] int8  scale 0.093022  zp -125
 │       P5 [1,256, 20, 20] fp16  (直通)
 └──────────────────────────────────────────────────────────────┘
        │  交接层（CPU · NEON + OpenMP）
        │  INT8 → fp16 反量化 + NC1HWC2(block 16→8) 重排
        │  FP16 → 共享 DMA，仅 rknn_mem_sync(TO_DEVICE)
        ▼
 ┌──────────────────────────────────────────────────────────────┐
 │ Model B · decoder_fp16.rknn         15.6 MB   纯 FP16 未量化
 │ RTDETRDecoder 3 层 / 300 queries     NPU + Mali GPU
 │ GridSample → GPU，其余 → NPU
 │ 输出  [1,300,14]  fp32
 └──────────────────────────────────────────────────────────────┘
        │
        │  逐 query 取 10 类最大分，阈值过滤（无 NMS）
        ▼
 检测结果 n×(cx,cy,w,h,score,class)
```

张量布局与数据类型的逐段对照见 [`docs/01-architecture.md`](docs/01-architecture.md)。

---

## 4. 快速开始

### 4.1 环境

| 阶段 | 环境 | 依赖 |
|---|---|---|
| 图重写 / 评测 | 任意 x86_64，Python ≥ 3.9 | `requirements/onnx-toolchain.txt` |
| RKNN 编译 | **x86_64 Linux**（Rockchip 无 Windows/macOS wheel） | `requirements/rknn-toolkit2.txt` |
| 板端运行 | ROCK 5B，Debian 12，`librknnrt 2.5.0`，`librga 1.10.1` | OpenCV、OpenMP、DRM |

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements/onnx-toolchain.txt
pip install -e .
```

### 4.2 从权重导出 ONNX

```bash
yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=False dynamic=False
```

导出必须关闭 `simplify` 与 `dynamic`：图重写按固定节点名匹配，任何算子融合都会改变名称；同时 decoder 的位置编码绑定 640×640，动态轴会让锚点失效。

### 4.3 切分与图重写

```bash
# Model A：neck 重写 + 抽取四路输出，同时写出 FP16 岛清单
dystar prefix best.onnx --output build/prefix.onnx \
    --reciprocal npu --split-p2

# Model B：decoder 抽取（reference 模式即最终产物）
dystar decoder best.onnx --output build/decoder.onnx --mode reference
```

`--split-p2` 依赖导出图中存在 `/model.15/Slice`、`/model.15/Slice_1` 组成的 P2 分段结构。若导出器已把该结构折叠，命令会给出明确错误，此时省略该参数即可（其余重写不受影响）。

可选的 decoder 加速重写（在 150q/2L 导出上验证，最终 300q 产物未应用）：

```bash
dystar attention best.onnx --output build/decoder_attn.onnx          # 注意力重打包
dystar decoder  best.onnx --output build/decoder_ps.onnx --mode per-scale
dystar decoder  best.onnx --output build/decoder_fd.onnx --mode folded --fold-box-logit
```

### 4.4 编译 RKNN

```bash
# Model A：混合量化（32 张等距校准图）
dystar compile-prefix build/prefix.onnx \
    --output build/prefix_hybrid.rknn \
    --work build/prefix_work \
    --calibration-images datasets/VisDrone2019-DET-train/images \
    --calibration-count 32

# Model B：纯 FP16
dystar compile-decoder build/decoder.onnx --output build/decoder_fp16.rknn
```

### 4.5 编译并运行板端

```bash
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build -j8

export LD_LIBRARY_PATH=$HOME/opencl_shim:$LD_LIBRARY_PATH   # Mali OpenCL shim，缺失则 GridSample 回退 CPU
export RTDETR_STRETCH=1        # 必须：直接拉伸到 640×640
export RTDETR_PACKED_BRIDGE=1  # 启用原生 NC1HWC2 交接
export OMP_NUM_THREADS=4

runtime/build/rtdetr_pipeline \
    --prefix build/prefix_hybrid.rknn \
    --decoder build/decoder_fp16.rknn \
    --images list.txt -n 3 --cores split --frames 200 --warmup 20
```

板端参数、环境变量与锁频脚本见 [`docs/05-runtime.md`](docs/05-runtime.md)。

---

## 5. 性能

单帧端到端（`--latency` 串行、n=25，RK3588 全锁：CPU `performance` 1.8/2.3/2.3 GHz、NPU 1.0 GHz、Mali 1.0 GHz、DDR 2.112 GHz）：

| 分段 | 执行单元 | 耗时 |
|---|---|---|
| backbone（Model A） | NPU ×3 | 99.2 ms |
| read（输出同步） | CPU | 0.1 ms |
| bridge（反量化 + 重排） | CPU · NEON + OpenMP | 2.8 ms |
| decoder（Model B） | NPU + Mali GPU | 108.8 ms |
| **端到端** | | **214.7 ms 最优 / 215.0 ms 均值**（稳态；首轮冷启动均值为 239 ms） |

同条件 FP16 整模型基线为 **321.9 ms 均值 / 320.2 ms 最优**，故 A/B 拆分 + 混合量化的延迟收益为 **1.50×（均值）/ 1.49×（最优）**。

并发（吞吐模式，`-N 120 --warmup 20`，`--cores split`，同一批 120 图）：

| 实例数 | 绑核 | 吞吐 | 折算单帧 | 相对 1 实例 |
|---|---|---|---|---|
| 1 | `CORE_0_1_2` | 4.32 FPS | 231 ms | 1.00× |
| 2 | `idx % 3` → `CORE_0/1` | 7.19 FPS | 139 ms | 1.66× |
| 3 | `idx % 3` → `CORE_0/1/2` | 9.88 FPS | 101 ms | 2.29× |
| 4 | 超订 | 10.19 FPS | 98 ms | 2.36× |
| 5 | 超订 | **10.53 FPS** | 95 ms | 2.44× |

同 3 实例配置下 FP16 整模型为 6.38 FPS，最终版 9.88 FPS，**1.55×**。3 实例扩展比 2.29×，瓶颈是 NPU 三核 + DDR 带宽共用（backbone/decoder 各慢 1.41×/1.48×），不是 GPU 串行化。

基线对照（同一次全锁会话，同一批 120 图，3 轮 `--latency`）：

| 构建 | 单帧均值 | 单帧最优 | 1 worker | 3 worker |
|---|---|---|---|---|
| FP32 ONNX（ONNX Runtime，intra=8） | 1424.2 ms | — | 0.70 FPS | — |
| 整模型 FP16（`rtdetr_mine_fp16.rknn`，300q/3L） | 321.9 ms | 320.2 ms | 2.93 FPS | 6.38 FPS |
| 整模型 FP16（`rtdetr_zepher_l1.rknn`，300q/1L） | 284.6 ms | 283.5 ms | 3.34 FPS | 7.26 FPS |
| 整模型 FP16（`rtdetr_zepher_q150l2.rknn`，150q/2L） | 290.7 ms | 289.7 ms | 3.32 FPS | 7.03 FPS |
| **最终双模型拆分（INT8 + FP16 岛）** | **215.0 ms** | **214.7 ms** | **4.32 FPS** | **9.88 FPS** |

相对 FP32 ONNX：单帧 **6.6×**、吞吐 **14.1×**；相对整模型 FP16：单帧 **1.50×**、吞吐 **1.55×**。

**三个前提，缺一个数字就不可比**：

1. **时钟必须全锁，含 DDR**。默认 `rknpu_ondemand` + `simple_ondemand` + `dmc_ondemand` 下，Mali 空载停在 300 MHz、DDR 停在 1.56 GHz，同一二进制同一张图的单帧延迟在 215 – 338 ms 之间漂移。只锁 NPU/GPU 不锁 DDR 时，均值仍在 217.7 – 241.7 ms 漂，最优值却稳定，容易被误读成“模型变快变慢”。`scripts/lock_freq.sh once` 现在会同时抬 `dmc/min_freq`。
2. **计时口径不能混**。`--latency` 一次只推一帧、等结果再推下一帧，量单帧延迟；吞吐模式持续灌帧，`[result] aggregate` 为「帧数 / 墙钟」，此时 `[stage] e2e` 含排队等待、随 `N` 线性放大（N=120 单 worker 实测 9465 ms），不可当延迟引用。
3. **首轮要丢掉**。全锁后第一轮均值 239 ms（冷启动），第二、三轮 216.7 / 215.0 ms；报数字用后两轮或最优值。

优化阶梯（**历史记录，均取自未锁频时期且对应 `.rknn` 已丢失，无法复测**，绝对值不可与上面两表对比；各阶段来自不同构建，仅示趋势，逐级说明见 [`docs/06-performance.md`](docs/06-performance.md)）：

```
465 ms  整模型 FP16
351 ms  A/B 拆分
300 ms  150q/2L 剪枝档
288 ms  + decoder per-scale
284 ms  + decoder folded
278 ms  + NPU 倒数 + P2 投影拆分
273 ms  + bridge OpenMP
```

---

## 6. 精度

统一协议：COCO bbox，`maxDets = [1, 10, 500]`（VisDrone 官方的 500 框上限），548 张 val，640×640 直接拉伸，末端不做 letterbox 逆变换。

| 模型 | AP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|
| RT-DETR-R18 基线 | 26.14 | 43.74 | 26.43 | 18.34 | 35.72 | 40.21 |
| DyStar-DETR · PyTorch FP32 | 30.45 | 49.33 | 31.49 | 22.72 | 40.88 | 40.67 |
| DyStar-DETR · ONNX FP32 | 30.45 | 49.33 | 31.49 | 22.72 | 40.89 | 40.69 |
| **DyStar-DETR · RKNN（最终）** | **30.01** | **48.81** | **30.97** | **22.34** | **40.29** | **41.75** |

相对 R18 基线净增 **AP +4.31 / AP50 +5.59 / AP75 +5.06**；相对 FP32 ONNX 的量化与图重写代价为 **AP −0.44 / AP50 −0.52**。

消融与对照：

| 配置 | AP | AP50 | 说明 |
|---|---|---|---|
| 150q / 2L 剪枝档 | 28.25 | 45.58 | AP 低 1.76；速度优势见 §5，产物已丢失无法复测 |
| 640×640 letterbox | 19.73 | 34.29 | 分布外：训练全程 stretch，无 padding |
| Ultralytics `val` | 33.10 | 52.30 | **非 COCO 口径，不与上表比较** |

关于评测器差异的完整取证见 [`docs/07-accuracy.md`](docs/07-accuracy.md)。结论是：同一份权重、同一输入，Ultralytics validator 比 `pycocotools` 高约 3 个 AP50 点，差异来自匹配排序（按 IoU 而非置信度）与精度包络积分（全点 vs 101 点插值），不是模型能力差异。本仓库只报告 COCO 口径。

---

## 7. 仓库结构

```
.
├── configs/
│   ├── model/dystar-detr-s3-p2-simam.yaml   # 33 层模型定义（300q / 3L）
│   └── data/visdrone.yaml                   # 数据集与 10 类清单
├── src/dystar/
│   ├── graph/                               # ONNX 图重写
│   │   ├── simam.py                         # 空间统计折叠 + NPU 倒数近似
│   │   ├── neck.py                          # 上采样前投影、P2 投影拆解、Model A 切分
│   │   ├── decoder.py                       # Model B 切分、per-scale / folded 重写
│   │   ├── attention.py                     # 跨尺度注意力重打包
│   │   └── spec.py                          # shape 与节点名契约
│   ├── build/                               # RKNN 编译（prefix / decoder / 校准）
│   ├── evaluate/coco.py                     # COCO 协议评测
│   └── cli.py                               # dystar 命令行
├── runtime/                                 # 板端 C++17
│   ├── include/  src/                       # 分配器 · RGA · 检测器 · 流水线
│   └── tools/detect_server.cc               # stdin/stdout 二进制服务
├── scripts/                                 # 构建与运行脚本
├── docs/                                    # 设计文档（01–07）
├── results/                                 # 实测数据（CSV）
└── patches/README.md                        # Ultralytics 侧修改点说明
```

`artifacts/`、`build/`、`datasets/`、`*.onnx`、`*.rknn`、`*.pt` 不入库：仓库只保留源码与实测数据，二进制产物按 §4 的命令在本地重建。

---

## 8. 已知限制

- 输入分辨率固定为 640×640。decoder 的锚点与位置编码与该尺度绑定，改成 640×384 会使分数整体塌陷（实测 PyTorch 同权重最高分从 0.94 降到 0.23），无法在不重训的前提下支持。
- 模型对方形画布上的大面积 padding 不鲁棒：letterbox 输入使 AP50 从 48.81 掉到 34.29，因此运行时必须 `RTDETR_STRETCH=1`。
- decoder 仍是端到端耗时的 52–57%，且最终 300q 产物未套用 per-scale / folded / 注意力重打包（这三项只在 150q/2L 上验证过）。
- 三个 NPU 实例各自持有一份 A/B 上下文，权重带宽与 DRAM 占用 ×3；4 实例以上因超订反而退化。
- 未使用 `rknn_dup_context`、未做 QAT、未对 decoder 做 INT8（该配置在运行时崩溃）。

---

## 9. 许可与致谢

本仓库的部署代码（`src/`、`runtime/`、`scripts/`）供研究与工程参考。模型定义与训练管线依赖 [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）与 [RT-DETR](https://github.com/lyuwenyu/RT-DETR)，相关衍生部分遵循其原始许可；StarNet 结构参考 [StarNet](https://github.com/xiaolai-sqlai/starnet)，SimAM 参考 [SimAM](https://github.com/ZjjConan/SimAM)。使用本仓库代码即表示同意上述许可约束。

数据集为 [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset)，版权归原作者所有。

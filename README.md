# DyStar-DETR-RK3588

面向无人机航拍密集小目标检测的 RT-DETR 改进模型，以及其在 Rockchip RK3588 上的完整部署实现。

- 精度：VisDrone 验证集 AP50 49.33%，RKNN 部署后 48.81%
- 延迟：单帧端到端 215.0 ms，三实例吞吐 9.88 FPS
- 平台：ROCK 5B（RK3588，8 核 CPU / 3× NPU Core / Mali-G610）

---

## 1. 结果

测试条件：ROCK 5B，Debian 12；CPU `performance` governor，NPU / Mali-G610 1.0 GHz，DDR 2.112 GHz；120 张 VisDrone 图像，640×640 拉伸输入；延迟取自 `--latency`（n=25），吞吐取自 `-N 120 --warmup 20`。

| 指标 | 数值 |
|---|---|
| 精度协议 | COCO bbox，`maxDets = [1, 10, 500]`，548 张验证图 |
| 精度（PyTorch / ONNX FP32） | AP 30.45 / AP50 49.33 |
| 精度（RKNN 300q/3L） | AP 30.01 / AP50 48.81 |
| 量化代价 | AP −0.44 / AP50 −0.52 |
| 单帧延迟 | 215.0 ms 均值 / 214.7 ms 最优 |
| 吞吐 | 4.32 FPS（单实例） / 9.88 FPS（三实例） |

基线对照（同一批次、同一锁定频率）：

| 构建 | 单帧均值 | 单帧最优 | 单实例 | 三实例 |
|---|---|---|---|---|
| FP32 ONNX（ONNX Runtime，intra=8） | 1424.2 ms | — | 0.70 FPS | — |
| 整模型 FP16 RKNN | 321.9 ms | 320.2 ms | 2.93 FPS | 6.38 FPS |
| **双模型拆分（INT8 + FP16）** | **215.0 ms** | **214.7 ms** | **4.32 FPS** | **9.88 FPS** |

相对 FP32 ONNX：延迟 6.6×，吞吐 14.1×。相对整模型 FP16：延迟 1.50×，吞吐 1.55×。

---

## 2. 模型结构

配置文件 `configs/model/dystar-detr-s3-p2-simam.yaml`（33 层）。

**Backbone**：StarNet-S3，`base_dim=32`、`depths=[2,2,8,4]`、`mlp_ratio=4`。每个 `Block` 由 7×7 depthwise 卷积与两条 1×1 分支逐元素相乘构成，激活为 ReLU6。四个阶段输出 64 / 128 / 256 / 512 通道，对应 160 / 80 / 40 / 20 分辨率。

**Neck**：移除 AIFI 与 P6，采用四尺度双向融合。Top-down 路径自 P5 起三次上采样，与 P4、P3、P2 侧向连接；bottom-up 路径三次 stride-2 下采样，与同尺度特征再次融合。每个融合节点为 `Cat → C3k2(256) → SimAM`，共 6 个 SimAM，分别位于层 12 / 16 / 20 / 24 / 28 / 32，即每次融合的末端。

**Decoder**：标准 RT-DETR decoder，输入 P2 / P3 / P4 / P5 四尺度特征（均为 256 通道），`num_queries=300`、`num_decoder_layers=3`、8 头注意力、`d_ffn=1024`、`eval_idx=-1`、`learnt_init_query=False`，输出 `[1, 300, 14]`（4 个框坐标 + 10 类分数）。

相对 RT-DETR-R18 基线的精度变化：AP 26.14 → 30.45，AP50 43.74 → 49.33，APs 18.34 → 22.72。

---

## 3. 部署方案

### 3.1 模型切分

| 模型 | 内容 | 精度 | 输入 | 输出 |
|---|---|---|---|---|
| Model A | backbone + neck | INT8 为主，6 个 SimAM 与 P5 为 FP16 | `[1,3,640,640]` uint8 | 4 路特征 `256×160×160 / 256×80×80 / 256×40×40 / 256×20×20` |
| Model B | decoder | FP16 | 上述 4 路特征 | `[1,300,14]` |

Model A 采用 `w8a8`、per-channel 量化、`optimization_level=3`；6 个 SimAM 子图以 `custom_hybrid` 声明为 FP16。Model B 不量化：`GridSample` 无 INT8 kernel，整体 INT8 量化在运行时不可用。

### 3.2 算子调度

`GridSample` 通过 `op_target` 绑定至 Mali-G610（OpenCL），注意力权重乘法保留在 NPU。两项 `disable_rules`（`squeeze_nd_mul`、`fuse_mul_into_gemm`）阻止工具链改变张量秩，保证运行时交接层可以按固定布局解析。

### 3.3 图重写

Model A 导出后执行四项重写，均在 ONNX 层完成并通过 `onnx.checker`：

1. SimAM 空间统计折叠：`ReduceMean / ReduceSum / Pow` 折叠为 `GlobalAveragePool` 与 `Mul`；
2. NPU 倒数近似：`Div` 替换为 24 段斜坡基函数加两次 Newton 迭代，仅使用 `Conv / Clip / Mul / Sub / Reshape`；
3. 上采样前投影拆分：消除 640 通道 `Concat`，低分辨率分支的 1×1 卷积提前到上采样之前；
4. P2 投影拆解：640→256 卷积拆为四段累加，避免 640 通道张量实体化。

### 3.4 运行时

C++17 实现，三阶段流水线（preprocess / NPU / postprocess），队列容量 16，默认 2 / 3 / 1 个工作线程。

- 预处理：RGA 硬件缩放与色彩转换，直接写入预分配的 DMA 缓冲；
- 输入：`rknn_set_io_mem` 绑定 NPU 输入内存，符号位翻转后送入；
- 交接：兼容的 FP16 特征经 fd 共享零拷贝，三路 INT8 特征由 NEON + OpenMP 反量化并重排为 NC1HWC2；
- 调度：三实例按 `CORE_0 / CORE_1 / CORE_2` 绑核，`rknn_set_core_mask` 设定；
- 后处理：置信度过滤与框解码，RT-DETR 无需 NMS。

分段耗时（单实例）：backbone 99.2 ms、read 0.1 ms、bridge 2.8 ms、decoder 108.8 ms。

---

## 4. 仓库结构

```
configs/model/          模型 YAML
src/dystar/             导出、切分、图重写、量化编译、评测
runtime/                C++17 推理运行时（含 CMake）
scripts/                模型构建与锁频脚本
docs/                   架构、模型、图重写、量化、运行时、性能、精度
results/                精度与性能实测数据（CSV）
patches/                Ultralytics 侧修改点说明
```

---

## 5. 快速开始

### 5.1 环境

- 训练与导出：Python 3.10+，PyTorch，`ultralytics==8.0.201` 定制分支（见 `patches/README.md`）
- 量化：`rknn-toolkit2==2.5.0`
- 板端：`librknnrt 2.5.0`、`librga 1.10.1`、OpenCV、CMake 3.10+

### 5.2 导出与编译

```bash
python -m dystar.cli export   --config configs/model/dystar-detr-s3-p2-simam.yaml --output artifacts/onnx/model.onnx
python -m dystar.cli split    --source artifacts/onnx/model.onnx --output-dir artifacts/split
python -m dystar.cli compile-prefix  --source artifacts/split/prefix.onnx  --output artifacts/prefix_hybrid.rknn --calib dataset/images --calib-count 32
python -m dystar.cli compile-decoder --source artifacts/split/decoder.onnx --output artifacts/decoder_fp16.rknn
```

### 5.3 板端构建与运行

```bash
sudo scripts/lock_freq.sh once

cd runtime && mkdir -p build && cd build && cmake .. && make -j4
export LD_LIBRARY_PATH=$HOME/opencl_shim
./build/rtdetr_pipeline -m ../../artifacts/prefix_hybrid.rknn --decoder ../../artifacts/decoder_fp16.rknn \
    --image-list images.txt -n 3 -N 120 --warmup 20 --cores split
```

### 5.4 精度评测

```bash
python tools/dump_predictions.py --model artifacts/onnx/model.onnx --images dataset/images --output predictions.json
python -m dystar.cli evaluate --predictions predictions.json --annotations dataset/annotations --output results/accuracy.json
```

---

## 6. 文档

| 文档 | 内容 |
|---|---|
| [docs/01-architecture.md](docs/01-architecture.md) | 端到端数据流、进程与线程模型、内存路径 |
| [docs/02-model.md](docs/02-model.md) | Backbone / Neck / Decoder 结构与参数 |
| [docs/03-graph-rewrite.md](docs/03-graph-rewrite.md) | ONNX 导出、A/B 切分、算子重写与验证 |
| [docs/04-quantization.md](docs/04-quantization.md) | RKNN 编译参数、混合精度清单、校准集 |
| [docs/05-runtime.md](docs/05-runtime.md) | 构建、命令行、环境变量、锁频、零拷贝 |
| [docs/06-performance.md](docs/06-performance.md) | 分段耗时、并发扩展、基线对照、瓶颈 |
| [docs/07-accuracy.md](docs/07-accuracy.md) | 评测协议、精度表、输入几何、量化代价 |

---

## 7. 许可

Apache License 2.0，见 `LICENSE`。

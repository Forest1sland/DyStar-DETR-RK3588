# 07 · 精度：协议、仲裁与对照

## 7.1 为什么只报 COCO 口径

同一份权重、同一批 548 张验证图、同样的 640×640 拉伸输入，三个评测器给出三个不同的 AP50：

| 评测器 | AP50 | AP50-95 | 说明 |
|---|---|---|---|
| Ultralytics `model.val()` | 52.30 | 33.10 | 框架内部口径 |
| `pycocotools`（`maxDets=300`） | 49.33 | 31.49 | 标准 COCO |
| 板端自建 `evaluate.py` | 49.33 | 30.45 | 101 点插值，读 `labels/*.txt` |
| `pycocotools`（`maxDets=500`） | 49.33 | 30.45 | VisDrone 协议 |

AP50 上 `pycocotools` 与板端脚本**完全一致**（49.33），说明检测结果本身没有歧义；差异只出现在 AP50-95，且可由 `maxDets` 与插值方式解释：

- `maxDets=300 → 500`：允许多保留 200 个低分框。AP50 不变（低分框不影响高 IoU 阈值下的召回），但 AP50-95 从 31.49 降到 30.45——更多低分框在高 IoU 区间拉低了精度包络。**AP 对 `maxDets` 不是单调的**。
- 101 点插值与全点积分的差别在 0.01 量级，远小于评测器之间的差异。

因此本仓库统一采用 **COCO bbox + `maxDets=[1,10,500]`**，与 VisDrone 官方协议一致（报 AP / AP50 / AP75 / AR^max=1/10/500，IoU 0.50:0.05:0.95 十档，每图最多 500 个高分框）。

## 7.2 Ultralytics 口径为什么高 3 个点

`model.val()` 与 COCO 的差异不在输入，而在两处实现：

| 环节 | Ultralytics `engine/validator.py` | COCO / 板端脚本 |
|---|---|---|
| 匹配顺序 | 按 **IoU 从大到小** 排序，同一 GT 只保留 IoU 最高的预测框 | 按**置信度**排序，贪心匹配 |
| 精度积分 | `utils/metrics.py:ap_per_class` 用 `np.trapz(np.interp(...))` 做**全点连续积分** | 101 点插值 |
| GT 来源 | 自己的 `labels.cache`（缓存文件） | 直接读 `labels/*.txt` |

把 `ap_per_class` 与 `match_predictions` 单独拿出来，在导出的原始预测上复算，得到 **55.94**——既不等于 52.30，也不等于 49.33。这说明该口径**强依赖 `val()` 的内部状态**（缓存、预处理张量、类别映射），无法在框架外复现。

结论：**不把 Ultralytics 评测搬到板端**。除了口径不可移植，板上也没有 `torch`/`torchvision`，`.pt` 根本加载不了。跨平台对比一律用 COCO。

> 注：`52.30` 曾被误认为“模型更强”的证据。实测 `model.val(imgsz=640, batch=8, rect=False, workers=0)` 时，每个 batch 的输入张量都是 `(2,3,640,640)` uint8，走 `BaseDataset.load_image(rect=False)` 的 `cv2.resize(im, (640,640))` **直接拉伸**——既没有 letterbox，也不是 640×384。输入与板端完全一致，差异纯粹来自评测器。

## 7.3 最终精度（COCO，`maxDets=500`）

548 张 val，640×640 拉伸，端到端无 letterbox 逆变换：

| 模型 | AP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|
| RT-DETR-R18 基线 | 26.14 | 43.74 | 26.43 | 18.34 | 35.72 | 40.21 |
| DyStar · PyTorch FP32 | 30.45 | 49.33 | 31.49 | 22.72 | 40.88 | 40.67 |
| DyStar · ONNX FP32 | 30.45 | 49.33 | 31.49 | 22.72 | 40.89 | 40.69 |
| **DyStar · RKNN 300q/3L** | **30.01** | **48.81** | **30.97** | **22.34** | **40.29** | **41.75** |

- **结构收益**（相对 R18 基线）：AP +4.31、AP50 +5.59、AP75 +5.06、APs +4.38。小目标（APs）提升最明显，与“接入 P2 高分辨率特征”的设计意图一致。
- **部署代价**（RKNN 相对 ONNX FP32）：AP −0.44、AP50 −0.52。这是混合量化 + 五项图重写的真实代价，不含任何输入几何变化。
- **PyTorch 与 ONNX 完全一致**（AP 30.45 / AP50 49.33，逐位相同），说明导出本身无损。

基线说明：`RT-DETR-R18` 与 DyStar 的参数量相差约一倍，直接比较并不完全公平；若需要与 RT-DETR-L 对比，需另取对应权重按同一流程复测。

## 7.4 消融

| 配置 | AP | AP50 | 说明 |
|---|---|---|---|
| 300q / 3L（最终） | 30.01 | 48.81 | — |
| 150q / 2L（剪枝档） | 28.25 | 45.58 | AP −1.76；其速度剖面（272.7 ms / 11.76 FPS）取自未锁频且产物已丢失，不可复现，不参与结论 |
| 192 图子集 · 300q3L | — | 49.80 | 早期横向对比 |
| 192 图子集 · 150q2L | — | 46.43 | 同上 |
| 192 图子集 · 150q1L | — | 44.68 | 同上 |

150q 档的精度损失主要来自 query 数（300 → 150）而非层数：VisDrone 单图目标数可达上百，150 个 query 在密集场景下会漏检。

## 7.5 输入几何的三个反例

### letterbox（640×640，上下补零）

1920×1080 → 640×360，上下各 140 px 黑边：**AP50 34.29 / AP 19.73**。

这不是 bug。训练全程使用 `v8_transforms(..., stretch=True)`，模型从未见过大面积 padding；letterbox 属于分布外输入。运行时必须 `RTDETR_STRETCH=1`。

### 640×384 rect（省算力的尝试）

动机：把输入压到 640×384 可省 40% 像素。实测（PyTorch 同权重，三张图，取最高分）：

| 几何 | 图 1 | 图 2 | 图 3 |
|---|---|---|---|
| stretch 640×640 | 0.944 | 0.946 | 0.919 |
| letterbox 640×640 | 0.947 | 0.949 | 0.915 |
| **rect 640×384** | **0.227** | **0.305** | **0.160** |

ONNX FP32 全量 548 张 rect 输入：每图最高分均值 **0.127**、p99 **0.090**、分数 ≥0.25 的框仅 **1449** 个（拉伸输入为 55338 个）——mAP 计算完全失效。

原因：decoder 的锚点与位置编码在导出时按 640×640 固化，输入尺度一变，参考点全部错位。**不重训无法支持**，该方向已放弃。

### 640×384 的 RKNN 构建

`--split-p2-projection` 在 640×384 的新导出图上直接报 `KeyError: '/model.15/Slice'`：新导出器已把 P2 的互补切片折叠掉。这也是 `docs/03` §3.6 记录的结构差异。

## 7.6 复现命令

```bash
# 1) 导出 ONNX（640×640，opset 17，不简化）
yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=False dynamic=False

# 2) 导出原始预测：每图 300×14 float32，按图片列表顺序拼接
python tools/dump_predictions.py best.onnx val548.txt predictions.raw

# 3) COCO 评测
dystar eval predictions.raw \
    --images val548.txt \
    --images-dir datasets/VisDrone2019-DET-val/images \
    --labels-dir datasets/VisDrone2019-DET-val/labels \
    --json results/accuracy_rknn.json
```

板端产物同理由板端脚本按同一格式（`N×300×14` float32、按列表顺序）落盘，再拷回主机用第 3 步评测。

评测器的 `maxDets` 固定为 `[1, 10, 500]`，不要改成 COCO 默认的 `[1, 10, 100]`——VisDrone 的密集场景下会把 AP 压低 1 个点以上。

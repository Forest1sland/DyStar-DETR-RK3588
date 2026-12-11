"""COCO-protocol evaluation of raw decoder outputs.

The decoder emits ``[queries, 4 + classes]`` per image, which is exactly what
``predictions.raw`` stores as float32.  This module rebuilds a COCO ground truth
from the YOLO-format labels, converts the normalised ``cxcywh`` predictions to
absolute ``xywh`` boxes, and runs ``pycocotools`` with ``maxDets = [1, 10, 500]``
- the VisDrone evaluation protocol, and the only number this project reports.

No framework validator is involved: the Ultralytics validator sorts matches by
IoU and integrates the precision envelope at every recall point, which yields a
systematically higher AP than the COCO definition and cannot be reproduced
outside its own state.  See docs/07-accuracy.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MAX_DETS = (1, 10, 500)


@dataclass
class Metrics:
    """COCO bbox metrics, all in percent."""

    AP: float
    AP50: float
    AP75: float
    APs: float
    APm: float
    APl: float
    AR1: float
    AR10: float
    AR500: float
    images: int
    detections: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def load_predictions(path: Path, queries: int = 300, num_classes: int = 10) -> np.ndarray:
    """Load a ``predictions.raw`` file and validate its shape."""
    data = np.fromfile(Path(path), dtype=np.float32)
    width = 4 + num_classes
    if data.size % (queries * width) != 0:
        raise ValueError(
            f"{path} does not hold a whole number of [{queries}, {width}] blocks"
        )
    return data.reshape(-1, queries, width)


def read_image_list(path: Path) -> list[str]:
    """Read one image path per line; the stem is the label file name."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def _image_size(image_path: Path) -> tuple[int, int]:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"cannot read {image_path}")
    return image.shape[1], image.shape[0]


def _ground_truth(
    stems: list[str], images_dir: Path, labels_dir: Path, num_classes: int
) -> tuple[dict, list[str]]:
    images, annotations = [], []
    annotation_id = 1
    missing = []
    for image_id, stem in enumerate(stems, start=1):
        path = images_dir / f"{stem}.jpg"
        if not path.is_file():
            path = images_dir / f"{stem}.png"
        if not path.is_file():
            missing.append(stem)
            continue
        width, height = _image_size(path)
        images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        label = labels_dir / f"{stem}.txt"
        if not label.is_file():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, w, h = parts
            cls = int(float(cls))
            if not 0 <= cls < num_classes:
                continue
            cx, cy, w, h = (float(v) for v in (cx, cy, w, h))
            box_w, box_h = w * width, h * height
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": cls,
                    "bbox": [cx * width - box_w / 2, cy * height - box_h / 2, box_w, box_h],
                    "area": box_w * box_h,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
    if missing:
        raise FileNotFoundError(f"{len(missing)} images are missing, e.g. {missing[:3]}")
    return {"images": images, "annotations": annotations}, [image["file_name"] for image in images]


def _detections(
    predictions: np.ndarray, stems: list[str], images_dir: Path, num_classes: int
) -> list[dict]:
    results = []
    for index, stem in enumerate(stems):
        path = images_dir / f"{stem}.jpg"
        if not path.is_file():
            path = images_dir / f"{stem}.png"
        width, height = _image_size(path)
        rows = predictions[index]
        boxes = rows[:, :4]
        scores = rows[:, 4:]
        labels = scores.argmax(axis=1)
        confidence = scores.max(axis=1)
        centres = boxes[:, :2] * np.array([width, height], dtype=np.float32)
        sizes = boxes[:, 2:] * np.array([width, height], dtype=np.float32)
        for label, score, centre, size in zip(labels, confidence, centres, sizes):
            box_w, box_h = float(size[0]), float(size[1])
            results.append(
                {
                    "image_id": index + 1,
                    "category_id": int(label),
                    "bbox": [float(centre[0]) - box_w / 2, float(centre[1]) - box_h / 2, box_w, box_h],
                    "score": float(score),
                    "area": box_w * box_h,
                }
            )
    for index, result in enumerate(results, start=1):
        result["id"] = index
    return results


def evaluate_predictions(
    predictions_path: Path,
    image_list: Path,
    images_dir: Path,
    labels_dir: Path,
    *,
    queries: int = 300,
    num_classes: int = 10,
) -> Metrics:
    """Evaluate one ``predictions.raw`` file with the COCO bbox protocol."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    stems = [Path(name).stem for name in read_image_list(image_list)]
    predictions = load_predictions(predictions_path, queries, num_classes)
    if len(stems) != predictions.shape[0]:
        raise ValueError(
            f"{len(stems)} images listed but {predictions.shape[0]} prediction blocks found"
        )

    dataset, _ = _ground_truth(stems, Path(images_dir), Path(labels_dir), num_classes)
    results = _detections(predictions, stems, Path(images_dir), num_classes)

    ground_truth = COCO()
    ground_truth.dataset = dataset
    ground_truth.createIndex()
    detections = ground_truth.loadRes(results)

    evaluator = COCOeval(ground_truth, detections, "bbox")
    evaluator.params.maxDets = list(MAX_DETS)
    evaluator.params.imgIds = sorted(image["id"] for image in dataset["images"])
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    values = [100.0 * float(value) for value in evaluator.stats]
    return Metrics(
        AP=values[0],
        AP50=values[1],
        AP75=values[2],
        APs=values[3],
        APm=values[4],
        APl=values[5],
        AR1=values[6],
        AR10=values[7],
        AR500=values[8],
        images=len(dataset["images"]),
        detections=len(results),
    )


__all__ = ["MAX_DETS", "Metrics", "evaluate_predictions", "load_predictions", "read_image_list"]

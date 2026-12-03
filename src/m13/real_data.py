import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

from m13.ai_signal.matcher import map_coco_label
from m13.contracts.config_loader import load_ontology
from m13.contracts.schemas import NormalizedBox, NormalizedFrame
from m13.rules_signal.engine import _compute_occlusion_ratio

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

AUTO_CLASSES = {"car", "bus", "truck", "traffic light", "motorcycle", "bicycle", "traffic sign", "pedestrian"}


def _ensure_coco128(data_root: Path) -> Path:
    extract_dir = data_root / "coco128"
    if (extract_dir / "images" / "train2017").exists():
        return extract_dir
    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / "coco128.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(COCO128_URL, str(zip_path))
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(str(data_root))
    return extract_dir


def _parse_yolo_gt(label_path: Path, width: int, height: int, ontology: Dict) -> List[NormalizedBox]:
    if not label_path.exists():
        return []
    boxes: List[NormalizedBox] = []
    for idx, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        if cls_id >= len(COCO_NAMES):
            continue
        mapped = map_coco_label(COCO_NAMES[cls_id], ontology)
        if mapped is None:
            continue
        xc, yc, bw, bh = [float(x) for x in parts[1:5]]
        x1 = max(0.0, (xc - bw / 2.0) * width)
        y1 = max(0.0, (yc - bh / 2.0) * height)
        x2 = min(float(width), (xc + bw / 2.0) * width)
        y2 = min(float(height), (yc + bh / 2.0) * height)
        boxes.append(NormalizedBox(box_id=f"gt_{idx}", label=mapped, x1=x1, y1=y1, x2=x2, y2=y2, occluded=False))

    # Auto-set true geometric occluded flag on clean GT
    for i, b in enumerate(boxes):
        others = [o for k, o in enumerate(boxes) if k != i]
        if _compute_occlusion_ratio(b, others) >= 0.15:
            b.occluded = True
    return boxes


def prepare_real_street_dataset(
    root_dir: str | Path = ".",
    max_images: int = 10,
) -> Tuple[List[NormalizedFrame], Dict[str, List[NormalizedBox]]]:
    """Tải ảnh đường phố thật + nhãn Ground Truth thật từ COCO128, tiêm lỗi vào 4 ảnh giả lập bài nộp annotator và chạy YOLOv8n thật."""
    root = Path(root_dir)
    real_dir = root / "data" / "real_street"
    ann_cache_path = real_dir / "real_annotations.json"
    ai_cache_path = real_dir / "real_yolov8n_preds.json"

    if ann_cache_path.exists() and ai_cache_path.exists():
        frames_raw = json.loads(ann_cache_path.read_text(encoding="utf-8"))
        ai_raw = json.loads(ai_cache_path.read_text(encoding="utf-8"))
        frames = [NormalizedFrame(**f) for f in frames_raw]
        ai_cache = {k: [NormalizedBox(**b) for b in v] for k, v in ai_raw.items()}
        return frames, ai_cache

    ontology = load_ontology(root / "config" / "ontology_coco_bdd100k.yaml")
    coco_dir = _ensure_coco128(root / "data" / "raw_downloads")
    img_dir = coco_dir / "images" / "train2017"
    lbl_dir = coco_dir / "labels" / "train2017"

    candidates = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = _parse_yolo_gt(lbl_dir / f"{img_path.stem}.txt", w, h, ontology)
        vehicle_count = sum(1 for b in gt_boxes if b.label in {"car", "bus", "truck", "motorcycle", "traffic light", "traffic sign", "bicycle"})
        if vehicle_count >= 2 and len(gt_boxes) >= 3:
            candidates.append((vehicle_count * 2 + len(gt_boxes), img_path, w, h, gt_boxes))

    # Pick top automotive street photos
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:max_images]

    real_dir.mkdir(parents=True, exist_ok=True)
    out_img_dir = real_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    frames: List[NormalizedFrame] = []
    for idx, (_, src_img_path, w, h, gt_boxes) in enumerate(selected):
        dst_img = out_img_dir / src_img_path.name
        if not dst_img.exists():
            dst_img.write_bytes(src_img_path.read_bytes())

        boxes = [b.model_copy(deep=True) for b in gt_boxes]

        # Giả lập lỗi annotator thực tế trên 4 ảnh đầu, giữ 6 ảnh còn lại là nhãn thật sạch
        if idx == 0 and len(boxes) >= 2:
            # Lỗi 1: Annotator bỏ sót vật thể lớn nhất + tắt cờ occluded trên các box chồng nhau (P-008)
            biggest_idx = max(range(len(boxes)), key=lambda i: boxes[i].area)
            boxes.pop(biggest_idx)
            for b in boxes:
                b.occluded = False
        elif idx == 1 and len(boxes) >= 2:
            # Lỗi 2: Trộn nhãn bài Segmentation (P-010) + đổi nhầm class vật thể lớn nhất
            boxes[0].label = "area/direct"
            boxes[1].label = "pedestrian" if boxes[1].label != "pedestrian" else "car"
        elif idx == 2 and len(boxes) >= 2:
            # Lỗi 3: Vẽ lỏng khung box lớn nhất (lệch biên) + thêm 1 box rác 5x6px (P-012)
            b = boxes[0]
            dx, dy = b.width * 0.25, b.height * 0.25
            b.x1 = max(0.0, b.x1 - dx)
            b.y1 = max(0.0, b.y1 - dy)
            b.x2 = min(float(w), b.x2 + dx)
            b.y2 = min(float(h), b.y2 + dy)
            boxes.append(NormalizedBox(box_id="gt_tiny", label="car", x1=50, y1=50, x2=55, y2=56, occluded=False))
        elif idx == 3 and len(boxes) >= 1:
            # Lỗi 4: Tắt cờ occluded trên toàn bộ ảnh (P-008)
            for b in boxes:
                b.occluded = False

        frames.append(
            NormalizedFrame(
                frame_id=src_img_path.name,
                frame_index=idx,
                image_path=str(dst_img),
                width=w,
                height=h,
                annotator="real_coco_gt_pilot",
                cvat_task_id=90,
                cvat_job_id=298,
                human_boxes=boxes,
            )
        )

    # Chạy YOLOv8n thật trên tất cả ảnh đường phố thật
    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    ai_cache: Dict[str, List[NormalizedBox]] = {}
    for fr in frames:
        res = model.predict(fr.image_path, conf=0.15, verbose=False)[0]
        preds: List[NormalizedBox] = []
        for k, box in enumerate(res.boxes):
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            raw_name = res.names[cls_id]
            preds.append(
                NormalizedBox(
                    box_id=f"yolo_{k}",
                    label=raw_name,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=conf,
                )
            )
        ai_cache[fr.frame_id] = preds

    ann_cache_path.write_text(json.dumps([f.model_dump() for f in frames], ensure_ascii=False, indent=2), encoding="utf-8")
    ai_cache_path.write_text(
        json.dumps({k: [b.model_dump() for b in v] for k, v in ai_cache.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return frames, ai_cache

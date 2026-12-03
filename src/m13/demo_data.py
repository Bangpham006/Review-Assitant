import json
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np

from m13.contracts.schemas import NormalizedBox, NormalizedFrame


def _draw_road_scene(width: int, height: int, dark: bool = False, blur: bool = False, boxes_to_draw: List[Tuple[str, Tuple[int, int, int, int]]] | None = None) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky & Road
    sky_color = (22, 18, 15) if dark else (215, 185, 145)
    road_color = (28, 28, 30) if dark else (95, 95, 100)
    horizon = int(height * 0.45)
    img[:horizon, :] = sky_color
    img[horizon:, :] = road_color

    # Subtle texture / road lane lines so Laplacian isn't 0 on sharp day images
    rng = np.random.default_rng(42 if not dark else 99)
    noise = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    lane_color = (80, 80, 75) if dark else (235, 235, 230)
    cv2.line(img, (int(width * 0.15), height), (int(width * 0.42), horizon), lane_color, 3)
    cv2.line(img, (int(width * 0.85), height), (int(width * 0.58), horizon), lane_color, 3)
    cv2.line(img, (int(width * 0.50), height), (int(width * 0.50), horizon + 20), (0, 200, 230) if not dark else (20, 70, 80), 2)

    # Stylized buildings / trees along horizon
    b_color = (20, 20, 24) if dark else (130, 125, 120)
    for x in range(20, width - 80, 140):
        bh = 90 + (x % 60)
        cv2.rectangle(img, (x, horizon - bh), (x + 100, horizon), b_color, -1)
        cv2.rectangle(img, (x, horizon - bh), (x + 100, horizon), (50, 50, 55), 1)

    # Draw stylized objects
    palette = {
        "car": (175, 110, 60) if not dark else (45, 35, 30),
        "truck": (120, 140, 160) if not dark else (40, 42, 48),
        "pedestrian": (70, 90, 210) if not dark else (35, 40, 70),
        "rider": (60, 170, 200) if not dark else (35, 55, 65),
        "traffic light": (40, 40, 40) if not dark else (20, 22, 20),
        "traffic sign": (40, 60, 200) if not dark else (30, 35, 70),
    }
    for cls_name, (x1, y1, x2, y2) in (boxes_to_draw or []):
        c = palette.get(cls_name, (140, 140, 140))
        cv2.rectangle(img, (x1, y1), (x2, y2), c, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (240, 240, 240) if not dark else (45, 45, 45), 2)
        if cls_name == "traffic light" and not dark:
            cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), 6, (40, 230, 60), -1)

    if blur:
        img = cv2.GaussianBlur(img, (15, 15), 0)
    return img


def generate_mvp_sample_dataset(base_dir: str | Path = "data/fixtures") -> Tuple[List[NormalizedFrame], Dict[str, List[NormalizedBox]]]:
    """Tạo bộ 10 ảnh mẫu mô phỏng đầy đủ các ca lỗi thực tế G06 + ảnh sạch để chạy MVP ngay."""
    base = Path(base_dir)
    img_dir = base / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    W, H = 960, 540
    specs = [
        # 1. CRITICAL: Sót pedestrian ngay trước mũi xe + quên occluded >=15% (P-008)
        {
            "frame_id": "G06_B023.jpg",
            "frame_index": 22,
            "dark": False,
            "blur": False,
            "draw": [
                ("car", (180, 270, 410, 430)),
                ("car", (350, 285, 560, 440)),
                ("pedestrian", (465, 290, 520, 460)),
            ],
            "human": [
                NormalizedBox(box_id="b1", label="car", x1=180, y1=270, x2=410, y2=430, occluded=False),
                NormalizedBox(box_id="b2", label="car", x1=350, y1=285, x2=560, y2=440, occluded=False),
            ],
            "ai": [
                NormalizedBox(box_id="a1", label="car", x1=182, y1=272, x2=408, y2=428, confidence=0.92),
                NormalizedBox(box_id="a2", label="car", x1=352, y1=286, x2=558, y2=438, confidence=0.90),
                NormalizedBox(box_id="a3", label="person", x1=465, y1=290, x2=520, y2=460, confidence=0.88),
            ],
        },
        # 2. CRITICAL: Trộn nhãn bài Segmentation 'area/direct' (P-010) + sai class car -> truck
        {
            "frame_id": "G06_S051.jpg",
            "frame_index": 50,
            "dark": False,
            "blur": False,
            "draw": [
                ("car", (220, 280, 420, 410)),
                ("pedestrian", (620, 280, 675, 435)),
            ],
            "human": [
                NormalizedBox(box_id="b1", label="area/direct", x1=100, y1=360, x2=850, y2=520, occluded=False),
                NormalizedBox(box_id="b2", label="car", x1=220, y1=280, x2=420, y2=410, occluded=False),
                NormalizedBox(box_id="b3", label="car", x1=620, y1=280, x2=675, y2=435, occluded=False),
            ],
            "ai": [
                NormalizedBox(box_id="a1", label="car", x1=222, y1=282, x2=418, y2=408, confidence=0.91),
                NormalizedBox(box_id="a2", label="person", x1=620, y1=280, x2=675, y2=435, confidence=0.86),
            ],
        },
        # 3. SHOULD_FIX / MUST_FIX: Cảnh tối mờ đèn giao thông (P-017) + khung lệch biên
        {
            "frame_id": "G06_B080.jpg",
            "frame_index": 79,
            "dark": True,
            "blur": True,
            "draw": [
                ("traffic light", (440, 110, 475, 195)),
                ("car", (260, 290, 470, 420)),
            ],
            "human": [
                NormalizedBox(box_id="b1", label="traffic light", x1=440, y1=110, x2=475, y2=195, occluded=False),
                NormalizedBox(box_id="b2", label="car", x1=220, y1=265, x2=510, y2=445, occluded=False),
            ],
            "ai": [
                NormalizedBox(box_id="a1", label="traffic light", x1=442, y1=112, x2=474, y2=194, confidence=0.72),
                NormalizedBox(box_id="a2", label="car", x1=260, y1=290, x2=470, y2=420, confidence=0.84),
            ],
        },
        # 4. SHOULD_FIX: Box lỗi hình học quá nhỏ 6x7px (P-012) + vẽ dư 1 box car trên vùng trống
        {
            "frame_id": "G06_B044.jpg",
            "frame_index": 43,
            "dark": False,
            "blur": False,
            "draw": [
                ("car", (150, 290, 330, 415)),
            ],
            "human": [
                NormalizedBox(box_id="b1", label="car", x1=150, y1=290, x2=330, y2=415, occluded=False),
                NormalizedBox(box_id="b2", label="car", x1=680, y1=295, x2=790, y2=395, occluded=False),
                NormalizedBox(box_id="b3", label="pedestrian", x1=500, y1=260, x2=506, y2=267, occluded=False),
            ],
            "ai": [
                NormalizedBox(box_id="a1", label="car", x1=152, y1=292, x2=328, y2=412, confidence=0.93),
            ],
        },
        # 5. AUTO_PASS (Test chống nhiễu ảnh đêm sạch!): Ảnh tối nhưng nhãn khớp 100%
        {
            "frame_id": "G06_NIGHT_CLEAN.jpg",
            "frame_index": 12,
            "dark": True,
            "blur": False,
            "draw": [
                ("car", (320, 290, 520, 420)),
            ],
            "human": [
                NormalizedBox(box_id="b1", label="car", x1=320, y1=290, x2=520, y2=420, occluded=False),
            ],
            "ai": [
                NormalizedBox(box_id="a1", label="car", x1=322, y1=291, x2=518, y2=419, confidence=0.91),
            ],
        },
        # 6. AUTO_PASS (Test chống báo lỗi giả COCO!): Có traffic sign + rider <-> person
        {
            "frame_id": "G06_SIGN_RIDER_CLEAN.jpg",
            "frame_index": 15,
            "dark": False,
            "blur": False,
            "draw": [
                ("traffic sign", (740, 150, 790, 205)),
                ("rider", (410, 265, 480, 420)),
            ],
            "human": [
                NormalizedBox(box_id="b1", label="traffic sign", x1=740, y1=150, x2=790, y2=205, occluded=False),
                NormalizedBox(box_id="b2", label="rider", x1=410, y1=265, x2=480, y2=420, occluded=False),
            ],
            "ai": [
                NormalizedBox(box_id="a1", label="person", x1=412, y1=266, x2=478, y2=418, confidence=0.89),
            ],
        },
    ]

    # Thêm 4 ảnh sạch hoàn toàn để đủ 10 ảnh (Top 20% = 2 ảnh đầu)
    for k in range(7, 11):
        specs.append(
            {
                "frame_id": f"G06_CLEAN_0{k}.jpg",
                "frame_index": k,
                "dark": False,
                "blur": False,
                "draw": [
                    ("car", (140 + k * 25, 290, 320 + k * 25, 415)),
                    ("truck", (600, 240, 810, 420)),
                ],
                "human": [
                    NormalizedBox(box_id="b1", label="car", x1=140 + k * 25, y1=290, x2=320 + k * 25, y2=415, occluded=False),
                    NormalizedBox(box_id="b2", label="truck", x1=600, y1=240, x2=810, y2=420, occluded=False),
                ],
                "ai": [
                    NormalizedBox(box_id="a1", label="car", x1=142 + k * 25, y1=292, x2=318 + k * 25, y2=413, confidence=0.94),
                    NormalizedBox(box_id="a2", label="truck", x1=602, y1=242, x2=808, y2=418, confidence=0.88),
                ],
            }
        )

    frames: List[NormalizedFrame] = []
    ai_cache: Dict[str, List[NormalizedBox]] = {}

    for sp in specs:
        img_path = img_dir / sp["frame_id"]
        img = _draw_road_scene(W, H, dark=sp["dark"], blur=sp["blur"], boxes_to_draw=sp["draw"])
        cv2.imwrite(str(img_path), img)
        frames.append(
            NormalizedFrame(
                frame_id=sp["frame_id"],
                frame_index=sp["frame_index"],
                image_path=str(img_path),
                width=W,
                height=H,
                annotator="G06_demo",
                cvat_task_id=90,
                cvat_job_id=298,
                human_boxes=sp["human"],
            )
        )
        ai_cache[sp["frame_id"]] = sp["ai"]

    with open(base / "annotations.json", "w", encoding="utf-8") as f:
        json.dump([fr.model_dump() for fr in frames], f, ensure_ascii=False, indent=2)
    with open(base / "ai_preds_cache.json", "w", encoding="utf-8") as f:
        json.dump({k: [b.model_dump() for b in v] for k, v in ai_cache.items()}, f, ensure_ascii=False, indent=2)

    return frames, ai_cache

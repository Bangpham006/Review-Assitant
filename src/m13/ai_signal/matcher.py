from typing import Any, Dict, List, Set, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from m13.contracts.schemas import (
    NormalizedBox,
    NormalizedFrame,
    SignalSource,
    SignalViolation,
    ViolationCode,
)


def compute_iou(a: NormalizedBox, b: NormalizedBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def map_coco_label(raw_label: str, ontology: Dict[str, Any]) -> str | None:
    mapping = ontology.get("coco_to_bdd100k", {})
    if raw_label in mapping:
        return mapping[raw_label]
    # Already in BDD100K vocabulary
    if raw_label in set(mapping.values()) or raw_label in {"pedestrian", "rider", "traffic sign"}:
        return raw_label
    return None


def _pair_set(pairs: List[List[str]]) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for p in pairs:
        out.add((p[0], p[1]))
        out.add((p[1], p[0]))
    return out


def _is_in_ego_zone(box: NormalizedBox, width: int, height: int, rules: Dict[str, Any]) -> bool:
    zone = rules["weights"]["ego_danger_zone"]
    xc = 0.5 * (box.x1 + box.x2) / max(1, width)
    yb = box.y2 / max(1, height)
    return (zone["x_center_min_ratio"] <= xc <= zone["x_center_max_ratio"]) and (
        yb >= zone["y_bottom_min_ratio"]
    )


def _safety_multiplier(label: str, box: NormalizedBox, frame: NormalizedFrame, rules: Dict[str, Any]) -> Tuple[float, bool]:
    cls_mult = rules["weights"]["safety_class_multiplier"].get(label, 1.0)
    in_zone = _is_in_ego_zone(box, frame.width, frame.height, rules)
    zone_mult = rules["weights"]["ego_danger_zone"]["multiplier"] if in_zone else 1.0
    return cls_mult * zone_mult, in_zone


def evaluate_ai_signal(
    frame: NormalizedFrame,
    raw_ai_boxes: List[NormalizedBox],
    rules: Dict[str, Any],
    ontology: Dict[str, Any],
) -> List[SignalViolation]:
    ai_cfg = rules["ai_matching"]
    base_pts = rules["weights"]["base_points"]
    conf_map = ai_cfg["per_class_conf_thresh"]
    min_size = ai_cfg["min_ai_box_size_px"]
    raw_floor = ai_cfg["extra_box_raw_ai_conf_floor"]

    equiv_pairs = _pair_set(ontology.get("equivalent_pairs", []))
    soft_pairs = _pair_set(ontology.get("soft_confusion_pairs", []))
    no_extra_classes = set(ontology.get("no_extra_flag_classes", []))

    # Map & filter AI boxes
    mapped_all_ai: List[NormalizedBox] = []
    filtered_ai: List[NormalizedBox] = []
    for box in raw_ai_boxes:
        mapped = map_coco_label(box.label, ontology)
        if mapped is None:
            continue
        b_copy = box.model_copy(update={"label": mapped})
        conf = b_copy.confidence if b_copy.confidence is not None else 1.0
        if conf >= raw_floor:
            mapped_all_ai.append(b_copy)
        if b_copy.width >= min_size and b_copy.height >= min_size and conf >= conf_map.get(mapped, 0.55):
            filtered_ai.append(b_copy)

    human_boxes = frame.human_boxes
    violations: List[SignalViolation] = []

    matched_h: Set[int] = set()
    matched_a: Set[int] = set()

    if human_boxes and filtered_ai:
        iou_mat = np.zeros((len(human_boxes), len(filtered_ai)), dtype=np.float32)
        for i, hb in enumerate(human_boxes):
            for j, ab in enumerate(filtered_ai):
                iou_mat[i, j] = compute_iou(hb, ab)

        row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)
        for i, j in zip(row_ind, col_ind):
            iou = float(iou_mat[i, j])
            if iou < ai_cfg["match_iou_min"]:
                continue
            matched_h.add(i)
            matched_a.add(j)

            hb = human_boxes[i]
            ab = filtered_ai[j]
            aconf = ab.confidence if ab.confidence is not None else 1.0

            # 1. Check Wrong Class
            same_or_equiv = (hb.label == ab.label) or ((hb.label, ab.label) in equiv_pairs)
            if not same_or_equiv and iou >= ai_cfg["wrong_class_iou_min"] and aconf >= 0.60:
                is_soft = (hb.label, ab.label) in soft_pairs and aconf < 0.85
                base = base_pts["AI_WRONG_CLASS_SOFT"] if is_soft else base_pts["AI_WRONG_CLASS_HARD"]
                mult, _ = _safety_multiplier(ab.label, hb, frame, rules)
                pts = round(base * mult, 1)
                violations.append(
                    SignalViolation(
                        code=ViolationCode.AI_WRONG_CLASS,
                        source=SignalSource.AI_DISCREPANCY,
                        severity_points=pts,
                        message_vn=(
                            f"[AI +{pts}đ] Nghi gán sai class tại box #{hb.box_id}: "
                            f"người gán '{hb.label}', AI nhận diện '{ab.label}' (IoU={iou:.2f}, conf={aconf:.2f})"
                        ),
                        target_box=[hb.x1, hb.y1, hb.x2, hb.y2],
                        related_box_id=hb.box_id,
                        target_label=ab.label,
                        is_critical=not is_soft,
                    )
                )
            # 2. Check Loose/Tight Box (only when class matches and IoU below tolerance)
            elif same_or_equiv and aconf >= 0.65 and iou < ai_cfg["loose_box_iou_upper"]:
                mult, _ = _safety_multiplier(hb.label, hb, frame, rules)
                pts = round(base_pts["AI_LOOSE_TIGHT_BOX"] * mult, 1)
                violations.append(
                    SignalViolation(
                        code=ViolationCode.AI_LOOSE_TIGHT_BOX,
                        source=SignalSource.AI_DISCREPANCY,
                        severity_points=pts,
                        message_vn=(
                            f"[AI +{pts}đ] Khung box #{hb.box_id} ('{hb.label}') lệch biên đáng kể "
                            f"(IoU={iou:.2f} < {ai_cfg['loose_box_iou_upper']})"
                        ),
                        target_box=[ab.x1, ab.y1, ab.x2, ab.y2],
                        related_box_id=hb.box_id,
                        target_label=hb.label,
                    )
                )

    # 3. Missing Objects (unmatched AI boxes)
    for j, ab in enumerate(filtered_ai):
        if j in matched_a:
            continue
        aconf = ab.confidence if ab.confidence is not None else 1.0
        mult, in_zone = _safety_multiplier(ab.label, ab, frame, rules)
        pts = round(base_pts["AI_MISSING_OBJECT"] * mult, 1)
        zone_txt = " tại vùng nguy hiểm trước mũi xe" if in_zone else ""
        is_crit = in_zone and ab.label in {"pedestrian", "rider", "traffic light"}
        violations.append(
            SignalViolation(
                code=ViolationCode.AI_MISSING_OBJECT,
                source=SignalSource.AI_DISCREPANCY,
                severity_points=pts,
                message_vn=(
                    f"[AI +{pts}đ] Nghi bỏ sót 1 '{ab.label}'{zone_txt} "
                    f"(conf={aconf:.2f})"
                ),
                target_box=[ab.x1, ab.y1, ab.x2, ab.y2],
                target_label=ab.label,
                is_critical=is_crit,
            )
        )

    # 4. Extra Boxes (unmatched human boxes, suppressed for COCO-missing classes like traffic sign)
    for i, hb in enumerate(human_boxes):
        if i in matched_h:
            continue
        if hb.label in no_extra_classes:
            continue
        # Skip if any raw low-conf AI prediction overlaps >= 0.20
        max_raw_iou = max((compute_iou(hb, rb) for rb in mapped_all_ai), default=0.0)
        if max_raw_iou >= 0.20:
            continue
        pts = round(base_pts["AI_EXTRA_BOX"], 1)
        violations.append(
            SignalViolation(
                code=ViolationCode.AI_EXTRA_BOX,
                source=SignalSource.AI_DISCREPANCY,
                severity_points=pts,
                message_vn=(
                    f"[AI +{pts}đ] Nghi vẽ dư box #{hb.box_id} ('{hb.label}') trên vùng AI không thấy vật thể"
                ),
                target_box=[hb.x1, hb.y1, hb.x2, hb.y2],
                related_box_id=hb.box_id,
                target_label=hb.label,
            )
        )

    return violations

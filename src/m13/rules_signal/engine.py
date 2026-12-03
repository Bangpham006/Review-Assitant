from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np

from m13.ai_signal.matcher import compute_iou
from m13.contracts.schemas import (
    ActionTier,
    NormalizedBox,
    NormalizedFrame,
    RiskQueueItem,
    SignalSource,
    SignalViolation,
    ViolationCode,
)


def _compute_occlusion_ratio(target: NormalizedBox, others: List[NormalizedBox]) -> float:
    if target.area <= 0 or not others:
        return 0.0
    x1, y1 = int(np.floor(target.x1)), int(np.floor(target.y1))
    x2, y2 = int(np.ceil(target.x2)), int(np.ceil(target.y2))
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    mask = np.zeros((h, w), dtype=np.uint8)
    for ob in others:
        ix1 = max(x1, int(np.floor(ob.x1))) - x1
        iy1 = max(y1, int(np.floor(ob.y1))) - y1
        ix2 = min(x2, int(np.ceil(ob.x2))) - x1
        iy2 = min(y2, int(np.ceil(ob.y2))) - y1
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = 1
    return float(mask.sum()) / float(w * h)


def evaluate_rule_signal(frame: NormalizedFrame, rules: Dict[str, Any]) -> List[SignalViolation]:
    allowed_classes = set(rules["schema"]["allowed_classes"])
    geom_cfg = rules["geometry"]
    occ_cfg = rules["occlusion"]
    base_pts = rules["weights"]["base_points"]

    violations: List[SignalViolation] = []
    boxes = frame.human_boxes

    for idx, hb in enumerate(boxes):
        # P-010: Schema contamination
        if hb.label not in allowed_classes:
            pts = round(base_pts["RULE_SCHEMA_INVALID"], 1)
            violations.append(
                SignalViolation(
                    code=ViolationCode.RULE_SCHEMA_INVALID,
                    source=SignalSource.RULE_ENGINE,
                    severity_points=pts,
                    message_vn=(
                        f"[RULE +{pts}đ] Nhãn '{hb.label}' tại box #{hb.box_id} không thuộc "
                        f"danh mục chuẩn BDD100K — lỗi trộn schema (P-010)"
                    ),
                    target_box=[hb.x1, hb.y1, hb.x2, hb.y2],
                    related_box_id=hb.box_id,
                    target_label=hb.label,
                    is_critical=True,
                )
            )

        # P-012: Invalid geometry (tiny, out-of-bounds, extreme aspect ratio)
        tol = geom_cfg["boundary_tolerance_px"]
        out_of_bounds = (
            hb.x1 < -tol or hb.y1 < -tol or hb.x2 > frame.width + tol or hb.y2 > frame.height + tol
        )
        too_small = hb.width < geom_cfg["min_box_width_px"] or hb.height < geom_cfg["min_box_height_px"]
        aspect = max(hb.width / max(hb.height, 1e-3), hb.height / max(hb.width, 1e-3))
        bad_aspect = aspect > geom_cfg["max_aspect_ratio"]

        if out_of_bounds or too_small or bad_aspect:
            reasons = []
            if too_small:
                reasons.append(f"quá nhỏ ({hb.width:.0f}x{hb.height:.0f}px)")
            if out_of_bounds:
                reasons.append("tràn ngoài biên ảnh")
            if bad_aspect:
                reasons.append(f"tỷ lệ cạnh bất thường ({aspect:.1f})")
            pts = round(base_pts["RULE_GEOMETRY_INVALID"], 1)
            violations.append(
                SignalViolation(
                    code=ViolationCode.RULE_GEOMETRY_INVALID,
                    source=SignalSource.RULE_ENGINE,
                    severity_points=pts,
                    message_vn=f"[RULE +{pts}đ] Box #{hb.box_id} ('{hb.label}') lỗi hình học: {', '.join(reasons)} (P-012)",
                    target_box=[hb.x1, hb.y1, hb.x2, hb.y2],
                    related_box_id=hb.box_id,
                    target_label=hb.label,
                )
            )

        # P-008: Missing occluded flag when overlap >= 15%
        if not hb.occluded:
            others = [b for k, b in enumerate(boxes) if k != idx]
            occ_ratio = _compute_occlusion_ratio(hb, others)
            if occ_ratio >= occ_cfg["min_overlap_ratio_for_occluded"]:
                mult = 1.3 if occ_ratio >= occ_cfg["severe_overlap_ratio"] else 1.0
                pts = round(base_pts["RULE_OCCLUSION_MISSING"] * mult, 1)
                violations.append(
                    SignalViolation(
                        code=ViolationCode.RULE_OCCLUSION_MISSING,
                        source=SignalSource.RULE_ENGINE,
                        severity_points=pts,
                        message_vn=(
                            f"[RULE +{pts}đ] Box #{hb.box_id} ('{hb.label}') bị che khuất "
                            f"{occ_ratio * 100:.1f}% (>=15%) nhưng chưa bật cờ occluded (P-008)"
                        ),
                        target_box=[hb.x1, hb.y1, hb.x2, hb.y2],
                        related_box_id=hb.box_id,
                        target_label=hb.label,
                    )
                )

    # P-012: Duplicate same-class overlapping boxes
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].label == boxes[j].label:
                iou = compute_iou(boxes[i], boxes[j])
                if iou >= geom_cfg["duplicate_same_class_iou"]:
                    pts = round(base_pts["RULE_GEOMETRY_INVALID"], 1)
                    violations.append(
                        SignalViolation(
                            code=ViolationCode.RULE_GEOMETRY_INVALID,
                            source=SignalSource.RULE_ENGINE,
                            severity_points=pts,
                            message_vn=(
                                f"[RULE +{pts}đ] Box #{boxes[i].box_id} và #{boxes[j].box_id} "
                                f"trùng lặp cùng class '{boxes[i].label}' (IoU={iou:.2f}) (P-012)"
                            ),
                            target_box=[boxes[i].x1, boxes[i].y1, boxes[i].x2, boxes[i].y2],
                            related_box_id=boxes[i].box_id,
                            target_label=boxes[i].label,
                        )
                    )

    return violations


def evaluate_visibility_signal(frame: NormalizedFrame, rules: Dict[str, Any]) -> List[SignalViolation]:
    img_path = Path(frame.image_path)
    if not img_path.exists():
        return []

    img = cv2.imread(str(img_path))
    if img is None:
        return []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    vis_cfg = rules["visibility"]
    base_pts = rules["weights"]["base_points"]
    sensitive = set(vis_cfg["sensitive_classes"])
    violations: List[SignalViolation] = []

    mean_lum = float(gray.mean())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if mean_lum < vis_cfg["global_dark_mean_thresh"] or lap_var < vis_cfg["global_blur_laplacian_thresh"]:
        pts = round(base_pts["VIS_LOW_VISIBILITY_GLOBAL"], 1)
        detail = []
        if mean_lum < vis_cfg["global_dark_mean_thresh"]:
            detail.append(f"tối (độ sáng={mean_lum:.1f})")
        if lap_var < vis_cfg["global_blur_laplacian_thresh"]:
            detail.append(f"mờ (nét={lap_var:.1f})")
        violations.append(
            SignalViolation(
                code=ViolationCode.VIS_LOW_VISIBILITY_GLOBAL,
                source=SignalSource.VISIBILITY,
                severity_points=pts,
                message_vn=f"[VIS +{pts}đ] Ảnh toàn cảnh {', '.join(detail)} — dễ nhầm biên/class (P-004)",
            )
        )

    h, w = gray.shape
    for hb in frame.human_boxes:
        if hb.label not in sensitive:
            continue
        x1 = max(0, min(w - 1, int(hb.x1)))
        y1 = max(0, min(h - 1, int(hb.y1)))
        x2 = max(x1 + 1, min(w, int(hb.x2)))
        y2 = max(y1 + 1, min(h, int(hb.y2)))
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crop_lum = float(crop.mean())
        p95, p5 = float(np.percentile(crop, 95)), float(np.percentile(crop, 5))
        contrast = p95 - p5
        if crop_lum < vis_cfg["local_box_dark_thresh"] or contrast < vis_cfg["local_box_contrast_p95_p5_thresh"]:
            pts = round(base_pts["VIS_LOW_VISIBILITY_BOX"], 1)
            violations.append(
                SignalViolation(
                    code=ViolationCode.VIS_LOW_VISIBILITY_BOX,
                    source=SignalSource.VISIBILITY,
                    severity_points=pts,
                    message_vn=(
                        f"[VIS +{pts}đ] Vùng box #{hb.box_id} ('{hb.label}') quá tối/thiếu tương phản "
                        f"(sáng={crop_lum:.1f}, tương phản={contrast:.1f}) (P-017)"
                    ),
                    target_box=[hb.x1, hb.y1, hb.x2, hb.y2],
                    related_box_id=hb.box_id,
                    target_label=hb.label,
                )
            )

    return violations


def fuse_and_rank_batch(
    run_id: str,
    frames_with_violations: List[tuple[NormalizedFrame, List[SignalViolation]]],
    rules: Dict[str, Any],
    budget_pct: float = 20.0,
) -> List[RiskQueueItem]:
    caps = rules["weights"]["subscore_caps"]
    tiers = rules["weights"]["tiers"]
    cvat_base = rules.get("cvat_base_url", "https://cvat.edufun.ai").rstrip("/")

    items: List[RiskQueueItem] = []
    for frame, violations in frames_with_violations:
        ai_sub = min(
            caps["ai_max"],
            sum(v.severity_points for v in violations if v.source == SignalSource.AI_DISCREPANCY),
        )
        rule_sub = min(
            caps["rule_max"],
            sum(v.severity_points for v in violations if v.source == SignalSource.RULE_ENGINE),
        )
        vis_sub = min(
            caps["vis_max"],
            sum(v.severity_points for v in violations if v.source == SignalSource.VISIBILITY),
        )

        # Night-scene noise guard: clean dark frames stay AUTO_PASS
        alpha_vis = 0.15 if vis_sub > 0 else 0.0
        raw_score = (ai_sub + rule_sub) * (1.0 + alpha_vis) + 0.5 * vis_sub
        risk_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

        has_critical = any(v.is_critical for v in violations)
        if risk_score >= tiers["must_fix_min"] or has_critical:
            tier = ActionTier.MUST_FIX
        elif risk_score >= tiers["should_fix_min"]:
            tier = ActionTier.SHOULD_FIX
        else:
            tier = ActionTier.AUTO_PASS

        deep_link = None
        if frame.cvat_task_id is not None and frame.cvat_job_id is not None:
            deep_link = f"{cvat_base}/tasks/{frame.cvat_task_id}/jobs/{frame.cvat_job_id}?frame={frame.frame_index}"

        sorted_v = sorted(violations, key=lambda x: x.severity_points, reverse=True)
        reasons = [v.message_vn for v in sorted_v] if sorted_v else ["Không phát hiện bất thường — Đạt chuẩn Auto-Pass"]

        items.append(
            RiskQueueItem(
                run_id=run_id,
                rank=0,
                frame_id=frame.frame_id,
                frame_index=frame.frame_index,
                image_path=frame.image_path,
                risk_score=risk_score,
                ai_subscore=round(ai_sub, 1),
                rule_subscore=round(rule_sub, 1),
                vis_subscore=round(vis_sub, 1),
                action_tier=tier,
                in_review_budget=False,
                cvat_deep_link=deep_link,
                reasons_vn=reasons,
                violations=sorted_v,
            )
        )

    items.sort(key=lambda x: x.risk_score, reverse=True)
    top_n = max(1, int(np.ceil(len(items) * (budget_pct / 100.0)))) if items else 0
    for idx, item in enumerate(items, start=1):
        item.rank = idx
        item.in_review_budget = idx <= top_n

    return items

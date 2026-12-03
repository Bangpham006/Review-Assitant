import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2
import numpy as np
import streamlit as st

from m13.ai_signal.matcher import evaluate_ai_signal
from m13.contracts.config_loader import load_ontology, load_rules
from m13.contracts.schemas import ActionTier, NormalizedFrame, RiskQueueItem
from m13.demo_data import generate_mvp_sample_dataset
from m13.real_data import prepare_real_street_dataset
from m13.rules_signal.engine import (
    evaluate_rule_signal,
    evaluate_visibility_signal,
    fuse_and_rank_batch,
)


def _draw_dashed_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int], thickness: int = 3, gap: int = 10) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, gap * 2):
        cv2.line(img, (x, y1), (min(x + gap, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + gap, x2), y2), color, thickness)
    for y in range(y1, y2, gap * 2):
        cv2.line(img, (x1, y), (x1, min(y + gap, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + gap, y2)), color, thickness)


def render_overlay(frame: NormalizedFrame, item: RiskQueueItem) -> np.ndarray:
    img = cv2.imread(frame.image_path)
    if img is None:
        return np.zeros((frame.height, frame.width, 3), dtype=np.uint8)

    # Layer 1: Human boxes (solid Green)
    for hb in frame.human_boxes:
        p1, p2 = (int(hb.x1), int(hb.y1)), (int(hb.x2), int(hb.y2))
        cv2.rectangle(img, p1, p2, (40, 220, 70), 2)
        tag = f"{hb.label} ({hb.box_id})" + (" [occ]" if hb.occluded else "")
        cv2.putText(img, tag, (p1[0], max(18, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 70), 2)

    # Layer 2: AI/Rule/Visibility alerts (dashed Red)
    for v in item.violations:
        if v.target_box:
            x1, y1, x2, y2 = [int(c) for c in v.target_box]
            _draw_dashed_rect(img, (x1, y1), (x2, y2), (30, 30, 245), thickness=3)
            cv2.putText(
                img,
                f"ALERT: {v.code.value}",
                (x1, min(frame.height - 8, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (30, 30, 245),
                2,
            )

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def queue_to_csv_bytes(items: list[RiskQueueItem]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Rank", "Frame", "RiskScore", "Tier", "InBudget", "AI_Sub", "Rule_Sub", "Vis_Sub", "CVAT_Link", "Reasons"])
    for it in items:
        writer.writerow([
            it.rank,
            it.frame_id,
            it.risk_score,
            it.action_tier.value,
            it.in_review_budget,
            it.ai_subscore,
            it.rule_subscore,
            it.vis_subscore,
            it.cvat_deep_link or "",
            " | ".join(it.reasons_vn),
        ])
    return buf.getvalue().encode("utf-8-sig")


def main() -> None:
    st.set_page_config(page_title="M13 — Reviewer Prioritization Assistant (MVP)", layout="wide")
    st.title("M13 — Reviewer Prioritization Assistant (Bản mẫu MVP)")
    st.caption("Cổng phân luồng QA tự động: Chấm điểm đa tín hiệu (AI + Luật G06 + Độ tối/mờ) → Xếp hạng Top K% & Mở thẳng CVAT")

    rules = load_rules(ROOT / "config" / "rules.yaml")
    ontology = load_ontology(ROOT / "config" / "ontology_coco_bdd100k.yaml")

    with st.sidebar:
        st.header("Cấu hình Quét QA")
        dataset_mode = st.radio(
            "Nguồn dữ liệu hiển thị",
            [
                "Ảnh thật + Nhãn thật + YOLOv8n thật (COCO Street)",
                "Ảnh mô phỏng G06 (10 ca test chuẩn)",
            ],
            index=0,
        )
        budget_pct = st.slider("Ngân sách Review (Top % ảnh)", min_value=10, max_value=100, value=20, step=10)
        tier_filter = st.selectbox("Lọc theo mức độ", ["Tất cả", "Chỉ trong ngân sách Top %", "MUST_FIX", "SHOULD_FIX", "AUTO_PASS"])
        if dataset_mode.startswith("Ảnh thật"):
            st.success("Đang chạy trên 10 ảnh đường phố THẬT (COCO128) + nhãn Ground Truth thật (4 ảnh tiêm lỗi giả lập annotator) + model YOLOv8n thật!")
        else:
            st.info("Dữ liệu mô phỏng gồm 10 ảnh chứa các ca lỗi G06 (P-004, P-008, P-010, P-012, P-017) + 6 ảnh sạch.")

    if dataset_mode.startswith("Ảnh thật"):
        frames, ai_cache = prepare_real_street_dataset(ROOT, max_images=10)
    else:
        frames, ai_cache = generate_mvp_sample_dataset(ROOT / "data" / "fixtures")
    frame_map = {f.frame_id: f for f in frames}

    scored_pairs = []
    for fr in frames:
        v_ai = evaluate_ai_signal(fr, ai_cache.get(fr.frame_id, []), rules, ontology)
        v_rule = evaluate_rule_signal(fr, rules)
        v_vis = evaluate_visibility_signal(fr, rules)
        scored_pairs.append((fr, v_ai + v_rule + v_vis))

    queue = fuse_and_rank_batch("mvp_demo_run", scored_pairs, rules, budget_pct=float(budget_pct))

    # KPI Summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng số ảnh quét", len(queue))
    c2.metric("🔴 MUST FIX (Bắt buộc sửa)", sum(1 for x in queue if x.action_tier == ActionTier.MUST_FIX))
    c3.metric("🟡 SHOULD FIX (Nên xem)", sum(1 for x in queue if x.action_tier == ActionTier.SHOULD_FIX))
    c4.metric("🟢 AUTO PASS (Cho qua)", sum(1 for x in queue if x.action_tier == ActionTier.AUTO_PASS))

    # Filter queue
    filtered = queue
    if tier_filter == "Chỉ trong ngân sách Top %":
        filtered = [x for x in queue if x.in_review_budget]
    elif tier_filter in {"MUST_FIX", "SHOULD_FIX", "AUTO_PASS"}:
        filtered = [x for x in queue if x.action_tier.value == tier_filter]

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        st.subheader(f"Hàng đợi Review Xếp hạng ({len(filtered)} ảnh)")
        table_rows = []
        badge = {ActionTier.MUST_FIX: "🔴 MUST_FIX", ActionTier.SHOULD_FIX: "🟡 SHOULD_FIX", ActionTier.AUTO_PASS: "🟢 AUTO_PASS"}
        for it in filtered:
            table_rows.append({
                "Hạng": it.rank,
                "Frame": it.frame_id,
                "Điểm rủi ro": it.risk_score,
                "Mức độ": badge[it.action_tier],
                f"Top {budget_pct}%": "✅" if it.in_review_budget else "—",
                "Lý do chính": it.reasons_vn[0],
            })
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        st.download_button(
            label="📥 Xuất hàng đợi ra CSV (queue.csv)",
            data=queue_to_csv_bytes(queue),
            file_name="m13_review_queue.csv",
            mime="text/csv",
        )

    with col_right:
        st.subheader("Trình soi lỗi trực quan (Xanh = Người gán | Đỏ đứt nét = Cảnh báo)")
        if filtered:
            selected_id = st.selectbox(
                "Chọn ảnh để soi chi tiết:",
                options=[it.frame_id for it in filtered],
                format_func=lambda fid: f"#{next(x.rank for x in filtered if x.frame_id == fid)} — {fid} ({next(x.risk_score for x in filtered if x.frame_id == fid)}đ)",
            )
            sel_item = next(x for x in filtered if x.frame_id == selected_id)
            sel_frame = frame_map[selected_id]

            overlay_rgb = render_overlay(sel_frame, sel_item)
            st.image(overlay_rgb, use_container_width=True)

            st.markdown(f"**Điểm thành phần:** AI = `{sel_item.ai_subscore}` · Luật = `{sel_item.rule_subscore}` · Độ tối/mờ = `{sel_item.vis_subscore}`")
            st.markdown("**Chi tiết lý do cảnh báo:**")
            for r in sel_item.reasons_vn:
                st.markdown(f"- {r}")
            if sel_item.cvat_deep_link:
                st.link_button("🔗 Mở trực tiếp Frame này trên CVAT", sel_item.cvat_deep_link)
        else:
            st.warning("Không có ảnh nào khớp bộ lọc hiện tại.")


if __name__ == "__main__":
    main()

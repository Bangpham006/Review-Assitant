# M13 — Reviewer Prioritization Assistant (SpotlightQC MVP)

Hệ thống phân luồng ưu tiên & khoanh vùng rủi ro nhãn đa tín hiệu tích hợp CVAT cho dữ liệu giao thông xe tự lái (**BDD100K**).

## Tài liệu Kế hoạch
- [M13_SpotlightQC_Master_Plan.md](M13_SpotlightQC_Master_Plan.md) — Bản kế hoạch & định hướng triển khai chi tiết (Markdown).
- [M13_SpotlightQC_Master_Plan.docx](M13_SpotlightQC_Master_Plan.docx) — Bản Word trình bày chuẩn để chia sẻ / nộp báo cáo.

## Cấu trúc bản mẫu MVP
- `config/rules.yaml` — Luật nghiệp vụ (`P-004`, `P-008` `occluded >= 15%`, `P-010` schema, `P-012` hình học, `P-017` tối/mờ cục bộ) và trọng số an toàn ADAS.
- `config/ontology_coco_bdd100k.yaml` — Bảng ánh xạ `COCO-80 ↔ BDD100K-10` chống báo động giả (`traffic sign`, `rider`).
- `src/m13/contracts/` — Hợp đồng dữ liệu Pydantic v2 (`schemas.py`, `config_loader.py`).
- `src/m13/ai_signal/matcher.py` — Ghép cặp Hungarian Matching + Ma trận IoU bắt 4 sai lệch AI.
- `src/m13/rules_signal/engine.py` — Rule Engine, OpenCV Visibility Scorer, Risk Score Fusion (`0–100`) & giải thích Tiếng Việt.
- `src/m13/ui/app.py` — Giao diện Streamlit Dashboard soi ảnh 2 lớp (Xanh = người gán | Đỏ đứt nét = cảnh báo) & xuất `queue.csv`.
- `tests/test_mvp_core.py` — Bộ kiểm thử tự động `pytest` (5/5 test passed).

## Chạy nhanh bản mẫu MVP

```powershell
# 1. Chạy thử bản CLI trên 10 ảnh mẫu
python run_mvp_demo.py

# 2. Chạy kiểm thử tự động
python -m pytest -v

# 3. Mở giao diện Web Dashboard (hỗ trợ cả ảnh đường phố thật + YOLOv8n)
python -m streamlit run src/m13/ui/app.py
```

# TÀI LIỆU ĐỊNH HƯỚNG & KẾ HOẠCH TRIỂN KHAI CHI TIẾT ĐỀ TÀI M13

> **Mã đề:** `M13` — *Reviewer Prioritization Assistant* (Khối: Annotation & QC | Mức độ: **Nâng cao**)  
> **Tên đề tài chính thức:**  
> 🇻🇳 **SpotlightQC: Hệ thống Phân luồng Ưu tiên & Khoanh vùng Rủi ro Nhãn Đa Tín Hiệu tích hợp CVAT cho Dữ liệu Giao thông Xe tự lái (BDD100K)**  
> 🇬🇧 **SpotlightQC: Multi-Signal Explainable Review Triage & Defect Pinpointing Assistant with CVAT Integration for ADAS Datasets**

---

## MỤC LỤC
1. Tổng quan Đề tài: Chúng ta làm cái gì và để làm gì?
2. Giải phẫu "Nỗi đau thật" của Đội Data / QC & Cách SpotlightQC giải quyết
3. Kiểm tra Cấu hình Máy Hiện Tại Của Bạn & Kiến trúc Triển khai Không Lag
4. Chiến lược Lấy Dữ liệu BDD100K & Tạo Tập Kiểm thử Lỗi Thực tế
5. Thiết kế Kỹ thuật Chuyên sâu: "Bộ não" Chấm điểm & Giải thích Lý do
6. Hình dung Sản phẩm Đầu ra (Giao diện Web & Tích hợp CVAT)
7. Phương pháp Đo lường Chỉ số Bắt buộc (Baseline → Pilot)
8. Tech Stack & Cấu trúc Thư mục Dự án
9. Lộ trình Triển khai Từng Bước (Step-by-Step Execution Plan)
10. Quản trị Rủi ro & Phương án Dự phòng (Plan B)

---

## 1. Tổng quan Đề tài: Chúng ta làm cái gì và để làm gì?

### 1.1. Yêu cầu gốc của đề bài M13
| Hạng mục | Yêu cầu từ Catalogue | Cách SpotlightQC đáp ứng & vượt kỳ vọng |
| :--- | :--- | :--- |
| **Bài toán cốt lõi** | Ưu tiên ảnh/frame có nguy cơ sai cao thay vì review đều 100%. | Chấm điểm rủi ro đa chiều (AI + Luật hình học + Độ khó ảnh + Độ nguy hiểm ADAS) để dồn 80–85% lỗi thật vào Top 20% đầu hàng đợi. |
| **Dữ liệu** | `BDD100K` (Dữ liệu camera hành trình xe tự lái). | Khai thác trọn vẹn 10 class giao thông + thuộc tính thời tiết/ngày-đêm + cờ che khuất (`occluded`), cắt xén (`truncated`). |
| **Đầu ra bắt buộc** | **Ranked review queue + Lý do score**. | Web App hiển thị Hàng đợi ưu tiên + **Khoanh sáng (Spotlight) đúng tọa độ/box nghi sai** + Lý do Tiếng Việt tường minh + **Nút nhảy 1-click vào đúng Frame trên CVAT**. |
| **Chỉ số đo** | **Recall lỗi trong top 20%**, **Review time saved** (Baseline → Pilot). | Vừa có Benchmark định lượng trên 2.000 ảnh, vừa có Pilot bấm giờ thực tế trên CVAT chứng minh tiết kiệm 60%–70% thời gian QC. |

### 1.2. Tóm tắt sản phẩm trong 30 giây (Dễ hiểu nhất)
Hãy tưởng tượng đội gán nhãn vừa làm xong **1.000 tấm ảnh giao thông** trên phần mềm **CVAT** vào tối thứ 6. Sáng thứ 7 phải giao dữ liệu sạch cho đội huấn luyện AI, nhưng người kiểm duyệt (Reviewer/QC) **chỉ đủ thời gian kiểm tra 200 ảnh (20%)**.
- **Nếu làm kiểu cũ:** Kiểm tra từ ảnh 1 đến ảnh 200 rồi mệt quá nghỉ, hoặc bốc đại ngẫu nhiên 200 ảnh → **Bỏ lọt ~80% số lỗi** sang tập train làm hỏng mô hình xe tự lái.
- **Khi có SpotlightQC:** Hệ thống quét toàn bộ 1.000 ảnh kèm nhãn vừa gán trong vài giây, sắp xếp lại thành một **Danh sách ưu tiên từ Nguy cơ lỗi cao nhất xuống thấp nhất**. Khi Reviewer mở ảnh đứng Top 1 lên, hệ thống **chiếu đèn khoanh tròn sẵn** vào góc tối bên phải và báo: *"Nghi bỏ sót 1 người đi bộ (89%) và Box #4 bị che khuất 50% nhưng quên tích cờ Occluded"*, kèm nút bấm mở thẳng Frame đó trên CVAT để sửa trong 5 giây!

### 1.3. Tại sao cách làm của chúng ta khác biệt hoàn toàn với một đồ án trung bình?
> **[QUAN TRỌNG]** Vì mã đề M13 có 2 đội cùng chọn và thuộc mức **Nâng cao**, nếu chỉ lấy 1 model YOLO chạy rồi so lệch với nhãn người thì sẽ rơi vào "bẫy báo giả" và rất nhạt nhòa. Bảng dưới đây là ranh giới giúp đề tài của bạn ăn điểm tuyệt đối:

| Tiêu chí | Cách làm thông thường (Dễ thất bại thực tế) | SpotlightQC (Hướng đi của chúng ta) |
| :--- | :--- | :--- |
| **Cơ chế phát hiện** | Chỉ so nhãn người với 1 model YOLO duy nhất. | **4 luồng tín hiệu kết hợp:** Model hiệu chuẩn + Cắt lát vật thể nhỏ (SAHI) + Luật hình học phối cảnh + Độ khó quang học & Tốc độ gán. |
| **Xử lý ảnh ban đêm / mưa** | YOLO đoán sai rồi **đổ oan** cho người gán là vẽ thừa (Báo giả ngập tràn). | Hiệu chuẩn ngưỡng tin cậy theo điều kiện thời tiết/ánh sáng + kiểm chứng chéo để **chống báo giả**. |
| **Loại lỗi bắt được** | Chỉ biết lệch số lượng box. | Bắt đủ **5 nhóm lỗi chuẩn QC**: Sót vật thể (`Missing`), Nhầm class (`Wrong class`), Vẽ lệch biên (`Loose/Tight box`), Vẽ trùng/dư (`Duplicate/Ghost`), và **Sai thuộc tính (`Occluded`)**. |
| **Mức độ ưu tiên** | Lỗi lệch 3px ở biển báo xa = Lỗi sót người đi bộ sát mũi xe. | Nhân **Trọng số An toàn Xe tự lái (ADAS Safety Severity)**: Lỗi liên quan tính mạng (người đi bộ, xe máy gần đầu xe) luôn nổi lên đầu bảng. |
| **Giải thích (`Lý do score`)** | Chỉ hiện con số chung chung `Risk = 0.85` cho cả bức ảnh 30 chiếc xe. | **Khoanh vùng tận tọa độ `(x, y)` / ID của Box** kèm câu giải thích Tiếng Việt rõ ràng tại sao nghi sai. |
| **Hỗ trợ Quản lý (QC Lead)** | Không biết bao giờ thì dừng review được. | Có **Thanh trượt Ngân sách Thời gian & Gợi ý Điểm dừng An toàn (Smart Stopping)**. |

---

## 2. Giải phẫu "Nỗi đau thật" của Đội Data / QC & Cách SpotlightQC giải quyết

Khi bảo vệ đồ án hoặc nói chuyện với các anh/chị làm Data Operations thực tế, bạn chỉ cần nêu đúng 5 nỗi đau này là họ gật đầu ngay lập tức:

1. **Nỗi đau 1 — Hội chứng "Mù tạm thời do mỏi mắt" (Reviewer Cognitive Fatigue):**
   - *Thực tế:* Duyệt tuần tự Frame 1 → Frame 500 trên đường cao tốc vắng xe khiến não rơi vào trạng thái bấm `Next` theo quán tính. Đến Frame 501 là ngã tư trời mưa có 20 xe máy chen chúc, Reviewer lướt sót luôn 3 lỗi nặng.
   - *Giải pháp SpotlightQC:* Đưa những ca "khó nhằn và nghi sai cao nhất" lên đầu ca làm việc khi mắt và não Reviewer đang tỉnh táo 100%.
2. **Nỗi đau 2 — Bắt lỗi trong ảnh đông xe như "Mò kim đáy bể":**
   - *Thực tế:* Một bức ảnh BDD100K nội đô giờ tan tầm có 25–40 bounding boxes chồng chéo. Biết ảnh có lỗi mà không biết lỗi nằm ở góc nào thì đọc hết 40 cái box cũng mất đứt 2 phút/ảnh.
   - *Giải pháp SpotlightQC:* Chế độ **Spotlight Overlay** làm tối nhẹ nền ảnh và chiếu sáng đúng khu vực/box có vấn đề → giảm thời gian tìm lỗi từ 90 giây xuống còn **3–5 giây**.
3. **Nỗi đau 3 — Sót vật thể nhỏ ở xa (False Negatives) làm hỏng Model AI:**
   - *Thực tế:* Annotator rất hay bỏ quên đèn giao thông (`traffic light`), biển báo (`traffic sign`) hoặc người đi bộ nhỏ xíu ở xa. Nếu tập train thiếu nhãn của các vật thể này, model học nhầm chúng là "nền đường" (background) — cực kỳ nguy hiểm cho xe tự lái.
   - *Giải pháp SpotlightQC:* Tích hợp kỹ thuật **SAHI (Slicing Aided Hyper Inference)** cắt ảnh gốc 1280×720 thành các ô cửa sổ phóng đại để truy quét riêng những vật thể nhỏ mà mắt người và model thường đều hay bỏ sót.
4. **Nỗi đau 4 — Cặp nhãn "anh em sinh đôi" gây tranh cãi liên miên:**
   - *Thực tế:* Trong BDD100K, người mới gán cực kỳ hay nhầm: `pedestrian` (người đi bộ) vs `rider` (người ngồi trên xe đạp/xe máy), `car` (SUV/bán tải) vs `truck` (xe tải nhỏ), `bus` vs `truck`.
   - *Giải pháp SpotlightQC:* Xây dựng **Ma trận Nhầm lẫn Đặc thù (Confusion Pair Detector)** đo độ giằng co xác suất (Margin/Entropy) giữa đúng các cặp dễ lẫn này để cảnh báo đích danh.
5. **Nỗi đau 5 — Áp lực Deadline chốt Batch ("Còn 45 phút nữa họp bàn giao, duyệt tới đâu thì dừng?"):**
   - *Thực tế:* QC Lead luôn bị kẹp giữa tiến độ và chất lượng, không có số liệu để quyết định duyệt tiếp hay dừng lại nộp bài.
   - *Giải pháp SpotlightQC:* Cung cấp **Đường cong Ước lượng Lỗi tích lũy** và cảnh báo **Điểm dừng An toàn** khi 25–30 ảnh liên tiếp trong hàng đợi không còn phát hiện lỗi thực sự.

---

## 3. Kiểm tra Cấu hình Máy Hiện Tại Của Bạn & Kiến trúc Triển khai Không Lag

### 3.1. Kết quả kiểm tra phần cứng thực tế máy của bạn
Mình đã kiểm tra trực tiếp thông số phần cứng trên máy Mac bạn đang dùng:
- **CPU:** `Intel(R) Core(TM) i5-8259U @ 2.30GHz` (4 nhân / 8 luồng — dòng MacBook Pro Intel, đồ họa tích hợp Intel Iris Plus, **không có GPU rời NVIDIA CUDA**).
- **RAM:** **`8 GB`** (Đây là thông số quan trọng nhất cần lưu ý khi thiết kế hệ thống!).
- **Hệ điều hành:** `macOS Sonoma 14.5`.
- **Ổ cứng trống:** **`151 GB` khả dụng** trên tổng 466 GB (Rất thoải mái cho dữ liệu đã chọn lọc!).
- **Công cụ đã cài sẵn:** `Python 3.11`, `Git`, `Docker Desktop`.

### 3.2. Câu trả lời thẳng thắn: Máy bạn có đủ làm đề tài M13 (Nâng cao) này không?
> **[KẾT LUẬN]** MÁY BẠN ĐỦ SỨC LÀM 100% ĐỀ TÀI NÀY MƯỢT MÀ TỪ ĐẦU ĐẾN CUỐI (VỚI CHI PHÍ 0 ĐỒNG) — **NHƯNG** bắt buộc phải đi theo **Kiến trúc Lai (Hybrid Cloud–Local)** bên dưới và tuyệt đối tránh **3 "cái bẫy gây treo máy"** sau đây:

1. **Cái bẫy 1 — KHÔNG bật CVAT Server bằng Docker trực tiếp trên máy Mac 8GB RAM:**
   - Dù máy bạn có cài Docker, nhưng bộ CVAT Docker gốc gồm 7–8 containers (Postgres, Redis, ClickHouse, Worker, Traefik...) sẽ ngốn ngay **4.5 GB – 5.5 GB RAM**, cộng thêm macOS và trình duyệt Chrome là máy bạn sẽ tràn RAM (Swap), nóng ran và đơ cứng.
   - **Cách làm thông minh:** Sử dụng **CVAT Cloud chính chủ miễn phí tại `https://app.cvat.ai`** (hoặc Server CVAT chung của ban tổ chức nếu có). Máy bạn chỉ gọi API qua thư viện nhẹ `cvat-sdk` — **tốn 0 MB RAM cho server CVAT!**
2. **Cái bẫy 2 — KHÔNG chạy huấn luyện AI hoặc quét SAHI hàng ngàn ảnh bằng CPU trên máy Mac:**
   - Chạy cắt lát SAHI trên 2.000 ảnh bằng CPU Intel i5 sẽ mất nhiều giờ và quạt kêu rất to.
   - **Cách làm thông minh:** Chạy bước trích xuất dự đoán AI nặng trên **Kaggle Notebooks (miễn phí 30 giờ GPU đôi Tesla T4 mỗi tuần)** hoặc **Google Colab T4 Free**. Quét xong 2.000–5.000 ảnh trên GPU T4 chỉ mất **~10–15 phút**, xuất ra 1 file kết quả `.parquet` / `.json` chỉ nặng **~15 MB** tải về máy Mac!
3. **Cái bẫy 3 — KHÔNG tải trọn bộ BDD100K nguyên bản hàng trăm GB về máy:**
   - **Cách làm thông minh:** Trên Kaggle đã có sẵn bộ BDD100K public (chỉ bấm 1 nút `Add Input` là dùng ngay không tốn 1 giây tải mạng). Còn trên máy Mac của bạn, chỉ tải đúng **Tập làm việc tinh gọn (2.000 – 3.000 ảnh ≈ 450 MB)** để hiển thị lên Web App và demo cực nhanh!

### 3.3. Sơ đồ Kiến trúc Triển khai Hybrid Tối ưu cho Máy Mac 8GB RAM
```text
[TẦNG 1: KAGGLE / COLAB GPU T4 (Miễn phí - Xử lý Batch lớn)]
  Kho BDD100K trên Kaggle -> Fine-tune / Chạy RT-DETR hoặc YOLOv11 + SAHI
  -> Xuất file Dự đoán & Đặc trưng ảnh (.parquet ~15MB) -> Tải 1 lần về máy Local

[TẦNG 2: APP.CVAT.AI (Cloud miễn phí - 0MB RAM máy Local)]
  Project & Jobs Gán nhãn BDD100K (200-500 ảnh Pilot) <--> Giao diện sửa nhãn trên Trình duyệt

[TẦNG 3: MÁY LOCAL (8GB RAM - Luôn nhẹ < 1.5GB RAM)]
  Module Đồng bộ CVAT SDK (REST API nhẹ) -> Luật Hình học, Phối cảnh & Độ khó ảnh (NumPy - 3s)
  -> Bộ não Xếp hạng: Cleanlab + LightGBM + SHAP (< 5s) [+ OpenVINO nhẹ test lẻ 1-2 ảnh]
  -> Giao diện SpotlightQC Web App (Streamlit / FastAPI) -> Click Deep-Link mở thẳng Frame trên CVAT
```

> **[LƯU Ý]** Nếu lúc thuyết trình trực tiếp trước hội đồng, thầy/cô đưa 1 bức ảnh mới tinh bắt chạy thử ngay trên máy mà không qua Kaggle, chúng ta xuất sẵn model ra định dạng **Intel OpenVINO** (`yolo export format=openvino`). OpenVINO được chính hãng Intel tối ưu riêng cho chip Core i5 và đồ họa Iris Plus, xử lý 1 bức ảnh chỉ mất **~0.2 giây**!

---

## 4. Chiến lược Lấy Dữ liệu BDD100K & Tạo Tập Kiểm thử Lỗi Thực tế

### 4.1. Hiểu rõ dữ liệu BDD100K chúng ta sẽ dùng
**BDD100K (Berkeley DeepDrive)** là bộ dữ liệu lái xe thực tế lớn nhất thế giới (độ phân giải chuẩn HD `1280 × 720`). Trong bài toán Detection & QC của M13, mỗi bức ảnh đi kèm:
- **10 Class vật thể giao thông chuẩn ADAS:**
  1. `pedestrian` (Người đi bộ) — *Mức ưu tiên an toàn: Tối đa*
  2. `rider` (Người điều khiển xe 2 bánh) — *Mức ưu tiên an toàn: Tối đa*
  3. `car` (Ô tô con / SUV)
  4. `truck` (Xe tải)
  5. `bus` (Xe buýt)
  6. `train` (Tàu hỏa / Tàu điện)
  7. `motorcycle` (Xe máy)
  8. `bicycle` (Xe đạp)
  9. `traffic light` (Đèn tín hiệu giao thông) — *Rất nhỏ, hay bị bỏ sót*
  10. `traffic sign` (Biển báo giao thông) — *Rất nhỏ, hay bị bỏ sót*
- **Thuộc tính toàn cảnh ảnh (Scene Attributes):**
  - `weather`: `clear`, `rainy`, `snowy`, `foggy`, `overcast`, `partly cloudy`
  - `timeofday`: `daytime`, `night`, `dawn/dusk`
  - `scene`: `city street`, `highway`, `residential`, `parking lot`, `tunnel`, `gas station`
- **Thuộc tính trên từng Bounding Box (Box Attributes):**
  - `occluded` (`true`/`false`): Vật thể có bị che khuất một phần bởi vật khác không?
  - `truncated` (`true`/`false`): Vật thể có bị cắt mất một phần ở mép khung hình camera không?

### 4.2. Lấy dữ liệu ở đâu nhanh, chuẩn và đỡ cực nhất?
1. **Nguồn trên Kaggle (Khuyên dùng số 1 — Nhanh nhất):**
   - Mở Kaggle Notebook, bấm `Add Input` → tìm từ khóa **`solesensei_bdd100k`** (Dataset ID: `solesensei/solesensei_bdd100k`).
   - Bộ này có sẵn trọn vẹn ảnh `100k` (train/val/test) và file nhãn gốc `bdd100k_labels_images_train.json`, `bdd100k_labels_images_val.json`.
   - Ngay trên Kaggle Notebook đó, viết 1 script Python lọc lấy đúng **2.000 ảnh đa dạng nhất từ tập `val`** (đủ ngày, đêm, mưa, cao tốc, phố đông), nén thành 1 file `bdd100k_m13_subset_2k.zip` (~380 MB) rồi tải thẳng về máy!
2. **Nguồn dự phòng chính thức:** Cổng dữ liệu Đại học UC Berkeley (`http://bdd-data.berkeley.edu/`) hoặc HuggingFace Datasets (`dgural/bdd100k`).

### 4.3. Chia 3 tập dữ liệu chuẩn mực cho dự án
1. **`Tập A — Ref-Train (10.000 – 20.000 ảnh, nằm yên trên Kaggle)`:** Dùng để fine-tune nhẹ mô hình Detector tham chiếu (`YOLOv11m` hoặc `RT-DETR-l`) cho quen thuộc hoàn toàn với 10 class chuẩn của BDD100K.
2. **`Tập B — Benchmark-2000 (2.000 ảnh từ tập Val, tải về máy ~380 MB)`:** Dùng để huấn luyện chéo (5-Fold Cross Validation) cho bộ xếp hạng `LightGBM Ranker` và chạy thực nghiệm đo chính xác chỉ số **`Recall lỗi trong Top 20%`** trên quy mô lớn.
3. **`Tập C — CVAT-Pilot-200 (200 ảnh chọn lọc đẩy lên app.cvat.ai ~40 MB)`:** Chia thành 2 Jobs trên CVAT (Job 1: Duyệt kiểu cũ 100%; Job 2: Duyệt với sự trợ giúp của SpotlightQC) để bấm đồng hồ đo thực tế chỉ số **`Review Time Saved`**.

### 4.4. Giải quyết câu hỏi khó: "Lấy nhãn bị lỗi ở đâu ra để chấm điểm và kiểm chứng?"
1. **Nguồn 1 — Bộ Giả lập Lỗi Hành vi Người gán (Realistic Human Error Simulator) trên `Benchmark-2000`:**
   - Chèn lỗi vào **~25% số ảnh (500/2.000 ảnh có lỗi, 1.500 ảnh sạch)** tuân theo **đúng xác suất mắc lỗi thật của con người**:
     - *Lỗi Sót vật thể (`Missing` - chiếm 40% lỗi):* Ưu tiên xóa xác suất cao ở các box có diện tích < 32 × 32 px, nằm ở vùng tối hoặc bị che khuất (`occluded=true`).
     - *Lỗi Nhầm Class (`Wrong Class` - chiếm 25% lỗi):* Chỉ tráo đổi giữa các cặp dễ nhầm thật sự (`pedestrian` ↔ `rider`, `car` ↔ `truck`, `truck` ↔ `bus`, `motorcycle` ↔ `bicycle`).
     - *Lỗi Vẽ ẩu lệch biên (`Poor Localization` - chiếm 15% lỗi):* Co kéo các cạnh box sao cho IoU với nhãn chuẩn tụt xuống vùng lửng lơ `0.45 – 0.65`.
     - *Lỗi Sai thuộc tính (`Wrong Attribute` - chiếm 10% lỗi):* Tắt cờ `occluded=false` ở những xe đang bị xe khác che lấp một nửa, hoặc quên bật `truncated=true` ở xe nằm sát rìa ảnh.
     - *Lỗi Vẽ đúp / Bóng ma (`Duplicate / Ghost Box` - chiếm 10% lỗi):* Nhân bản box lệch nhẹ hoặc đặt box nhầm lên vùng nhiễu/bóng kính.
2. **Nguồn 2 — Lỗi tự nhiên 100% trên `CVAT-Pilot-200`:**
   - Dùng một mô hình yếu (ví dụ YOLOv8n ngưỡng thấp) tạo nhãn nháp trên CVAT hoặc nhờ thành viên gán nhanh dưới áp lực thời gian → sinh ra các lỗi tự nhiên để chạy Pilot bấm giờ thực chiến!

---

## 5. Thiết kế Kỹ thuật Chuyên sâu: "Bộ não" Chấm điểm & Giải thích Lý do

### 5.1. Luồng hoạt động từ đầu đến cuối
1. Xuất danh sách ảnh + Bounding Boxes + Thuộc tính người gán từ CVAT Project / Batch nhãn.
2. Trích xuất 4 luồng tín hiệu: (1) Đối chiếu Model + SAHI; (2) Quét Luật Hình học & Phối cảnh; (3) Đo Độ khó ảnh; (4) Nhân Trọng số An toàn ADAS & Bất thường tốc độ gán.
3. Đưa ma trận đặc trưng cấp Box & cấp Ảnh vào Meta-Ranker (`LightGBM + SHAP`).
4. Xuất bảng xếp hạng Risk Score (`0–100`) + Lý do Tiếng Việt + Tọa độ vùng lỗi lên giao diện SpotlightQC.
5. Reviewer xem Top 20% ảnh nguy cơ cao nhất kèm Spotlight khoanh vùng, click Deep-Link mở thẳng Frame lỗi trên CVAT để sửa và đánh dấu "Đã sửa" hoặc "Báo giả".

### 5.2. Chi tiết 4 Luồng Tín hiệu Đặc trưng (4-Signal Architecture)

Với mỗi bức ảnh, đối chiếu tập nhãn do người gán với tập dự đoán từ mô hình tham chiếu bằng thuật toán ghép cặp tối ưu **Hungarian Matching** theo IoU:

#### Luồng 1: Tín hiệu Bất đồng Mô hình có Hiệu chuẩn & SAHI (Model-Disagreement Signals)
1. **Điểm nghi Sót vật thể (`Missing Object Risk`):** Dự đoán của model/SAHI không khớp với bất kỳ box nào của người gán (max IoU < 0.3). Chuẩn hóa điểm tự tin theo ngưỡng riêng của từng class và điều kiện sáng (`daytime` vs `night`) để chống báo giả.
2. **Điểm nghi Nhầm Class (`Class Confusion Risk` — Ứng dụng tư tưởng Cleanlab):** Cặp khớp vị trí (IoU >= 0.5) nhưng khác nhãn; tính độ chênh xác suất giữa class model tin nhất và class người gán, tăng điểm nếu rơi vào các cặp dễ nhầm (`pedestrian`/`rider`, `car`/`truck`...).
3. **Điểm nghi Lệch biên Box (`Boundary Localization Risk`):** Cặp cùng class nhưng IoU nằm trong `[0.35, 0.68]` (vẽ quá rộng hoặc cắt hẹp ẩu), độ rủi ro tỉ lệ với `(0.75 - IoU)`.
4. **Điểm nghi Vẽ dư / Bóng ma (`Ghost Box Risk`):** Box người gán mà ngay cả khi hạ ngưỡng model xuống `conf = 0.05` vẫn trống rỗng và độ biến thiên điểm ảnh (edge gradient) bên trong rất phẳng.

#### Luồng 2: Tín hiệu Luật Hình học, Phối cảnh & Thuộc tính (Zero-AI Geometric & Logic Rules)
1. **Bắt lỗi quên bật cờ `occluded`:** Box A (xa hơn, y_max nhỏ hơn) bị Box B (gần hơn) đè lên > 30% diện tích nhưng `A.occluded == False`.
2. **Bắt lỗi quên bật cờ `truncated`:** Box chạm sát 1 trong 4 mép khung hình (<= 3 pixel) và bị cụt kích thước nhưng `truncated == False`.
3. **Bắt lỗi Vẽ đúp (`Duplicate Box`):** Hai box người gán có IoU > 0.70 cùng nhóm phương tiện.
4. **Bất thường Phối cảnh Xa–Gần (`Perspective Scale Outlier`):** Kiểm tra tương quan tung độ đáy y_max và chiều cao box theo từng class; đánh dấu ngoại lệ khi `|z-score| > 3.0`.

#### Luồng 3: Tín hiệu Độ khó Quang học & Bối cảnh (Scene Complexity Multiplier)
- Độ sáng trung bình kênh Y/V (phát hiện ảnh quá tối `low-light` ban đêm).
- Tỉ lệ vùng cháy sáng bão hòa `pixel > 245` (phát hiện chói đèn pha `glare` / bóng nước mặt đường mưa).
- Độ nét Laplacian variance (phát hiện rung nhòe `motion blur`).
- Mật độ chen chúc + Tỉ lệ vật thể siêu nhỏ (< 32 × 32 px).

#### Luồng 4: Trọng số Mức độ Nguy hiểm Xe tự lái & Hành vi gán (Safety & Telemetry)
- **Hệ số An toàn ADAS (`W_safety`):** `pedestrian`, `rider`, `bicycle`, `motorcycle` ở nửa dưới khung hình: `2.0`; `traffic light`, `traffic sign`: `1.5`; phương tiện cơ giới ở xa: `1.0`.
- **Bất thường Tốc độ gán trên CVAT:** Tính `Giây / Vật thể`; nếu thấp bất thường so với trung bình batch (VD: `0.6 giây/box` so với `6 giây/box`) → tăng điểm nghi làm ẩu.

### 5.3. Tổng hợp Điểm Rủi ro (`Meta-Ranker`) & Sinh Lý do Tiếng Việt Tường minh
1. **Giai đoạn MVP:** Công thức tổ hợp có trọng số rõ ràng để chạy ngay từ tuần đầu.
2. **Giai đoạn Hoàn thiện (Nâng cao):** Huấn luyện `LightGBM Classifier / Ranker` trên ~25 đặc trưng từ 4 luồng dự đoán xác suất chứa lỗi nghiêm trọng × 100.
3. **Bộ thông dịch sang Lý do Tiếng Việt (`Explainability Engine`):** Kết hợp giá trị **SHAP** với danh sách Box vi phạm để xuất JSON tường minh (gồm `image_id`, `cvat_frame`, `risk_score`, `priority_tier`, `estimated_review_sec`, và mảng `reasons` với `bbox_hint` + `message` tiếng Việt).

---

## 6. Hình dung Sản phẩm Đầu ra (Giao diện Web & Tích hợp CVAT)

Xây dựng Web App bằng **`Streamlit`** gồm **2 Màn hình chính**:

### Màn hình 1: Bàn làm việc của Reviewer (Triage & Spotlight Workspace)
- **Cột Trái (25%) — Ranked Review Queue:** Danh sách Frame sắp xếp giảm dần theo `Risk Score`, có bộ lọc nhanh (*Top 20%*, *Sót người đi bộ*, *Ban đêm/Mưa*).
- **Cột Giữa (50%) — Chế độ Soi đèn (Spotlight Canvas):** Hiển thị ảnh giao thông, box người gán (nét liền) và vùng nghi lỗi nổi bật (viền đứt nét đỏ/vàng), có nút bật/tắt lớp phủ.
- **Cột Phải (25%) — Thẻ Giải thích Lý do & Hành động 1-Click:** Liệt kê lý do Tiếng Việt + nút **`Mở thẳng Frame trên CVAT`** + 3 nút phản hồi nhanh (`Đã sửa`, `Báo giả`, `Ảnh ổn`).

### Màn hình 2: Bảng điều khiển của Nhóm trưởng QC (QC Lead & Smart Stopping Dashboard)
- **Thanh trượt Ngân sách Review:** Kéo chọn % muốn duyệt (VD `20% = 400 ảnh`, `~35 phút`), ước tính bắt được `~83%` tổng lỗi.
- **Đèn báo Điểm dừng An toàn (Smart Stopping Indicator):** Khi tỉ lệ bắt trúng lỗi trong 25 ảnh gần nhất tụt xuống `< 4%`, gợi ý dừng review sớm.
- **Thống kê Lỗi theo Loại & Cảnh:** Hỗ trợ QC Lead nhắc nhở đội Annotator ngay đầu ca sau.

---

## 7. Phương pháp Đo lường Chỉ số Bắt buộc (Baseline → Pilot)

### 7.1. Chỉ số 1: `Recall lỗi trong Top 20%` (`Error Recall@20%`)
Công thức: `Error Recall@20% = (Số ảnh thực sự có lỗi nằm trong Top 20% đầu hàng đợi / Tổng số ảnh thực sự có lỗi trong toàn bộ Batch) × 100%` (kèm chỉ số phụ `Bug-Level Recall@20%` và `Safety-Critical Recall@20%`).

| Phương pháp xếp hạng | Mô tả | Recall lỗi trong Top 20% (Kỳ vọng) | Đánh giá |
| :--- | :--- | :---: | :--- |
| **Baseline 1: Random 20%** | Bốc ngẫu nhiên 20% ảnh kiểm tra. | `~20%` | Bỏ lọt 80% lỗi. |
| **Baseline 2: Heuristic Đếm số Box** | Ưu tiên ảnh có nhiều box nhất lên trước. | `~40% – 45%` | Bỏ sót ảnh vắng xe nhưng thiếu nhãn / sai thuộc tính. |
| **Baseline 3: Đơn luồng 1 Model YOLO** | Chỉ xếp theo số box lệch với 1 model YOLOv8 cơ bản. | `~55% – 63%` | Dính nhiều báo giả ở ảnh tối/mưa chiếm chỗ Top 20%. |
| **Pilot: SpotlightQC (Đề xuất)** | **4 luồng tín hiệu + SAHI + Luật Hình học + LightGBM Ranker.** | **`78% – 86%+`** *(>90% với lỗi Safety)* | **Tăng gấp ~4 lần hiệu quả so với kiểm tra ngẫu nhiên!** |

### 7.2. Chỉ số 2: `Review Time Saved` (Thời gian kiểm duyệt tiết kiệm được)
Thí nghiệm đối chứng trên **2 Batch tương đương (mỗi Batch 100 ảnh BDD100K trên CVAT, chứa ~25 ảnh lỗi)**:
- **Baseline:** Duyệt tuần tự 100% Frame 0 → 99 không có SpotlightQC (`~45 – 60 phút`).
- **Pilot:** Duyệt Top 20%–25% qua SpotlightQC có khoanh sáng sẵn (`~12 – 16 phút`) nhưng vẫn bắt được > 80% tổng lỗi.
- **Công thức:** `Review Time Saved (%) = ((T_baseline - T_pilot) / T_baseline) × 100% ≈ 65% – 75%`.

---

## 8. Tech Stack & Cấu trúc Thư mục Dự án

### 8.1. Bộ công cụ kỹ thuật
- **Ngôn ngữ:** `Python 3.11`.
- **Xử lý dữ liệu & Hình học:** `NumPy`, `Pandas`, `PyArrow`, `Shapely` / `OpenCV-headless`.
- **AI & Tầm nhìn máy tính (Kaggle GPU):** `Ultralytics` (`YOLOv11m` / `RT-DETR`), `SAHI`, `ONNXRuntime` / `OpenVINO`.
- **Xếp hạng Rủi ro & Giải thích (Local):** `cleanlab`, `LightGBM`, `scikit-learn`, `shap`.
- **Tích hợp CVAT & Web App:** `cvat-sdk`, `Streamlit`, `Plotly`, `Pillow`.

### 8.2. Cấu trúc thư mục dự án
```text
Build_phase/
├── M13_SpotlightQC_Master_Plan.md
├── requirements.txt
├── configs/config.yaml
├── notebooks_cloud/
│   ├── 01_prepare_bdd100k_subset.ipynb
│   └── 02_run_detector_and_sahi.ipynb
├── data/
│   ├── images_subset_2k/
│   ├── annotations_clean.json
│   ├── annotations_noisy_eval.json
│   └── model_predictions.parquet
├── src/
│   ├── error_simulator.py
│   ├── signals/ (model_disagreement.py, geometry_rules.py, image_difficulty.py, safety_telemetry.py)
│   ├── ranker/ (meta_ranker.py, reason_generator.py)
│   ├── cvat_bridge/client.py
│   └── evaluation/metrics.py
└── app/streamlit_app.py
```

---

## 9. Lộ trình Triển khai Từng Bước (Step-by-Step Execution Plan)

- **Giai đoạn 1 (1 – 2 ngày) — Dựng Môi trường, Lấy Dữ liệu Tinh gọn & Bộ Giả lập Lỗi:** Tạo `venv`, lên Kaggle lọc 2.000 ảnh BDD100K `val` tải về máy (~380MB), viết `error_simulator.py` và chạy các Baseline đầu tiên (`Random ≈ 20%`, `Box-Count ≈ 42%`).
- **Giai đoạn 2 (2 ngày) — Chạy AI Detector + SAHI trên Cloud GPU:** Fine-tune/chạy `YOLOv11m` hoặc `RT-DETR-l` + cắt lát `SAHI` trên Kaggle GPU T4x2, xuất `model_predictions.parquet` (~15MB) tải về máy (kèm bản OpenVINO dự phòng).
- **Giai đoạn 3 (3 – 4 ngày) — Xây dựng "Bộ não" 4 Luồng Tín hiệu + Xếp hạng + Giải thích:** Code `geometry_rules.py`, `image_difficulty.py`, `model_disagreement.py`, train 5-Fold `LightGBM` + `SHAP` (`reason_generator.py`), chạy đối chứng 4 phương pháp chứng minh `Recall@20%` đạt `80%–85%+`.
- **Giai đoạn 4 (2 – 3 ngày) — Xây dựng Web App SpotlightQC & Nối CVAT Cloud:** Tạo Project trên `app.cvat.ai` đẩy 200 ảnh Pilot (2 Jobs), viết `cvat_bridge/client.py`, dựng `streamlit_app.py` (Hàng đợi + Spotlight Canvas + Lý do TV + Deep-Link CVAT + Smart Stopping).
- **Giai đoạn 5 (1 – 2 ngày) — Chạy Pilot Bấm giờ Thực tế & Đóng gói Báo cáo / Slide:** Bấm giờ đối chứng 2 Jobs CVAT tính `Review Time Saved`, săn 3–5 lỗi thật trong nhãn gốc BDD100K, hoàn thiện README và Slide thuyết trình.

---

## 10. Quản trị Rủi ro & Phương án Dự phòng (Plan B)

| Rủi ro có thể gặp | Mức độ | Phương án xử lý gọn nhẹ (Plan B) |
| :--- | :---: | :--- |
| **Mạng hội trường lúc thuyết trình yếu, `app.cvat.ai` load chậm** | Trung bình | Tích hợp sẵn **Chế độ Offline Demo** ngay trên Web App + quay sẵn 1 clip GIF/MP4 30 giây cảnh bấm nhảy sang CVAT sửa lỗi phòng trường hợp rớt mạng. |
| **Model SAHI bắt nhầm bóng phản chiếu trên kính cửa hàng là người đi bộ** | Hay gặp | Đã có 2 lớp chắn: (1) Luật phối cảnh loại bỏ vật thể lơ lửng sai vị trí mặt đất, và (2) Nút **`Báo giả (Dismiss Pattern)`** trên giao diện giúp Reviewer dập cảnh báo tương tự ngay lập tức. |
| **Quá trình huấn luyện Detector trên Kaggle bị ngắt giữa chừng** | Thấp | Bật tham số `save_period=5` lưu checkpoint mỗi 5 epochs trên Kaggle, hoặc dùng kết hợp model `YOLOv11m` fine-tune nhanh (15 epochs trên 15.000 ảnh BDD100K với GPU T4x2 chỉ mất khoảng **35–45 phút**!). |
| **Máy 8GB RAM mở quá nhiều tab Chrome bị chậm lúc code** | Trung bình | Toàn bộ dữ liệu trung gian lưu dạng `.parquet` (đọc tốn < 50MB RAM), xử lý ảnh mở từng tấm khi hiển thị trên UI (Lazy Loading) thay vì nạp cả 2.000 bức ảnh vào RAM cùng lúc. |

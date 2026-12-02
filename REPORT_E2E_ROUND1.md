# TỔNG KẾT DỰ ÁN & BÁO CÁO KIỂM THỬ END-TO-END LẦN 1 (200 MẪU WAV)

* **Ngày lập báo cáo:** 02/12/2026
* **Dự án:** Voice Shopping Agent (Kiến trúc Agent Harness khép kín)
* **Nhánh mã nguồn đã hợp nhất:** `main` (`e6f7800`) — hợp nhất đầy đủ phần việc của **Người A** (LLM Fine-tuned + Agent Harness) và **Người B** (Voice AI + Hybrid Search + Mock Store + Frontend + Deploy).

---

## PHẦN 1: TỔNG KẾT NHỮNG GÌ ĐÃ HOÀN THÀNH

### 1.1. Hợp đồng giao tiếp chung (`shared/`)
* `shared/schemas.py`: Khóa chặt toàn bộ Pydantic v2 schemas cho Voice I/O (`ASRResult`, `TTSRequest`, `TTSResult`), Domain Entities (`ProductItem`, `CartState`, `OrderInfo`, `VoucherInfo`, `CatalogSummary`), 6 Tool `*Args` (kèm `@model_validator` bắt ràng buộc chéo & chặn chuỗi rỗng) và 6 Tool `*Response` + `ConfirmPinRequest`/`ConfirmPinResponse`.
* `shared/endpoints.py`: Khóa 6 endpoint `/api/v1/*` cho 6 tool + 1 endpoint bảo mật riêng `POST /api/v1/orders/checkout/confirm-pin` và header phiên `X-Session-Id`.

### 1.2. Kho dữ liệu & Mock Store Backend (`store_backend/`)
* **Dữ liệu thật từ Tiki Public API (`seed_data.py`, `mock_store.db`):** `1.675` sản phẩm hợp lệ (**100% ảnh sống**), `6.727` đánh giá (3–5 review/SP), `6` mã voucher cố định (`FREESHIP30K`, `GIAM10PT`, `TECH200K`, `FASHION50K`, `VIP15PT`, `NEWUSER25K`) phủ đủ 5 danh mục (`Tai nghe`, `Điện thoại`, `Bàn phím`, `Giày sneaker`, `Áo thun`) × 12 thương hiệu × 3 nơi bán (`Hà Nội`, `TP.HCM`, `Đà Nẵng`).
* **Hybrid Search (`search_engine.py`):** SQLite FTS5 (BM25) + bộ lọc đa điều kiện (`< 30 ms`) + RapidFuzz gợi ý tên hãng (`suggested_brands`) khi tìm rỗng.
* **7 API Endpoint FastAPI + SQLite WAL (`routers/`, `database.py`):** Chặn thiếu phân loại (`missing_variants`), tự chọn voucher tốt nhất (`auto_best`), tạo phiên thanh toán chờ PIN (`CHK_...`), xác thực PIN `123456` trừ kho/xóa giỏ, hủy đơn hoàn kho. Đạt **`5/5` pytest PASS** (`0.64s`).

### 1.3. Tầng Voice AI & Bộ 200 mẫu đánh giá (`ai_service/voice/`, `data_pipeline/asr_data/`)
* **Bộ 200 mẫu kiểm thử ASR (`raw_commands.jsonl`, `asr_eval_manifest.jsonl`, 200 file WAV 16kHz mono):** Tuân thủ 5 nguyên tắc (quota 6 nhóm `60/40/25/20/30/25`, tiếng lóng giá **44.0%**, code-switching **72.5%**, **48** câu thiếu thông tin, Jaccard `≤ 0.85`; gồm `140` sạch, `40` nhiễu nhẹ, `20` nhiễu nặng). *Chỉ dùng để đánh giá (Eval), không dùng train lại ASR.*
* **Bộ chuẩn hóa (`normalizer.py`, `configs/slang_mapping.yaml`):** Đạt **200/200 (100%)** trên cặp gốc `tts_text → ref_text`.
* **VAD + ASR + TTS (`vad_asr.py`, `tts.py`):** Silero VAD ONNX + `faster-whisper` (tự động chọn `large-v3-turbo` trên CUDA / `small` trên CPU, có `threading.Lock()`, hỗ trợ giải mã `audio/webm` từ trình duyệt) + Edge-TTS có disk cache (`17 ms` khi cache hit).
* **Kết quả Quality Gate ASR (Vòng 2 — 200 file, GPU T4):**
  * `clean` Norm WER = **`9.20%`** (`≤ 10%` — **ĐẠT**)
  * `light` Norm WER = **`10.39%`** (`≤ 18%` — **VƯỢT CHUẨN**)
  * Độ trễ ASR trung bình = **`349 ms`** (`≤ 1000 ms` — **VƯỢT CHUẨN**)

### 1.4. Tầng LLM Fine-tuned & Agent Harness (`ai_service/llm/`, `ai_service/harness/`)
* **Model Qwen fine-tuned GGUF của nhóm:** `manhha2502/voice-shopping-qwen-3b-gguf` (`voice-shopping-qwen-q4_k_m.gguf`, 2.2 GB).
* **Agent Harness hoàn chỉnh:** `loop.py`, `state_manager.py`, `validator.py` (chống bịa ID ảo), `guardrail.py` (cân chỉnh ngưỡng `avg_logprob = -0.50`, chặn checkout PIN & hủy đơn), `rest_adapter.py` nối thẳng vào `server.py`.
* **Kiểm thử tích hợp A + B:** Đạt **`35/35` pytest PASS** (`4.57s`).

### 1.5. Giao diện AI-Centric, Hợp nhất 1 cổng & Tối ưu tốc độ Deploy
* **`server.py` + `frontend/dist/` (8 module JS thuần, không cần Node.js/build step):** Giao diện chia đôi 50/50 nổi bật `VoiceDock` (Micro HTTPS + **4 nút giọng mẫu `.wav` thật** + nút chọn nhanh `CLARIFY`) và `HarnessLog` (timeline nối tiếp mỗi `150 ms`, badge `avg_logprob` 3 màu), lưới sản phẩm `#1, #2, #3...`, ngăn kéo giỏ hàng/đơn hàng và `PinConfirmModal` Secure Handoff.
* **Đóng gói Docker & Chạy thực tế GPU T4:** Đã tạo `Dockerfile` (`uid 1000`, cổng `7860`, pre-cache Whisper), `.dockerignore`, `README.md`. Đồng thời xử lý nút thắt tốc độ khi chạy trên Google Colab T4 GPU: chuyển từ `llama-cpp-python` (bị biên dịch bản CPU, **20.0s/lượt**) sang **Ollama GPU (`100% GPU`)** giúp tăng tốc gấp **~26 lần** (lượt text chỉ còn **`762 ms`**, lượt WAV đầy đủ còn **`1.30s`**).

---

## PHẦN 2: BÁO CÁO CHI TIẾT KẾT QUẢ KIỂM THỬ E2E LẦN 1 (200 MẪU WAV)

### 2.1. Cấu hình phiên chạy kiểm thử
* **Script chạy:** `data_pipeline/eval_pipeline.py`
* **Tuyến thực thi đầy đủ (100% thành phần thật):**
  `WAV 16kHz` → `POST /api/agent/voice` → `Silero VAD + faster-whisper large-v3-turbo (CUDA)` → `normalizer.py` → `Qwen 2.5 3B Fine-tuned (Ollama 100% GPU T4)` → `Agent Harness (Validator + Guardrail)` → `Mock Store SQLite FTS5` → `Edge-TTS`.
* **Điều kiện ngữ cảnh (Baseline Lần 1):**
  * Mỗi file trong 200 file chạy trên một `session_id` độc lập (`eval200_asr_001` → `eval200_asr_200`).
  * Các câu nhóm `apply_vouchers` và `checkout` được nạp sẵn 1 sản phẩm (`TIKI_83483583`) vào giỏ hàng để kiểm thử thật voucher và PIN Guardrail.
  * Các câu nhóm `get_product_info` và `manage_cart` **chưa nạp sẵn Lượt 1 tìm kiếm (`last_viewed_products = []`)** — tức đang kiểm thử đơn lượt khắc nghiệt (chưa có ngữ cảnh đa lượt).
* **File dữ liệu kết quả đầy đủ:** `data/asr_eval/eval_pipeline_200_report.json`

---

### 2.2. Bảng chỉ số tổng quan (Lần 1)

| Chỉ số đo lường | Giá trị thực đo | Nhận xét |
| :--- | :---: | :--- |
| **Tổng số mẫu WAV đã chạy** | **200** | Đủ 100% tập `asr_eval_manifest.jsonl` |
| **Tỷ lệ server phản hồi ổn định (`HTTP 200`)** | **`200 / 200` (`100.0%`)** | Không crash, không timeout trên 988 giây chạy liên tục |
| **Tỷ lệ THÀNH CÔNG (Pass Rate)** | **`124 / 200` (`62.00%`)** | Đã bao gồm cả câu sạch, nhiễu nhẹ, nhiễu nặng & ca thiếu thông tin |
| **Tỷ lệ THẤT BẠI (Fail Rate)** | **`76 / 200` (`38.00%`)** | Trong đó **64/76** (`84.2%`) là rơi vào `max_steps_reached` |
| **Chặn PIN thanh toán (`Checkout PIN Handoff`)** | **`5 / 8` (`62.50%`)** | Không có ca nào tự chốt đơn bỏ qua PIN (`0%` lọt thanh toán trái phép) |
| **Xử lý câu thiếu thông tin (`missing_info`)** | **`28 / 48` (`58.33%`)** | Các ca fail chủ yếu do `max_steps_reached` |
| **Phân bố `status` trả về** | `done`: **79** · `clarify`: **51** · `require_pin`: **6** · `error`: **64** | |
| **Độ trễ ASR (`large-v3-turbo` GPU)** | **TB `417.4 ms`** | Đạt xuất sắc Quality Gate (`≤ 1000 ms`) |
| **Độ trễ toàn tuyến Server (`total_latency_ms`)** | **Min `477 ms` · P50 `2,376 ms` · Mean `3,004.7 ms` · P90 `6,425 ms`** | **P50 `2.38s` đạt mục tiêu `≤ 2.5–3.0s`**; P90 cao do các ca lặp đủ 3 bước |

---

### 2.3. Phân tách tỷ lệ thành công theo 6 nhóm Tool & 3 mức nhiễu

#### Theo 6 nhóm Tool
| Nhóm Tool | Tổng mẫu | Thành công | Thất bại | Tỷ lệ thành công | Đánh giá nhanh |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`apply_vouchers`** | 20 | **17** | 3 | **85.0%** | Rất tốt; áp `auto_best` chính xác |
| **`edge_cases`** | 25 | **20** | 5 | **80.0%** | Xử lý đổi ý / câu cụt / tạp âm tốt |
| **`search_products`** | 60 | **37** | 23 | **61.7%** | Bị kéo giảm do lặp 3 vòng khi tìm rỗng |
| **`manage_cart`** | 40 | **24** | 16 | **60.0%** | Thiếu Lượt 1 `last_viewed_products` ở test đơn lượt |
| **`checkout_and_orders`** | 30 | **17** | 13 | **56.7%** | Checkout PIN rất nhanh (~1.0s); hủy đơn bị ASR nghe `ORD → ORG` |
| **`get_product_info`** | 25 | **9** | 16 | **36.0%** | Thấp nhất do test đơn lượt không có `last_viewed_products` |

#### Theo 3 mức nhiễu Audio
| Mức nhiễu | Tổng mẫu | Thành công | Thất bại | Tỷ lệ thành công |
| :--- | :---: | :---: | :---: | :---: |
| **`clean` (sạch)** | 140 | **87** | 53 | **62.1%** |
| **`light` (SNR 15–20 dB)** | 40 | **23** | 17 | **57.5%** |
| **`heavy` (SNR 0–5 dB)** | 20 | **14** | 6 | **70.0%** *(Guardrail chặn hỏi lại sớm rất nhanh)* |

---

### 2.4. Trích dẫn các phản hồi thực tế tiêu biểu

#### Các ca THÀNH CÔNG nổi bật
| Mã mẫu | Nhóm / Nhiễu | ASR sau chuẩn hóa | Tool & Trạng thái | Phản hồi thực tế của Agent | Latency |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `asr_001` | `search_products` / `clean` | *"Tìm hộ mình tai nghe Sony dưới 2500000 hàng 9 hãng nhé."* | `search_products` (`done`) | *"Mình tìm thấy 4 sản phẩm phù hợp. Bạn xem danh sách trên màn hình nhé."* | `1,221 ms` |
| `asr_126` | `apply_vouchers` / `clean` | *"Tự chọn mã giảm giá tốt nhất cho võ hàng giúp mình đi."* | `apply_vouchers` (`done`) | *"Đã tự động áp mã tốt nhất (VIP15PT, FREESHIP30K), tiết kiệm 280,000đ."* | `6,090 ms` |
| `asr_129` | `apply_vouchers` / `heavy` | *"Nhập mã GEAM10PT, TECHDON, trên 5 nick này bí bạn."* | Guardrail (`clarify`) | *"Mình chưa nghe rõ. Bạn nói lại giúp mình nhé?"* | `477 ms` |
| `asr_147` | `checkout` / `clean` | *"Đặt đơn này thanh toán qua ví ShopeePay giao họa tốc tới công ty đi."* | `prepare_checkout` (`require_pin`) | *"Đơn hàng đã được chuẩn bị. Bạn xác nhận bằng PIN trên giao diện nhé."* | `1,185 ms` |
| `asr_149` | `checkout` / `clean` | *"Đặt hàng ngay trả bằng cốt đơn dưới 3000000 này giao nhanh giúp mình."* | `prepare_checkout` (`require_pin`) | *"Đơn hàng đã được chuẩn bị. Bạn xác nhận bằng PIN trên giao diện nhé."* | `1,003 ms` |
| `asr_151` | `checkout` / `clean` | *"Lên đơn giao họa tóc về nhà riêng trả qua thẻ cạt luôn nhé."* | `prepare_checkout` (`require_pin`) | *"Đơn hàng đã được chuẩn bị. Bạn xác nhận bằng PIN trên giao diện nhé."* | `960 ms` |
| `asr_179` | `edge_cases` / `clean` | *"Ấp mã GEAM10PT, à khoan thử tự chọn mã nào ngon nhất đi."* | Guardrail (`clarify`) | *"Giỏ hàng đang trống. Bạn chọn sản phẩm trước nhé."* | `739 ms` |

#### Các ca THẤT BẠI điển hình
| Mã mẫu | Nhóm | ASR sau chuẩn hóa | Tool đã gọi | Phản hồi thực tế | Nguyên nhân |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `asr_002` | `search_products` | *"Cho mình xem điện thoại Samsung tầm 8000000 đến 10000000 bán ở Hà Nội."* | `search_products` × 3 | *"Mình chưa xử lý được yêu cầu này. Bạn nói rõ hơn giúp mình nhé."* | Tìm rỗng nhưng `search_engine.py` vẫn trả `suggested_brands` → Harness lặp đủ 3 lần. |
| `asr_008` | `search_products` | *"Cho xem áo thun Uniqlo màu xanh Navy Side REL giá dưới 4L."* | `[]` | *"Mình chưa xử lý được yêu cầu này..."* | ASR nghe `4 lít → 4L`, `size L → Side REL` chưa có trong `slang_mapping.yaml`. |
| `asr_088` | `manage_cart` | *"Bỏ đôi giày Nike số 1 vào giỏ dùng mình đi."* | `[]` | *"Mình chưa xử lý được yêu cầu này..."* | Phiên test rỗng chưa có `last_viewed_products` → Validator chặn ID ảo suốt 3 bước. |
| `asr_161` | `manage_orders` | *"Cho mình hủy đơn ORG308 lý do đội Ý không cần mua nữa."* | `[]` | *"Mình chưa xử lý được yêu cầu này..."* | Whisper nghe `"O R D"` thành `"ORG"` (`ORG308` thay vì `ORD308`). |
| `asr_144` | `apply_vouchers` (`heavy`) | *"Nhập bao giờ cụ thể của shop vào đơn 2000000 này giúp mình nhé."* | `prepare_checkout` (`require_pin`) | *"Đơn hàng đã được chuẩn bị. Bạn xác nhận bằng PIN..."* | Nhiễu nặng làm `"voucher"` biến thành `"bao giờ"` nên LLM hiểu nhầm sang đặt đơn. |

---

### 2.5. Phân tích nguyên nhân gốc rễ (Root Cause Analysis) của 76 ca thất bại

| Thứ hạng | Nhóm nguyên nhân | Số ca | Tỷ trọng trong tổng lỗi | Bản chất & Hướng khắc phục |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Thiếu ngữ cảnh Lượt 1 (`last_viewed_products = []`) khi chấm đơn lượt** | ~32 ca | **~42%** | Các câu `get_product_info` & `manage_cart` gọi *"số 1 / số 2"* bị Validator chặn 100% khi không có danh sách tìm kiếm trước đó. → **Cập nhật `eval_pipeline.py` chạy đúng kịch bản đa lượt (nạp Lượt 1 tìm kiếm vào phiên trước).** |
| **2** | **`search_engine.py` trả `suggested_brands` ngay cả khi tên hãng đã đúng** | ~18 ca | **~24%** | Khi kho không có sản phẩm khớp tầm giá/địa điểm (vd Samsung 8–10tr ở Hà Nội), `search_engine` vẫn trả `suggested_brands` làm Harness tưởng sai hãng và bắt Qwen gọi lại 3 lần tới `max_steps_reached`. → **Sửa `search_engine.py` chỉ trả `suggested_brands` khi `args.brand` KHÔNG nằm trong danh sách hãng chuẩn của DB.** |
| **3** | **Từ nghe nhầm mới của Whisper `large-v3-turbo` chưa có trong `slang_mapping.yaml`** | ~14 ca | **~18%** | Các mẫu lặp lại nhiều lần: `ORG308/ORG402 → ORD...`, `4L → 400000`, `SAIGE 41 → size 41`, `Side REL → size L`, `hàng 9 hãng → hàng chính hãng`, `giày sneaker 9 → giày sneaker Nike`, `cốt/quốc → COD`, `thẻ cạt → thẻ Card`. → **Bổ sung trực tiếp vào `configs/slang_mapping.yaml` & `normalizer.py`.** |
| **4** | **Tiêu chí chấm & ca nhiễu nặng thực sự khó** | ~12 ca | **~16%** | Một số câu `missing_info` Agent đã tự tìm kiếm hoặc hỏi thêm địa chỉ thay vì chỉ hỏi 1 trường, hoặc audio SNR 0–5 dB bị méo chữ (`"voucher"` → `"bao giờ"`). |

---

### 2.6. Kế hoạch nâng cấp cho Test Lần 2 (Kỳ vọng đạt `~80–85%+`)
1. **Vá `store_backend/search_engine.py`:** Chỉ sinh `suggested_brands` khi `args.brand` không tồn tại trong DB (cắt ngay vòng lặp tìm rỗng 3 lần, giúp giảm cả tỷ lệ `error` lẫn độ trễ P90).
2. **Vá `configs/slang_mapping.yaml` + `ai_service/voice/normalizer.py`:** Bổ sung cụm `ORG\d{3} → ORD\d{3}`, `(\d)L → \100000`, `SAIGE`, `Side REL`, `hàng 9 hãng`, `giày sneaker 9`, `thẻ cạt`, `cốt`.
3. **Cập nhật `data_pipeline/eval_pipeline.py`:** Chấm đúng luồng đa lượt (tự động chạy Lượt 1 tìm kiếm cho các phiên `get_product_info` & `manage_cart`) để đo đúng tỷ lệ thực tế như khi người dùng thao tác trên Web App.

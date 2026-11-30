# TỔNG HỢP THAY ĐỔI & LƯU Ý KHI CHẠY DỰ ÁN (VOICE SHOPPING AGENT)

Tài liệu này tóm tắt toàn bộ các module đã hoàn thiện của **Người B** (Voice AI + Mock Store Backend) cùng hướng dẫn cài đặt, lệnh chạy và các lưu ý kỹ thuật bắt buộc khi tích hợp với **Người A**.

---

## 1. Tổng hợp các thay đổi đã hoàn tất

### A. Tầng Voice AI & Bộ đánh giá ASR (nhánh `feat/voice-asr`)
* **Dữ liệu kiểm thử 200 câu (`configs/asr_datagen.yaml`, `data_pipeline/asr_data/raw_commands.jsonl`, `gen_asr_audio.py`, `asr_eval_manifest.jsonl`):**
  * Tuân thủ đủ 5 nguyên tắc: quota 6 nhóm (`60/40/25/20/30/25`), tiếng lóng giá **44.0%** (`≥ 40%`), code-switching **72.5%** (`≥ 50%`), câu thiếu thông tin **48 câu** (`≥ 35`), Jaccard trùng lặp `≤ 0.85`.
  * Xuất 200 file WAV chuẩn `16kHz, mono, PCM_16` (`140` sạch, `40` nhiễu nhẹ SNR 15–20 dB, `20` nhiễu nặng SNR 0–5 dB).
* **Bộ chuẩn hóa (`configs/slang_mapping.yaml`, `ai_service/voice/normalizer.py`):**
  * Đọc động 100% từ YAML, đạt **200/200 (100%)** trên cặp gốc `tts_text → ref_text`.
  * Hỗ trợ tiếng lóng giá (`củ/cụ/cu/cũ/của`, `chai`, `lít`, `xị`, `cành/trành/cạnh`, `1 triệu 2`, `1 củ 8`), 12 thương hiệu, 6 voucher, mã đơn `ORD...`, size/dung lượng/số sao.
* **Pipeline VAD + ASR (`ai_service/voice/vad_asr.py`):**
  * Dùng `faster-whisper` (CTranslate2) tích hợp sẵn **Silero VAD ONNX (`vad_filter=True`)**, không cần cài `torch` khi chạy CPU.
  * **Auto GPU/CPU:** Tự động chọn `large-v3-turbo (float16)` khi có CUDA GPU và tự fallback sang `small (int8)` khi chạy CPU local.
  * Đã chống lặp vô hạn (`temperature=(0.0, 0.2)`, `compression_ratio_threshold=2.2`, `repetition_penalty=1.1`, `no_repeat_ngram_size=3`) và hỗ trợ decode mọi định dạng Web audio (`webm/ogg/mp3`) qua `imageio-ffmpeg`.
  * Xuất hàm chuẩn `transcribe(audio_bytes: bytes) -> ASRResult` khớp 100% `shared/schemas.py`.
* **Pipeline TTS (`ai_service/voice/tts.py`):**
  * Edge-TTS (`vi-VN-HoaiMyNeural`, `+10%`) có disk cache tại `.cache/tts` (**cache hit ~17 ms**).
  * Xuất `synthesize(text: str) -> bytes` và `synthesize_to_result(TTSRequest) -> TTSResult`.
* **Báo cáo nghiệm thu Vòng 2 (`data_pipeline/asr_data/ASR_EVAL_ROUND2.md`, `eval_asr.py`):**
  * Trên 200 file (`large-v3-turbo`, Colab T4 GPU): **`clean` Norm WER = `9.20%`** (`≤ 10%`), **`light` Norm WER = `10.39%`** (`≤ 18%`), **Latency TB = `349 ms`** (`≤ 1000 ms`) — **vượt toàn bộ Quality Gate**.

### B. Kho dữ liệu & Mock Store Backend (nhánh `feat/store-backend`)
* **Kho dữ liệu thật (`store_backend/database.py`, `seed_data.py`, `mock_store.db`, `data_pipeline/catalog_summary.json`):**
  * `1.675` sản phẩm thật từ Tiki Public API (**100% link ảnh sống**), `6.727` đánh giá (3–5 review/SP), `6` voucher cố định (`FREESHIP30K`, `GIAM10PT`, `TECH200K`, `FASHION50K`, `VIP15PT`, `NEWUSER25K`) phủ đủ 5 danh mục & 12 hãng.
* **Hybrid Search (`store_backend/search_engine.py`):**
  * **SQLite FTS5 (BM25)** + bộ lọc cứng (`brand`, `category`, `min_price`, `max_price`, `min_rating`, `is_mall`, `location`, `variants`, `sort_by`) tốc độ `< 30 ms`.
  * Tích hợp **RapidFuzz**: khi tìm rỗng (`items == []`), tự trả về top 3 `suggested_brands` + `hint` cho vòng `SELF_CORRECTION` của Người A.
* **Đủ 7 FastAPI Endpoints & WebSocket (`store_backend/routers/`, `main.py`, `ws_manager.py`):**
  * `POST /api/v1/products/search` & `POST /api/v1/products/info`
  * `POST /api/v1/cart/manage` (chặn thiếu phân loại trả `missing_variants`) & `POST /api/v1/cart/vouchers` (`auto_best` & mã tay)
  * `POST /api/v1/orders/checkout/prepare`, `POST /api/v1/orders/checkout/confirm-pin` (PIN mặc định `123456`, trừ tồn kho & xóa giỏ) và `POST /api/v1/orders/manage` (`list` / `status` / `cancel` hoàn kho)
  * WebSocket `/ws/store/{session_id}` phát realtime `SHOW_PRODUCTS`, `SHOW_PRODUCT_DETAIL`, `UPDATE_CART`, `REQUIRE_PIN_CONFIRM`, `UPDATE_ORDER`; mở CORS sẵn cho `localhost:3000` và `localhost:5173`.
* **Kiểm thử tự động (`store_backend/test_store_api.py`):** Đạt **`5/5 passed` trong `0.64 giây`**.

---

## 2. Hướng dẫn cài đặt & chạy

### 2.1. Cài thư viện
```bash
pip install -r requirements.txt
```

### 2.2. Chạy Mock Store Backend
```bash
uvicorn store_backend.main:app --host 0.0.0.0 --port 8001 --reload
```
* Kiểm tra nhanh: mở `http://localhost:8001/health` hoặc Swagger UI tại `http://localhost:8001/docs`.

### 2.3. Chạy bộ test tự động 7 endpoint
```bash
python -m pytest -v store_backend/test_store_api.py
```

### 2.4. Chạy chấm ASR 200 file trên Google Colab (T4 GPU)
> Trên Colab cần cài bổ sung `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` và gắn `LD_LIBRARY_PATH` cho `ctranslate2`:
```python
!pip install -q gdown pydantic faster-whisper jiwer imageio-ffmpeg nvidia-cublas-cu12 nvidia-cudnn-cu12
import os, nvidia.cublas.lib, nvidia.cudnn.lib
lib_dirs = ":".join([list(nvidia.cublas.lib.__path__)[0], list(nvidia.cudnn.lib.__path__)[0]])
os.environ["LD_LIBRARY_PATH"] = lib_dirs + ":" + os.environ.get("LD_LIBRARY_PATH", "")

!python data_pipeline/asr_data/eval_asr.py --model large-v3-turbo --device cuda --compute-type float16 --beam-size 1
```

---

## 3. Các lưu ý kỹ thuật QUAN TRỌNG khi chạy & tích hợp

1. **Đường dẫn API bắt buộc import từ `shared/endpoints.py`:**
   * Toàn bộ 7 endpoint dùng tiền tố **`/api/v1/...`** (không dùng `/api/tools/...` hay `/api/secure/...`).
   * `manage_orders` dùng action **`"status"`** (không dùng `"detail"`).
2. **Header phiên `X-Session-Id`:**
   * Các API có trạng thái (`manage_cart`, `apply_vouchers`, `prepare_checkout`, `manage_orders`) đọc phiên từ header `X-Session-Id` (`shared.endpoints.SESSION_ID_HEADER`). Nếu bỏ trống sẽ rơi về `"default_session"`.
3. **Luồng bảo mật PIN (`Secure Handoff`):**
   * Mã PIN mock mặc định là **`123456`** (đổi qua biến môi trường `MOCK_CHECKOUT_PIN` trong `.env`).
   * Frontend gọi trực tiếp `POST /api/v1/orders/checkout/confirm-pin`, **tuyệt đối không đi qua LLM**.
4. **Hiệu chỉnh ngưỡng `avg_logprob` trong `configs/policies.yaml` (Người A):**
   * Không để `low: -0.85` (sẽ không kích hoạt hỏi lại ngay cả với file nhiễu nặng).
   * Cập nhật theo số liệu Vòng 2: **`high: -0.35`**, **`medium: -0.45`**, **`low: -0.50`** (chốt lần cuối sau khi thu 25 câu mic thật ngày 01/12).
5. **Tương thích Python 3.13 & Edge-TTS v7.3.1:**
   * Không dùng `pydub` trên Python 3.13 (đã bỏ `audioop`); mọi thao tác decode audio trong repo đều dùng `imageio-ffmpeg` trực tiếp.
   * Edge-TTS v7.3.1 từ chối `rate` âm (`"-10%"`) trên giọng Việt; `tts.py` và `gen_asr_audio.py` đã tự xử lý fallback an toàn.
6. **Chạy CPU local vs. GPU server:**
   * `vad_asr.py` mặc định `ASR_DEVICE=auto`, `ASR_MODEL_NAME=auto` (tự chọn `large-v3-turbo` trên CUDA, `small` trên CPU). Trên CPU laptop chỉ nên chạy test từng câu lẻ hoặc demo dự phòng; demo chính nên nối GPU T4 (Colab/Kaggle + Tunnel) để giữ độ trễ ASR `~350 ms`.
7. **Quy tắc Git & Micro trình duyệt:**
   * Tuyệt đối **không đẩy `*.wav`, `*.mp3`, `*.zip`** lên Git (đã chặn trong `.gitignore`).
   * Khi chạy `frontend/`, luôn truy cập bằng **`http://localhost`** (không dùng IP mạng LAN không có HTTPS) để trình duyệt cấp quyền thu âm `MediaRecorder`.

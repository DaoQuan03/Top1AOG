# TỔNG KẾT PHIÊN LÀM VIỆC NGÀY 30/11/2026 (NGƯỜI B)

* **Nhánh làm việc:** `feat/frontend` (commit `4e48a1b` — đã đồng bộ cả `feat/voice-asr` và `feat/store-backend`, đẩy sạch lên GitHub).
* **Trạng thái mục tiêu:** **Hoàn thành 100%** toàn bộ kế hoạch ngày 30/11 (xong trước mốc 23:30 hơn 4 tiếng).

---

## 1. Các hạng mục đã hoàn tất hôm nay

### 1.1. Đồng bộ kiến trúc & bàn giao contract cho Người A
* Tạo tài liệu **`handoff_gguf_export_nguoi_a.md`** chốt 2 nội dung:
  1. Lệnh xuất Qwen fine-tuned sang định dạng **`GGUF (Q4_K_M)`** phù hợp chạy trên Hugging Face Spaces (`2 vCPU, 16 GB RAM`).
  2. Contract HTTP REST duy nhất **`POST /api/agent/voice`** (`multipart/form-data` → JSON gồm `reply_text`, `audio_base64`, `asr_info`, `harness_logs`, `ui_payload`, `require_pin`, `checkout_data`, `refresh_cart`, `refresh_orders`) để thay thế hoàn toàn WebSocket ở Frontend.
* Cập nhật **`.gitignore`** mở ngoại lệ `!frontend/public/samples/*.wav` và chặn `frontend/node_modules/`.
* Bổ sung **`python-multipart>=0.0.9`** vào `requirements.txt` cho upload `multipart/form-data`.

### 1.2. Chuẩn bị 4 file giọng mẫu `.wav` thật cho Ban Giám Khảo
Copy trực tiếp 4 file WAV chuẩn `16kHz mono` từ bộ 200 mẫu vào `frontend/public/samples/`:
1. `01_search_slang.wav` — Tìm tai nghe Sony dưới 2 củ rưỡi, chính hãng.
2. `02_typo_brand.wav` — Đọc lơ lớ *"giày nai"* kích hoạt tự sửa lỗi hãng (`SELF_CORRECTION`).
3. `03_missing_size.wav` — Thêm giày Nike số 1 thiếu size/màu kích hoạt hỏi lại (`CLARIFY`).
4. `04_checkout_pin.wav` — Thanh toán COD kích hoạt `PinConfirmModal` (`Secure Handoff`).

### 1.3. Hợp nhất toàn bộ hệ thống vào 1 cổng duy nhất (`server.py`)
* Phục vụ trên 1 cổng duy nhất (`PORT` đọc từ env: mặc định `8000` local / `7860` khi deploy Hugging Face Spaces).
* Gắn đủ 3 router Mock Store (`/api/v1/*`), endpoint hợp nhất `POST /api/agent/voice` (dùng `def` chạy trong threadpool, gọi thật `vad_asr.transcribe()` + `tts.synthesize_to_result()` + Harness Stub gọi trực tiếp SQLite DB), `/samples/*` và mount `frontend/dist` ở dòng cuối cùng.

### 1.4. Xây dựng giao diện lấy AI làm trung tâm (`frontend/dist/` — Hướng B không cần Node.js/build step)
* **`index.html` & `js/app.js`:** Bố cục 50/50 nổi bật **VoiceDock + HarnessLog** ở nửa trên và **ProductGrid** đánh số `#1, #2, #3...` ở nửa dưới.
* **`js/apiClient.js`:** Gọi REST thuần bằng đường dẫn tương đối (`/api/v1/*`, `/api/agent/voice`), tự quản lý `X-Session-Id`.
* **`js/voiceDock.js`:** Thu âm micro thật `MediaRecorder` (`audio/webm`), 4 trạng thái trực quan, tự phát TTS (kèm nút tắt tiếng), ô nhập text dự phòng, nút chọn nhanh biến thể `CLARIFY`, và **4 nút chạy thử giọng mẫu `.wav` thật** (vừa phát loa vừa gửi chính file `.wav` lên `POST /api/agent/voice`).
* **`js/harnessLog.js`:** Render nối tiếp mỗi `150 ms`, hiển thị badge màu `avg_logprob` đã vá khít 3 khoảng (**Xanh** `≥ -0.35`, **Vàng** `-0.50 ≤ x < -0.35`, **Đỏ** `< -0.50`), nhãn Guardrail Mức 0/1/2 và `SELF_CORRECTION`.
* **`js/pinConfirmModal.js`:** Huy hiệu *"Xác thực trực tiếp Store Backend — Không đi qua LLM"*, gọi thẳng `POST /api/v1/orders/checkout/confirm-pin` với mã PIN `123456`.
* **`js/productGrid.js` & `js/cartOrderDrawer.js`:** Lọc 5 danh mục, modal chi tiết + đánh giá, gợi ý `suggested_brands`, ngăn kéo giỏ hàng, áp mã tối ưu và quản lý/hủy đơn hàng.

---

## 2. Kết quả kiểm thử End-to-End (đều PASS 100%)

* **Giải mã `audio/webm` từ trình duyệt qua `imageio-ffmpeg`:** PASS (`67.584` samples, `4.22s`).
* **Phục vụ tĩnh `/`, `/samples/*.wav`, `/health`:** PASS (`200 OK`).
* **Trọn 4 kịch bản demo xuyên tuyến (`POST /api/agent/voice` + Edge-TTS + `confirm-pin`):**
  1. Tìm kiếm tiếng lóng giá → trả 8 sản phẩm thật + sinh audio TTS thành công.
  2. Bẫy phiên âm *"giày nai"* → log bước `SELF_CORRECTION` + trả 8 sản phẩm Nike.
  3. Thêm giỏ thiếu phân loại → Guardrail Mức 1 trả `CLARIFY` (`['color', 'size']`) → lượt tiếp theo chọn `Đen / 41` thêm vào giỏ thành công.
  4. Thanh toán COD → tự áp mã tối ưu + trả `require_pin: true` → nhập PIN `123456` xác nhận tạo đơn hàng thật và xóa giỏ hàng.

---

## 3. Lệnh chạy nhanh trên máy cục bộ

```powershell
# Chạy chuẩn (auto CPU small / GPU large-v3-turbo)
uvicorn server:app --host 127.0.0.1 --port 8000

# Hoặc chạy nhanh hơn trên laptop chỉ có CPU (dùng model base)
$env:ASR_MODEL_NAME="base"; uvicorn server:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại: **http://localhost:8000**

---

## 4. Việc cần làm tiếp vào ngày mai (01/12)

1. Merge PR **`feat/frontend`** (đã bao gồm cả `feat/voice-asr` và `feat/store-backend`) vào `main` trên GitHub.
2. Nhận model **Qwen `GGUF (Q4_K_M)`** + `ai_service/harness/loop.py` từ Người A và cắm thay thế thân hàm `run_agent_turn()` trong `server.py`.
3. Viết `Dockerfile` đóng gói 1 container duy nhất (cổng `7860`) và deploy lên **Hugging Face Spaces** để lấy link HTTPS công khai chạy 24/7.
4. Thu 25 câu mic thật để chốt lần cuối 3 mốc `avg_logprob` và quay video demo dự phòng trước hạn **02/12**.

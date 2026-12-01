---
title: Voice Shopping Agent
emoji: 🛍️
colorFrom: indigo
colorTo: cyan
sdk: docker
app_port: 7860
pinned: false
---

# Voice Shopping Agent (Agent Harness)

Trợ lý mua sắm điều khiển bằng giọng nói tiếng Việt chạy trên sàn thương mại điện tử giả lập (Mock Store), xây dựng theo kiến trúc **Agent Harness khép kín**:
* **Voice AI:** Silero VAD (ONNX) + `faster-whisper` (tự động chọn `large-v3-turbo` trên GPU CUDA / `small` `int8` trên CPU) + `normalizer.py` (chuẩn hóa tiếng lóng giá tiền, 12 thương hiệu, 6 voucher) + Edge-TTS có disk cache.
* **Agent Harness:** Vòng lặp đa lượt kèm `SessionState`, `Validator` (Pydantic `@model_validator`), `Guardrail` phân 3 mức rủi ro (0/1/2), tự sửa lỗi nghe nhầm hãng (`SELF_CORRECTION`), hỏi lại biến thể thiếu (`CLARIFY`) và bàn giao nhập mã PIN bảo mật (`Secure Handoff`).
* **Mock Store Backend:** 1.675 sản phẩm Công nghệ & Thời trang từ Tiki Public API (100% ảnh sống), tìm kiếm **SQLite FTS5 (BM25) + RapidFuzz** `< 30 ms` và đủ 7 endpoint REST chuẩn.

---

## Hướng dẫn trải nghiệm nhanh (Demo cho Ban Giám Khảo)

1. **Dùng Micro thật:** Bấm nút **Nói** trên bảng `Điều khiển bằng Giọng nói` (trên link HTTPS của Space, trình duyệt hỗ trợ thu âm trực tiếp `audio/webm`).
2. **Không cần Micro (4 nút giọng mẫu `.wav` thật):** Bấm lần lượt 4 nút mẫu để nghe giọng đầu vào và xem toàn bộ mạch suy luận trên `HarnessLog`:
   * **1. Tìm kiếm tiếng lóng:** *"Tìm hộ mình tai nghe Sony dưới hai củ rưỡi hàng chính hãng nhé"*
   * **2. Tự sửa lỗi hãng ASR (`SELF_CORRECTION`):** *"Tìm hộ mình đôi giày nai màu trắng dưới hai củ rưỡi"*
   * **3. Thiếu phân loại (`CLARIFY`):** *"Bỏ đôi giày Nike số một vào giỏ giùm mình đi"* → chọn nhanh màu/size để thêm vào giỏ.
   * **4. Áp mã & Chốt đơn PIN (`Secure Handoff`):** *"Thanh toán toàn bộ giỏ hàng bằng tiền mặt COD..."* → nhập mã PIN test **`123456`** (gửi trực tiếp sang `/api/v1/orders/checkout/confirm-pin`, không đi qua LLM).

---

## Biến môi trường cấu hình trên Hugging Face Spaces (Settings → Variables)

| Biến môi trường | Mặc định | Tác dụng |
| :--- | :---: | :--- |
| `ASR_MODEL_NAME` | `small` | Đổi sang `base` nếu muốn tốc độ ASR nhanh hơn nữa trên 2 vCPU. |
| `AGENT_MODE` | `auto` | `auto` tự bật Qwen Harness khi có `LLM_GGUF_REPO` / `LLM_BASE_URL`, ngược lại chạy Stub. |
| `LLM_GGUF_REPO` | *(trống)* | Repo Hugging Face chứa file Qwen fine-tuned `.gguf` (vd `user/voice-shopping-qwen-gguf`). |
| `LLM_GGUF_FILE` | `voice-shopping-qwen-q4_k_m.gguf` | Tên file `.gguf` cần tải từ `LLM_GGUF_REPO`. |
| `MOCK_CHECKOUT_PIN` | `123456` | Mã PIN xác nhận đặt hàng trên `PinConfirmModal`. |

*Lưu ý minh bạch dữ liệu: Kho sản phẩm gốc được kéo từ Public API Tiki; các trường phân loại (`variants`), nơi bán (`location`), mã giảm giá (`vouchers`) và đánh giá dự phòng (`reviews`) được sinh bổ sung có kiểm soát theo `configs/seed_enrichment.yaml` phục vụ kiểm thử đầy đủ 6 tool.*

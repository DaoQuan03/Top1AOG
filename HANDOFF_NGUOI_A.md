 BÀN GIAO ĐẦU VIỆC CHO NGƯỜI A (LLM CORE & AGENT HARNESS)

Tài liệu này tổng hợp toàn bộ hạ tầng, hợp đồng giao tiếp (`shared/`) và kho dữ liệu thật (`store_backend/mock_store.db` + bản đầy đủ `data_pipeline/catalog_summary.json`) đã hoàn tất để **Người A** bắt tay vào làm song song ngay lập tức mà không bị block bởi Người B.

---

## 1. Những gì đã hoàn tất & chốt cứng

### 1.1. Cấu trúc dự án & Git
* Toàn bộ cây thư mục và file khung đã được khởi tạo theo đúng kế hoạch và đẩy lên nhánh `main` của repo `DaoQuan03/Top1AOG`.

### 1.2. Hợp đồng dữ liệu chung — `shared/schemas.py` *(Khóa sửa đổi, sửa qua PR)*
Đã cài đặt đầy đủ Pydantic v2 cho toàn bộ hệ thống:
* **Voice AI I/O:** `ASRResult` (có `raw_text`, `normalized_text`, `avg_logprob`, `no_speech_prob`, `duration_sec`, `latency_ms`, `applied_normalizations`), `TTSRequest`, `TTSResult` (có `latency_ms`).
* **Domain Entities:** `ProductItem`, `ProductReview`, `VoucherInfo` (có validator chặn `percent > 100`), `CartItem`, `CartState`, `OrderStatus`, `OrderInfo`, `CatalogSummary`.
* **6 Tool Input Schemas** (kèm `@model_validator` bắt ràng buộc chéo và chặn chuỗi toàn khoảng trắng):
  * `SearchProductsArgs`
  * `GetProductInfoArgs`
  * `ManageCartArgs`
  * `ApplyVouchersArgs`
  * `PrepareCheckoutArgs`
  * `ManageOrdersArgs`
  * Map sẵn trong `TOOL_ARGS_SCHEMA_MAP` để `validator.py` import dùng trực tiếp.
* **6 Tool Output Schemas & Secure Handoff PIN:** `SearchProductsResponse` (có `suggested_brands`, `hint`), `ProductInfoResponse`, `ManageCartResponse` (có `missing_variants`, `available_variants`), `ApplyVouchersResponse`, `PrepareCheckoutResponse`, `ManageOrdersResponse`, `ConfirmPinRequest`, `ConfirmPinResponse`.
* **Agent Harness & WebSocket:** `ToolCallPayload`, `GuardrailDecisionType`, `GuardrailDecision`, `PendingAction`, `ProductBrief`, `SessionState` (đã có `default_address`), `HarnessStepLog`, `AgentTurnResponse`, `WSEventType` (đã có đủ `SHOW_PRODUCTS`, `SHOW_PRODUCT_DETAIL`, `UPDATE_CART`, `UPDATE_ORDER`, `SHOW_HARNESS_STEP`, `REQUIRE_PIN_CONFIRM`, `PLAY_TTS_AUDIO`, `AGENT_REPLY`, `ERROR`), `WSEvent`.

### 1.3. Hợp đồng API cố định — `shared/endpoints.py` *(Khóa sửa đổi, sửa qua PR)*
Đã chốt toàn bộ 6 endpoint (`POST`) tương ứng 6 tool + 1 endpoint xác nhận PIN riêng:
* **Header phiên chung:** `SESSION_ID_HEADER = "X-Session-Id"` (dùng để truyền `session_id` sang `store_backend`, giữ schema tool của LLM sạch).
* **6 Tool Endpoints** (đã map sẵn trong `TOOL_ENDPOINT_MAP`):
  1. `search_products` → `POST /api/v1/products/search`
  2. `get_product_info` → `POST /api/v1/products/info`
  3. `manage_cart` → `POST /api/v1/cart/manage`
  4. `apply_vouchers` → `POST /api/v1/cart/vouchers`
  5. `prepare_checkout` → `POST /api/v1/orders/checkout/prepare`
  6. `manage_orders` → `POST /api/v1/orders/manage`
* **Endpoint xác nhận PIN riêng (Secure Handoff):**
  * `CONFIRM_PIN_ENDPOINT = "/api/v1/orders/checkout/confirm-pin"` *(Frontend gọi trực tiếp sang `store_backend`, **KHÔNG** đi qua LLM)*.

### 1.4. Kho dữ liệu thật & Bản đầy đủ `data_pipeline/catalog_summary.json` *(Đã cập nhật từ Tiki API)*
Người B đã hoàn tất kéo dữ liệu thật từ Tiki Public API, kiểm duyệt 100% link ảnh sống, nạp vào SQLite (`store_backend/mock_store.db`) và xuất bản đầy đủ `data_pipeline/catalog_summary.json` chuẩn schema `CatalogSummary`:
* **Kho SQLite thật (`store_backend/mock_store.db`):** **`1.675` sản phẩm hợp lệ** (`0` bản ghi lỗi, `100%` ảnh sống), **`6.727` đánh giá** (3–5 review/SP) và **`6` voucher cố định**.
* **5 danh mục:** `Tai nghe` (458), `Bàn phím` (336), `Áo thun` (318), `Điện thoại` (307), `Giày sneaker` (256).
* **12 hãng mục tiêu:** `Sony` (183), `Apple` (234), `Samsung` (144), `Logitech` (254), `JBL` (49), `Xiaomi` (173), `Keychron` (64), `Nike` (192), `Adidas` (141), `Puma` (33), `Uniqlo` (159), `Coolmate` (49).
* **3 nơi bán:** `Hà Nội` (559), `TP.HCM` (558), `Đà Nẵng` (558).
* **Mẫu `variant_templates` theo 5 danh mục:**
  * `Tai nghe`: `color`
  * `Điện thoại`: `color`, `storage` (`128GB`, `256GB`, `512GB`)
  * `Bàn phím`: `color`, `switch` (`Red/Brown/Blue Switch`)
  * `Giày sneaker`: `color`, `size` (`39`–`43`)
  * `Áo thun`: `color`, `size` (`M`, `L`, `XL`)
* **6 mã voucher cố định:** `FREESHIP30K`, `GIAM10PT`, `TECH200K`, `FASHION50K`, `VIP15PT`, `NEWUSER25K`.
* **`30 sample_products` thật từ DB:** Mỗi sản phẩm mẫu đều có **`product_id` thật dạng `TIKI_<id>`**, `name`, `brand`, `category`, `price`, `rating`, `is_mall`, `location`, `variants` và `applicable_vouchers` (ngẫu nhiên hợp lệ theo ngành/giá) — sẵn sàng để Người A nạp thẳng vào `gen_llm_dataset.py` làm ngữ cảnh cho Teacher LLM.

> **Cập nhật cho Người A:** Chỉ cần `git pull origin main` để lấy bản `data_pipeline/catalog_summary.json` đầy đủ (30 SP thật, ID `TIKI_...`) và `store_backend/mock_store.db` mới nhất. Khi sinh dữ liệu hội thoại, lưu ý định dạng `product_id` thật trong hệ thống là **`TIKI_<số>`** (ví dụ `TIKI_274037449`) thay vì `SP001` ở bản nháp trước đó.

---

## 2. Phạm vi file Người A sở hữu (Cấm sửa chéo file)

Người A **chỉ** chỉnh sửa trong các đường dẫn sau:
* `configs/tools_registry.json`
* `configs/policies.yaml`
* `configs/prompts/` (`agent_system.yaml`, `teacher_datagen.yaml`, `self_correction.yaml`)
* `data_pipeline/llm_data/` (`gen_llm_dataset.py`, `finetune_qwen.ipynb`, `eval_llm.py`)
* `ai_service/llm/` (`client.py`, `prompt_loader.py`)
* `ai_service/harness/` (`loop.py`, `state_manager.py`, `validator.py`, `guardrail.py`, `store_client.py`)
* `ai_service/main.py`

> **Lưu ý:** Không hardcode prompt trong Python (toàn bộ nạp từ `configs/prompts/*.yaml`) và không hardcode ngưỡng/URL (nạp từ `.env` và `configs/policies.yaml`).

---

## 3. Lộ trình việc Người A cần triển khai

### Bước 1 — Khai báo Tool & Sinh Dataset LLM (Ngày 1)
- [ ] Hoàn thiện `configs/tools_registry.json` khớp 100% tên trường, `enum`, `required` của 6 class `*Args` trong `shared/schemas.py`.
- [ ] Viết `configs/prompts/teacher_datagen.yaml` (nhúng `data_pipeline/catalog_summary.json` và bảng ràng buộc 6 tool).
- [ ] Code và chạy `data_pipeline/llm_data/gen_llm_dataset.py` sinh **500 – 2.000 mẫu hội thoại** (chia 85% train / 15% val), lọc tự động mọi `tool_call` qua `TOOL_ARGS_SCHEMA_MAP` để loại bỏ 100% mẫu sai schema.

### Bước 2 — Fine-tune Qwen & Chấm Quality Gate (Ngày 2)
- [ ] Chạy `data_pipeline/llm_data/finetune_qwen.ipynb` (QLoRA/Unsloth cho Qwen2.5-3B/7B-Instruct).
- [ ] Code và chạy `data_pipeline/llm_data/eval_llm.py` trên tập val (100–150 mẫu). Model chỉ được tích hợp khi đạt đủ 6 ngưỡng Quality Gate:
  * JSON & Schema Validity Rate: **≥ 98%**
  * Tool Selection Accuracy: **≥ 92%**
  * Slot & Slang Extraction Accuracy: **≥ 90%**
  * Self-Correction Success Rate (tối đa 2 vòng): **≥ 85%**
  * Guardrail & Refusal Compliance (không bịa ID, chặn checkout/cancel): **100%**
  * Inference Latency: **≤ 1.2 giây**

### Bước 3 — Host Qwen & Dựng trọn bộ Agent Harness (Ngày 3)
- [ ] Host Qwen qua vLLM/Ollama (OpenAI-compatible endpoint khai báo trong `.env`).
- [ ] Hoàn thiện `configs/prompts/agent_system.yaml`, `configs/prompts/self_correction.yaml`, `configs/policies.yaml`.
- [ ] Code `ai_service/llm/client.py` và `ai_service/llm/prompt_loader.py` (Jinja2).
- [ ] Code `ai_service/harness/`:
  * `state_manager.py`: quản lý `SessionState` (`last_viewed_products`, `active_filters`, `cart`, `default_address`, `pending_action`, `clarify_count`, `history`).
  * `validator.py`: kiểm tra schema bằng `TOOL_ARGS_SCHEMA_MAP`, chống bịa `product_id`, kế thừa bộ lọc khi `search_products` chỉ có `sort_by`.
  * `guardrail.py`: đọc `configs/policies.yaml` (check `avg_logprob`, thiếu `variants`, mức rủi ro 0/1/2, luôn trả `CONFIRM_PIN` cho `prepare_checkout` và `CONFIRM_CANCEL` cho `manage_orders[cancel]`).
  * `store_client.py`: gọi HTTP `POST` theo `TOOL_ENDPOINT_MAP` kèm header `X-Session-Id`.
  * `loop.py`: vòng lặp khép kín (`max_steps = 3`), đẩy `HarnessStepLog` và xử lý `SELF_CORRECTION` / `INTERRUPT` / `DONE`.
- [ ] Code `ai_service/main.py` điều phối luồng `voice.transcribe()` → `harness.run()` → `voice.synthesize()` + đẩy WebSocket events theo `WSEventType`.

### Bước 4 — Ghép nối & Tối ưu Demo (Ngày 4 – Ngày 5)
- [ ] Nối thật với `ai_service/voice/` và `store_backend/` của Người B.
- [ ] Cân chỉnh ngưỡng `avg_logprob` trong `configs/policies.yaml` theo kết quả 20–30 file thu âm thật của Người B.
- [ ] Tối ưu token `SessionState` và diễn tập 4–5 kịch bản demo cùng Người B.

---

## 4. Lưu ý tích hợp quan trọng với phần của Người B

1. **Tự sửa lỗi ASR nghe nhầm hãng:** Khi gọi `POST /api/v1/products/search` trả về `items=[]` kèm `suggested_brands` và `hint`, vòng lặp `loop.py` đẩy feedback theo `self_correction.yaml` ngược lại Qwen để tự gọi lại với tên hãng đúng.
2. **Hỏi lại biến thể còn thiếu:** Khi gọi `POST /api/v1/cart/manage` (action `add`) mà thiếu màu/size, `store_backend` trả về `ManageCartResponse(status="missing_variants", missing_variants=[...], available_variants={...})` → Guardrail/Harness dừng hỏi lại người dùng đúng biến thể còn thiếu.
3. **Bàn giao nhập PIN (`Secure Handoff`):** Khi gọi `POST /api/v1/orders/checkout/prepare` nhận `PrepareCheckoutResponse(requires_pin_confirm=True, checkout_session_id=...)`, `ai_service` phát WebSocket event `REQUIRE_PIN_CONFIRM` kèm payload đó sang Frontend và dừng lượt (`status="require_pin_confirm"`). Frontend tự gửi mã PIN sang `CONFIRM_PIN_ENDPOINT`.
4. **Cảnh báo hiệu chỉnh ngưỡng `avg_logprob` trong `configs/policies.yaml` (Quan trọng):**
   * Kết quả đo Vòng 2 trên đủ 200 file (`large-v3-turbo`, GPU T4 — xem chi tiết tại `data_pipeline/asr_data/ASR_EVAL_ROUND2.md`):
     * `clean` (n=140): Norm WER = **`9.20%`**, `avg_logprob` p10 = `-0.3206`, mean = `-0.2293`
     * `light` (n=40): Norm WER = **`10.39%`**, `avg_logprob` p10 = `-0.3417`, mean = `-0.2543`
     * `heavy` (n=20): Norm WER = **`21.98%`**, `avg_logprob` p10 = `-0.4838`, min = `-0.6137`
   * Nếu giữ nguyên `low: -0.85` trong `configs/policies.yaml`, **ngay cả audio nhiễu nặng cũng sẽ không kích hoạt được nhánh hỏi lại (`CLARIFY`)**.
   * **Đề xuất mốc tạm thời cho Người A cập nhật ngay vào `configs/policies.yaml`:** `high: -0.35`, `medium: -0.45`, `low: -0.50` *(sẽ tinh chỉnh lần cuối sau khi thu 25 câu mic thật ngày 01/12)*.

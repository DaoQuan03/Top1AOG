# HƯỚNG DẪN XUẤT GGUF (Q4_K_M) & CONTRACT REST `POST /api/agent/voice` (GỬI NGƯỜI A)

Tài liệu này chốt 2 nội dung để sáng **01/12** ghép thẳng model Qwen fine-tuned + Agent Harness của **Người A** vào `server.py` chạy 1 Docker container duy nhất trên **Hugging Face Spaces (2 vCPU, 16 GB RAM)**.

---

## 1. Hướng dẫn xuất model Qwen sang GGUF (`Q4_K_M`)

Nếu fine-tune bằng **Unsloth** trong `data_pipeline/llm_data/finetune_qwen.ipynb`, xuất thẳng 1 file `.gguf` bằng đúng 1 dòng lệnh:

```python
model.save_pretrained_gguf(
    "qwen2.5-voice-shopping-gguf",
    tokenizer,
    quantization_method="q4_k_m",
)
```

* **Khuyến nghị kích thước:**
  * `Qwen2.5-3B-Instruct` (`Q4_K_M` ≈ **2.0 GB**): chạy mượt nhất trên Hugging Face Spaces Free (`2 vCPU, 16 GB RAM`), tốc độ phản hồi nhanh, không lo OOM.
  * `Qwen2.5-7B-Instruct` (`Q4_K_M` ≈ **4.7 GB**): vẫn đủ RAM 16 GB nhưng sẽ chậm hơn trên 2 vCPU.
* **Nơi lưu model để Docker tải tự động lúc build/start:** Upload file `.gguf` lên Hugging Face Hub (repo public hoặc private kèm `HF_TOKEN`), rồi gửi tên repo + tên file `.gguf` cho Người B điền vào biến môi trường `LLM_GGUF_REPO` và `LLM_GGUF_FILE`.
* **Thư viện inference trên CPU:** `llama-cpp-python` (hoặc server OpenAI-compatible của `llama-cpp-python` / Ollama trong cùng container).

---

## 2. Contract HTTP REST duy nhất: `POST /api/agent/voice`

Để bỏ hoàn toàn WebSocket ở Frontend và tránh lỗi CORS/HTTPS trên Hugging Face Spaces, Frontend gọi duy nhất 1 endpoint `POST /api/agent/voice` (cổng `8000` local / `7860` HF Spaces).

### 2.1. Request (`multipart/form-data`)
| Trường | Kiểu | Bắt buộc | Mô tả |
| :--- | :--- | :---: | :--- |
| `audio` | `UploadFile` (`webm`/`wav`/`ogg`) | Tùy chọn* | File ghi âm từ micro trình duyệt hoặc 1 trong 4 file WAV mẫu. |
| `text` | `string` | Tùy chọn* | Văn bản gõ tay dự phòng (khi không gửi `audio`). |
| `session_id` | `string` | Có | Mã phiên của trình duyệt (mặc định `"default_session"`). |

*\*Phải có ít nhất 1 trong 2 trường `audio` hoặc `text`.*

### 2.2. Response (`application/json`)
```json
{
  "session_id": "sess_abc123",
  "reply_text": "Mình tìm thấy 5 mẫu tai nghe Sony chính hãng dưới 2.500.000đ cho bạn nhé.",
  "audio_base64": "<chuỗi base64 MP3 từ tts.py>",
  "asr_info": {
    "raw_text": "tìm hộ mình tai nghe Sony dưới 2 củ rưỡi hàng chính hãng nhé",
    "normalized_text": "tìm hộ mình tai nghe Sony dưới 2500000 hàng chính hãng nhé",
    "avg_logprob": -0.2214,
    "no_speech_prob": 0.0031,
    "latency_ms": 345,
    "applied_normalizations": ["2 củ rưỡi -> 2500000"]
  },
  "harness_logs": [
    {
      "step": 1,
      "stage": "ASR",
      "status": "success",
      "detail": "Nhận diện & chuẩn hóa: 'tìm hộ mình tai nghe Sony dưới 2500000 hàng chính hãng nhé'",
      "latency_ms": 345
    },
    {
      "step": 2,
      "stage": "GUARDRAIL",
      "status": "success",
      "risk_level": 0,
      "detail": "Mức rủi ro 0 (An toàn) — Cho phép tự động thực thi search_products",
      "latency_ms": 2
    },
    {
      "step": 3,
      "stage": "TOOL_EXEC",
      "status": "success",
      "tool_name": "search_products",
      "detail": "Tìm thấy 5 sản phẩm phù hợp (SQLite FTS5)",
      "latency_ms": 14
    }
  ],
  "ui_payload": {
    "type": "products",
    "products": [],
    "suggested_brands": [],
    "clarify_options": null
  },
  "require_pin": false,
  "checkout_data": null,
  "refresh_cart": false,
  "refresh_orders": false,
  "total_latency_ms": 820
}
```

### 2.3. Quy ước `ui_payload` & `require_pin`
1. **Khi tìm kiếm sản phẩm:** `ui_payload = {"type": "products", "products": [...], "suggested_brands": [...]}`.
2. **Khi Guardrail hỏi lại biến thể thiếu (`CLARIFY`):**
   ```json
   "ui_payload": {
     "type": "clarify",
     "product_id": "TIKI_12345",
     "product_name": "Giày Nike Air Force 1",
     "missing_variants": ["color", "size"],
     "available_variants": {"color": ["Đen", "Trắng"], "size": ["39", "40", "41", "42"]}
   }
   ```
   *(Frontend sẽ tự hiển thị nút chọn nhanh màu/size cho người dùng bấm hoặc nói tiếp.)*
3. **Khi kích hoạt thanh toán (`prepare_checkout`):**
   * `require_pin: true`
   * `checkout_data`: nguyên JSON của `PrepareCheckoutResponse` (có `checkout_session_id`, `final_total`, `payment_method`, `shipping_address`, `items`).
   * Frontend tự mở `PinConfirmModal` và gửi PIN trực tiếp sang `POST /api/v1/orders/checkout/confirm-pin` (**không đi qua LLM**).

---

## 3. Cách cắm Agent của Người A vào `server.py` (Ngày 01/12)

Trong `server.py`, phần gọi Agent đang được tách gọn trong 1 hàm duy nhất `run_agent_turn(session_id, normalized_text, asr_info)`. Ngày 01/12 Người A chỉ cần thay thân hàm này bằng `harness.loop.run(...)` (truyền `store_client` gọi trực tiếp `http://127.0.0.1:8000` hoặc `httpx.ASGITransport(app=app)`) mà không cần sửa Frontend!

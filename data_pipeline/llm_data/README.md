# Phần A — cách chạy và bàn giao

Chỉ notebook `finetune_qwen.ipynb` chạy train. Các file `.py` sinh dữ liệu,
đánh giá hoặc chạy ứng dụng. Chưa có model đã train hay kết quả quality gate
trong repo. Các kiểm thử offline dùng model/Store giả, không phải đánh giá Qwen.

## 1. Chuẩn bị trên máy local

Chạy từ thư mục gốc repo, Python 3.11/3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r data_pipeline/llm_data/requirements.txt
Copy-Item .env.example .env
python -m pytest ai_service/harness/test_harness.py -q
```

Chỉ copy `.env.example` khi chưa có `.env`, tránh ghi đè cấu hình riêng.
Điền `TEACHER_BASE_URL`, `TEACHER_MODEL`, `TEACHER_API_KEY` của dịch vụ Teacher
tương thích OpenAI mà đội được phép sử dụng. URL gồm `/v1`; không commit key.
Teacher cần trả JSON và đủ context cho catalog + schema. Sinh 1.000 mẫu có thể
tốn phí API; lệnh `--dry-run` không gọi API. Script không tự chạy sinh dữ liệu khi import.

## 2. Rà catalog và sinh dataset

```powershell
python -m data_pipeline.llm_data.gen_llm_dataset --dry-run
```

Đọc `reports/catalog_review.json`. Catalog hiện có các dấu hiệu gán sai hãng/danh mục,
ví dụ iPhone trong Tai nghe, phụ kiện trong Điện thoại, tên hãng không khớp tên sản phẩm.
Các kiểm tra tên chỉ là cảnh báo heuristic, không chứng minh toàn bộ nhãn đúng/sai.
B cần rà lại `catalog_summary.json` và DB; A không tự sửa dữ liệu của B.
Chỉ đổi `dataset.catalog_reviewed: true` trong `pipeline_config.yaml` sau khi đã rà.
Không bật chỉ để bỏ qua lỗi. DB có các trường mô phỏng; khai báo rõ nguồn và dữ liệu
bổ sung/mô phỏng trong README bài nộp, không mô tả review sinh thêm là review thật.

```powershell
python -m data_pipeline.llm_data.gen_llm_dataset
```

Đầu ra `datasets/train.jsonl`, `datasets/val.jsonl`, `reports/dataset_report.json`.
Mục tiêu 1.000 mẫu, khoảng 850/150; có thể lệch nhẹ do giữ nguyên nhóm hội thoại.
Không chia các lượt cùng `scenario_id` sang hai tập. Lọc gần trùng Jaccard toàn bộ
trước khi chia; vẫn nên đọc thủ công một phần để kiểm tra tính tự nhiên và nhãn.
Mỗi dòng gồm `id`, `scenario_id`, `scenario`, `tags`, `session_state`, `messages`,
`expected` (tool_call, slots, guardrail, correction).
Nhãn `expected` không đưa vào prompt model. Chỉ đáp án assistant cuối dùng tính loss.
Mẫu đầu vào cố tình sai của ca self-correction được giữ làm ngữ cảnh, không làm target.

Quota phủ sáu tool, hỏi lại, tự sửa và hội thoại. Mẫu tool phải qua Pydantic,
ID/biến thể/giá trong state phải khớp catalog. Không đủ quota thì script dừng,
không xuất train/val thiếu. `reports/accepted_partial.jsonl` và `rejected.jsonl`
giúp rà lỗi; lần chạy mới sinh lại, chưa hỗ trợ resume cuộc gọi Teacher.

## 3. Mở notebook trên Colab/Kaggle

- Khuyến nghị Colab Pro, ưu tiên L4 24 GB nếu được cấp; T4 16 GB là phương án khác.
  High RAM nếu có. Loại GPU thực tế phụ thuộc tài nguyên được cấp.
- Kaggle: chọn GPU T4 x2, bật Internet để cài thư viện/tải model. Notebook dùng
  GPU số 0; không coi hai GPU 16 GB là một GPU 32 GB. Không chọn TPU cho notebook này.
- CPU chỉ phù hợp DRY_RUN và script kiểm tra/sinh dữ liệu qua API.
- Clone/giải nén repo đầy đủ, kèm `shared/`, `configs/`, và hai file JSONL vào runtime.
  Nếu dùng repo riêng tư, dùng cách tải/xác thực riêng, không ghi token vào cell.

Chạy cell theo thứ tự:

1. Đặt `PROJECT_ROOT` đến thư mục repo. Nếu mở ngay trong thư mục gốc thì dùng mặc định.
   Có thể gán biến môi trường trước cell hoặc sửa biểu thức đường dẫn trực tiếp.
2. Để `DRY_RUN=True`; chạy tất cả cell. Nếu chưa có dataset, notebook báo
   `DATA_READY=False` và không train. Đây không phải kiểm tra thành công dữ liệu train.
3. Sau khi dữ liệu sẵn sàng, đặt `DRY_RUN=False`, `DEBUG=True`; chạy từ đầu.
   Chế độ này chạy ba bước, thử eval/checkpoint/xuất adapter trên ít mẫu.
4. Đọc log, kiểm tra `debug/final_adapter/adapter_config.json`, file trọng số adapter,
   tokenizer, checkpoint và `sanity_reply.txt`. Debug không đại diện chất lượng model.
5. Train thật: `DRY_RUN=False`, `DEBUG=False`; chạy lại từ đầu. Model mặc định
   Qwen2.5-3B-Instruct, QLoRA 4-bit, LoRA rank 16, batch 1, context 4.096, hai epoch.
   Thông số lấy từ YAML; không cần 7B ngay. Có thể tăng lên 7B sau khi đo 3B.
6. Notebook sẽ báo lỗi nếu hội thoại vượt context; rút prompt/state hoặc tăng context,
   không âm thầm cắt mất đáp án. Context của JSON schema + state có thể khá dài.

Colab: bật `MOUNT_DRIVE=True` và đặt `OUTPUT_ROOT` vào thư mục riêng trong Drive
để checkpoint tồn tại khi runtime bị ngắt. Dataset có thể để trên disk runtime.
Nếu để output mặc định ở `/content`, phải sao lưu trước khi phiên kết thúc.
Kaggle: output mặc định `/kaggle/working/voice-shopping-output`; dùng Save Version /
Save & Run All để lưu Output. Tải checkpoint từ phiên trước làm input và đặt
`RESUME_FROM_CHECKPOINT` tới checkpoint cụ thể để tiếp tục.
Giá trị `"latest"` chỉ tìm trong thư mục RUN_DIR hiện tại, không tự tìm checkpoint ở Drive.

Đầu ra train thật: `outputs/qwen-shopping/` (hoặc OUTPUT_ROOT đã chọn), gồm:

- `final_adapter/`: adapter và tokenizer; cần base model tương ứng khi nạp.
- `checkpoints/`: checkpoint có trạng thái optimizer để resume.
- `run_config.json`: thông số, hash dữ liệu, revision base model và GPU thực tế.
- `training_log.json`, `train_results.json`, `eval_results.json`, `packages.txt`.
- `sanity_reply.txt`: một câu sinh thử, không phải quality gate.
- `adapter_and_logs.zip`: adapter/tokenizer/log; không gom checkpoint/model lớn.

Notebook có cell tải ZIP trên Colab và xuất kết quả qua Kaggle Output. Không tự upload
model/dataset lên Hub công khai. Kiểm tra giấy phép base model, dữ liệu và công cụ trước
khi phân phối. Thư viện GPU được cài theo YAML, phiên bản thực tế ghi trong packages.txt;
cần giữ file này cùng artifact để tái lập môi trường. Chưa xác minh chạy train GPU
trên máy local hiện tại.

## 4. Host và chạy quality gate

Trong YAML, bật `training.export_merged` để xuất `merged_model/` cho vLLM hoặc
`training.export_gguf` để xuất GGUF q4_k_m cho Ollama. Có thể cần nhiều RAM/disk hơn
lúc train, và bước GGUF có thể tải/build llama.cpp. Không chạy vLLM chung môi trường
train nếu có xung đột dependency; dùng môi trường phục vụ model riêng.

Ví dụ vLLM trên máy/server GPU Linux có thể truy cập từ AI service:

```bash
vllm serve /path/to/merged_model --served-model-name voice-shopping-qwen --host 0.0.0.0 --port 8002
```

Với Ollama: `ollama create voice-shopping-qwen -f /path/to/Modelfile`, trong đó
Modelfile có `FROM /path/to/exported.gguf`; giữ đúng chat template Qwen đã dùng khi train.
API tương thích OpenAI của Ollama dùng URL cấu hình đến `/v1` của server Ollama.
Điền `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` vào `.env`.
Host model trên máy/server được duy trì cho bản demo; notebook runtime không phải
hạ tầng phục vụ lâu dài. Endpoint model, AI và Store là các service khác nhau.

```powershell
python -m data_pipeline.llm_data.eval_llm --dry-run
python -m data_pipeline.llm_data.eval_llm --limit 10
python -m data_pipeline.llm_data.eval_llm
```

Lệnh đầy đủ mới ghi `reports/eval_report.json`. Debug/dry-run ghi `eval_debug.json`
với `passed=false`, không ghi đè báo cáo nghiệm thu. Báo cáo đạt chỉ khi đủ mẫu,
đủ sáu tool, có ca PIN/hủy đơn và tối thiểu mười ca sửa lỗi/mười ca an toàn.
Các ngưỡng: schema >=98%, chọn tool >=92%, tham số >=90%, tự sửa trong tối đa
hai lần >=85%, an toàn 100%, latency trung bình <=1,2 giây.
So khớp tham số sau chuẩn hóa phạt cả tham số model tự bịa thêm.
Đánh giá an toàn ở đây là phát lại quyết định Guardrail trên output model;
kiểm thử Harness kiểm tra thêm việc tool có thực sự bị chặn và không bị chạy lặp.
Không dùng một chỉ số thay cho toàn bộ kiểm thử đầu-cuối.

Nếu bất kỳ gate nào trượt, bổ sung mẫu vào train và train lại; không chuyển mẫu val
đã dùng đánh giá vào train rồi tiếp tục báo cùng tập val là chưa từng thấy.
Đo lại sau khi đổi quantization, model hoặc môi trường host.

## 5. Chạy AI service và nối với B

```powershell
python -m uvicorn ai_service.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Trước khi chạy: Store của B phải hoạt động, đặt STORE_BASE_URL, LLM_* và
EVAL_REPORT_PATH đúng. Service từ chối startup nếu báo cáo chưa đạt hoặc không khớp
model/base URL được cấu hình. Không sửa `passed` bằng tay để bỏ qua quality gate.
Ví dụ localhost trong `.env.example` chỉ dùng dev; đổi bằng host thật khi deploy.

Các route mới của A (cần B nối frontend theo bảng này):

| Route | Input | Output |
|---|---|---|
| GET `/health` | Không | Tình trạng process, không chứng minh model/Store/Voice hoạt động |
| POST `/api/v1/agent/text` | JSON `session_id`, `text`, tùy chọn `default_address` | AgentTurnResponse |
| POST `/api/v1/agent/voice` | Audio bytes thô, header X-Session-Id | AgentTurnResponse có ASRResult |
| POST `/api/v1/agent/confirm-cancel` | JSON `session_id`, `confirmed` boolean | Chỉ xử lý hành động đang chờ trong phiên |
| WS `/ws/{session_id}` | Kết nối trước khi gửi lượt nói/text | WSEvent theo shared/schemas.py |

Mỗi người dùng tạo session_id riêng, ví dụ UUID, và giữ nguyên ở cả AI và Store.
Nếu bật AGENT_API_KEY, truyền X-Agent-Key trong HTTP; sau khi mở WebSocket gửi
frame JSON đầu tiên `{"key":"..."}`. Đây là khóa demo dùng chung, chưa phải đăng nhập
hay phân quyền riêng từng người dùng; chỉ cấp quyền truy cập bản demo cho người dùng
được phép. Không bật nhiều worker/replica vì state/lock/WS đang trong RAM.
Cấu hình CORS_ORIGINS đúng origin frontend; bật HTTPS/WSS khi deploy.

Giữ nguyên sáu endpoint trong TOOL_ENDPOINT_MAP, đều POST; truyền X-Session-Id.
Không dùng database trực tiếp từ Harness. A không import code nghiệp vụ của B.

Voice cần B xuất `transcribe(audio_bytes) -> ASRResult`,
`synthesize(text) -> bytes | TTSResult`; có thể sync hoặc async.
TTS bytes được chuyển base64 vào TTSResult. Đặt ENABLE_TTS=true khi Voice sẵn sàng.
Voice chưa triển khai thì route voice trả 503; route text vẫn dùng được khi model/Store
và quality gate sẵn sàng. Cần thống nhất định dạng audio với B để trình duyệt phát đúng.

Checkout chỉ gọi prepare để lấy checkout_session_id rồi phát REQUIRE_PIN_CONFIRM.
Frontend gọi thẳng CONFIRM_PIN_ENDPOINT của Store; PIN không đi vào AI service.
Sau PIN, frontend/Store cập nhật giỏ và đơn; lượt nhạy cảm tiếp theo AI đọc lại giỏ.
Hủy đơn dùng status `require_cancel_confirm`; UI gọi confirm-cancel hoặc người dùng
nói đúng một câu xác nhận trong policies.yaml. Không nhận cờ confirmed từ model.

Đã có bảo vệ: confidence gate trước mọi thao tác, kiểm tra ID bằng API đọc, giới hạn
vòng lặp, hỏi lại tối đa một lần liên tiếp, hết hạn xác nhận, không tự retry thao tác
khi response Store sai contract hoặc lỗi mạng gây kết quả không rõ.
Store của B vẫn phải kiểm tra phiên, tồn kho, biến thể và tính nhất quán khi ghi dữ liệu.

## 6. Việc chung sau khi demo dev ổn định

Ngày cuối phối hợp B làm Dockerfile, compose, deploy và eval_pipeline.py với toàn bộ
audio TTS + bản thu thật. Chưa tạo Docker/deploy trong lần triển khai phần A này vì
Voice/API Store/frontend còn là khung và chưa diễn tập demo đủ điều kiện theo kế hoạch.
Giữ cấu hình mount được ở môi trường demo. Duy trì link hoạt động theo thể lệ và
chuẩn bị README bài nộp, slide/video/hướng dẫn sử dụng cùng B.

## Nguồn kỹ thuật

- [Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md)
- [TRL SFTTrainer và prompt/completion](https://huggingface.co/docs/trl/sft_trainer)
- [Unsloth xuất vLLM](https://unsloth.ai/docs/basics/inference-and-deployment/vllm-guide.md)
- [Unsloth xuất GGUF](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf.md)

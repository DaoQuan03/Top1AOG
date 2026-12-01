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
Nếu chọn Teacher API, điền `TEACHER_BASE_URL`, `TEACHER_MODEL`, `TEACHER_API_KEY` của dịch vụ Teacher
tương thích OpenAI mà đội được phép sử dụng. URL gồm `/v1`; không commit key.
Teacher cần trả JSON và đủ context cho catalog + schema. Sinh 1.000 mẫu có thể
tốn phí API; lệnh `--dry-run` không gọi API. Script không tự chạy sinh dữ liệu khi import.

## 2. Rà catalog và sinh dataset

Cách không cần API: sinh hội thoại có nhãn từ Mock Store bằng template:

```powershell
python -m data_pipeline.llm_data.gen_mock_dataset --database store_backend/mock_store.db
```

Lệnh chỉ đọc DB, lọc các nhãn nghi vấn theo tên/hãng/danh mục rồi sinh 1.000 hội thoại.
Bộ hiện tại giữ lại 347/1.675 sản phẩm, có bốn danh mục; gồm 853 train và 147 validation.
Đầu ra ở `datasets/`: train.jsonl, val.jsonl, catalog_summary.json, mock_dataset_report.json
và gói `mock_training_data.zip` để upload lên Drive. Không sửa DB hoặc catalog gốc của B.
Đây là dữ liệu tổng hợp theo template, không thay cho hội thoại người thật. Việc lọc tên
chỉ là heuristic, không bảo đảm mọi nhãn đều đúng. Mỗi mẫu có data_origin=synthetic_templates;
evaluation dùng validation cùng nguồn luôn ghi independent_validation=false và không chứng nhận
quality gate thực tế. Cần bổ sung tập kiểm tra độc lập trước khi nghiệm thu.

Cách Teacher API vẫn có sẵn nếu đội muốn bổ sung dữ liệu đa dạng hơn:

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

`finetune_qwen.ipynb` hiện là **một notebook độc lập**, hướng tới Colab Pro.
Upload đúng file đó lên Colab, không cần clone repo hay upload code/YAML.
Schema, prompt, script sinh dữ liệu/eval và cấu hình đều đã được nhúng trong notebook.
Mặc định notebook sinh/dùng dữ liệu mock bằng template, không cần API.

1. Mở Colab → Upload notebook → chọn `finetune_qwen.ipynb`.
2. Upload **mock_training_data.zip** đã chuẩn bị vào `MyDrive/VoiceShoppingAgent/data/`.
   Hoặc upload `mock_store.db` và để notebook tự sinh hội thoại từ DB trên Colab.
   Mặc định **train thật**: `DRY_RUN=False`, `DEBUG=False`, `DATA_SOURCE="mock"`, `USE_DRIVE=True`.
   ZIP được mở ra thành train/val/catalog + báo cáo, không cần tự giải nén.
3. Nếu chọn `DATA_SOURCE="upload"`: chọn `train.jsonl`, `val.jsonl`, `catalog_summary.json` đã rà.
   Nếu file đã có ở Drive/data thì không yêu cầu upload lại. `DATA_SOURCE="drive"`
   dùng file đã đặt trực tiếp trong thư mục data. Muốn thay bộ dữ liệu, bật FORCE_UPLOAD ở cell dữ liệu.
4. Nếu muốn dùng Teacher thay template, chọn `DATA_SOURCE="teacher"`, điền URL/model và thêm
   `TEACHER_API_KEY` trong Colab Secrets. Chỉ bật `GENERATE_DATASET=True` và
   `CATALOG_REVIEWED=True` sau khi B đã rà catalog. Teacher có phí API riêng;
   không dùng credit Colab. Có thể sinh bằng CPU, không cần giữ GPU trong lúc gọi API.
5. Chọn runtime **L4**, bật RAM cao cấp nếu được cấp. Với mock dataset do notebook sinh,
   bước lọc/schema/hash được kiểm tra tự động; không cần giả vờ catalog đã được review thủ công.
   Với dữ liệu upload/Teacher riêng, vẫn cần `CATALOG_REVIEWED=True` sau khi đã rà.
   Bấm chạy các cell từ đầu: notebook kiểm tra dữ liệu
   trước khi cài bộ train GPU/tải model, sau đó train thật, không bắt buộc debug.
6. Giữ `DRY_RUN=False`, `DEBUG=False` để train thật.
   Mặc định Qwen2.5-3B-Instruct, QLoRA 4-bit, rank 16, context 4.096, hai epoch.
   Batch tự chọn theo VRAM thực tế, hoặc đặt BATCH_SIZE thủ công.
7. Cell đánh giá chấm model ngay trên GPU Colab, không cần API host. Kết quả debug
   luôn không đạt quality gate. Cần đo lại trên endpoint deploy trước khi tích hợp.
8. Bật `DOWNLOAD_ZIP=True` nếu muốn tải adapter/log và dataset/catalog về máy.
   Kết quả/checkpoint vẫn nằm trên Drive. Khi đã lưu đủ, disconnect/delete runtime để ngừng tiêu GPU.

Với số dư tham khảo **495,42 compute units**, chưa có mức CU/giờ thực tế nên không
cam kết số giờ GPU. Điền mức Colab đang hiển thị vào `CU_PER_HOUR` để xem ước lượng.
L4 là lựa chọn bắt đầu cho 3B; A100 có thể cân nhắc khi thử 7B hoặc cần thêm VRAM.
Không cần H100. Không chọn TPU cho notebook QLoRA CUDA này.

`RESUME_FROM_CHECKPOINT="latest"` tìm checkpoint trong đúng RUN_NAME/model/debug-full.
Có thể điền đường dẫn cụ thể, nhưng nên giữ cùng RUN_NAME. Notebook kiểm tra chữ ký
dữ liệu/model/batch/context khi resume; khác cấu hình thì dùng RUN_NAME mới.
Không ghi đè một thư mục đã có checkpoint mà chưa chọn resume.
Khi chọn mock, notebook sinh dataset trước khi train nếu chưa có. Với dữ liệu ngoài,
thiếu dữ liệu hoặc catalog chưa duyệt thì dừng trước train.
Vượt context sẽ báo ID/độ dài, không cắt mất đáp án. Chỉ assistant cuối được tính loss.

Đầu ra trên Drive: `VoiceShoppingAgent/runs/<RUN_NAME>/<MODEL_NAME>/full/`:

- `final_adapter/`, `checkpoints/`: adapter/tokenizer và checkpoint để resume.
- `preflight.json`, `run_manifest.json`: thông số, hash dữ liệu/source, revision model/GPU thực tế.
- `progress.json`, `training_log.json`, `train_results.json`, `eval_results.json`, `packages.txt`.
- `colab_eval_report.json`: chỉ số đo trên Colab, không thay thế báo cáo endpoint.
- `adapter_and_logs.zip`, `dataset_and_catalog.zip`: file tải về.
- `merged_model/` hoặc `gguf/` nếu bật xuất model tương ứng ở cell đầu.

Thư viện GPU chỉ cài khi tắt DRY_RUN; phiên bản thực tế ghi trong packages.txt.
Notebook không tự upload model/dataset lên Hub công khai. Chưa chạy train GPU tại local.
Để cập nhật snapshot sau khi sửa helper/schema/prompt, chạy lại:

```powershell
python -m data_pipeline.llm_data.build_colab_notebook
python -m pytest ai_service/harness/test_harness.py data_pipeline/llm_data/test_colab_notebook.py -q
```

`build_colab_notebook.py` chỉ dùng để bảo trì ở repo; không cần upload nó lên Colab.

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

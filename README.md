# Voice Shopping Agent (Agent Harness)

Trợ lý mua sắm điều khiển bằng giọng nói tiếng Việt chạy trên sàn thương mại điện tử giả lập (Mock Store), xây dựng theo kiến trúc **Agent Harness khép kín**:
* **Đường dẫn trực tuyến (Modal GPU T4):** `https://daoquan03--voice-shopping.modal.run`
  *(Hệ thống chạy trên GPU Serverless — lượt truy cập đầu tiên sau thời gian nghỉ cần ~20–35 giây khởi động GPU và nạp mô hình; các thao tác kế tiếp phản hồi trong ~1 giây.)*
* **Đăng nhập & Xác thực:** Không cần tài khoản đăng nhập (tự cấp `session_id` độc lập theo trình duyệt). Mã PIN xác nhận đặt hàng (**Secure Handoff**): **`123456`**.

---

## 1. Thư viện & Công cụ cần cài đặt

### 1.1. Yêu cầu hệ thống
* **Python:** `3.11` hoặc `3.12`
* **Công cụ hệ thống:** `ffmpeg` (giải mã audio từ micro), `zstd` (giải nén Ollama trên Linux/Colab), `ollama` (chạy mô hình LLM GGUF trên GPU/CPU), `cloudflared` (tạo tunnel HTTPS khi chạy trên Colab).

### 1.2. Thư viện Python lõi (`requirements.txt`)
Cài đặt toàn bộ gói nền bằng 1 lệnh:
```bash
pip install -r requirements.txt
```
Chi tiết các thư viện trong [`requirements.txt`](requirements.txt):
* **API & Server:** `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `python-multipart>=0.0.9`, `pydantic>=2.10.0`, `PyYAML>=6.0.2`, `Jinja2>=3.1.0`, `python-dotenv>=1.0.0`, `requests>=2.32.0`, `httpx>=0.27.0`
* **Tìm kiếm & Chuẩn hóa gần đúng:** `rapidfuzz>=3.9.0`
* **Voice AI (VAD, ASR, TTS, Audio):** `faster-whisper>=1.1.0`, `edge-tts>=7.0.0`, `imageio-ffmpeg>=0.5.0`, `soundfile>=0.12.1`, `numpy>=1.26.0`, `jiwer>=3.0.0`
* **Kiểm thử tự động:** `pytest>=8.0.0`

### 1.3. Thư viện bổ sung theo môi trường chạy
* **Khi chạy GPU NVIDIA (Colab T4 / Linux CUDA) & chuyển đổi `PhoWhisper-small` sang CTranslate2:**
  ```bash
  pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 huggingface_hub transformers sentencepiece
  pip install torch --index-url https://download.pytorch.org/whl/cpu   # Chỉ cần khi convert PhoWhisper trên CPU
  ```
* **Khi triển khai lên Modal.com:**
  ```bash
  pip install modal
  ```

---

## 2. Hướng dẫn chạy trên Google Colab (GPU T4)

Mở notebook Colab mới → chọn **Runtime → Change runtime type → T4 GPU**, rồi chạy tuần tự **3 cell** dưới đây:

### Cell 1 — Cài công cụ, clone mã nguồn & cài thư viện (~45 giây)
```python
import os
os.chdir("/content")

!apt-get -qq update && apt-get -qq install -y zstd psmisc ffmpeg
!curl -fsSL https://ollama.com/install.sh | sh
!curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared

!rm -rf /content/Top1AOG
!git clone https://github.com/DaoQuan03/Top1AOG.git /content/Top1AOG
os.chdir("/content/Top1AOG")
!git log -1 --oneline
!pip -q install -r requirements.txt nvidia-cublas-cu12 nvidia-cudnn-cu12 huggingface_hub transformers sentencepiece
```

### Cell 2 — Nạp Qwen 3B vào Ollama (GPU) & convert `PhoWhisper-small` CT2 (`float16`) (~60 giây)
```python
import os, subprocess, time
from huggingface_hub import hf_hub_download

os.chdir("/content/Top1AOG")

# 1. Tải GGUF Qwen 3B fine-tuned & nạp vào Ollama trên GPU T4
gguf = hf_hub_download("manhha2502/voice-shopping-qwen-3b-gguf", "voice-shopping-qwen-q4_k_m.gguf")
open("/tmp/Modelfile", "w").write(f"FROM {gguf}\nPARAMETER num_ctx 4096\nPARAMETER temperature 0\n")

!fuser -k 11434/tcp || true
subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
time.sleep(3)
!ollama create voice-shopping-qwen -f /tmp/Modelfile
!curl -s http://127.0.0.1:11434/api/generate -d '{"model":"voice-shopping-qwen","prompt":"hi","stream":false,"options":{"num_predict":1}}' > /dev/null
!ollama ps

# 2. Convert vinai/PhoWhisper-small -> CTranslate2 float16
import ctranslate2
from transformers import AutoTokenizer, AutoFeatureExtractor

out_dir = "/content/Top1AOG/models/phowhisper-small-ct2-fp16"
ctranslate2.converters.TransformersConverter("vinai/PhoWhisper-small").convert(
    out_dir, quantization="float16", force=True
)
AutoTokenizer.from_pretrained("vinai/PhoWhisper-small", use_fast=True).save_pretrained(out_dir)
AutoFeatureExtractor.from_pretrained("vinai/PhoWhisper-small").save_pretrained(out_dir)
print("OK! Qwen + PhoWhisper-small đã sẵn sàng trên GPU.")
```

### Cell 3 — Khởi chạy `uvicorn` & mở link HTTPS Cloudflare (~10 giây)
```python
import os, re, subprocess, time, nvidia.cublas.lib, nvidia.cudnn.lib

os.chdir("/content/Top1AOG")
!fuser -k 8000/tcp || true
!killall cloudflared 2>/dev/null || true
time.sleep(1)

env = os.environ.copy()
cuda_libs = f"{nvidia.cublas.lib.__path__[0]}:{nvidia.cudnn.lib.__path__[0]}"
env["LD_LIBRARY_PATH"] = cuda_libs + ":" + env.get("LD_LIBRARY_PATH", "")
env["PYTHONPATH"] = "/content/Top1AOG"
env["LLM_BASE_URL"] = "http://127.0.0.1:11434/v1"
env["LLM_MODEL"] = "voice-shopping-qwen"
env["LLM_API_KEY"] = "ollama"
env["AGENT_MODE"] = "harness"
env["ASR_DEVICE"] = "cuda"
env["ASR_MODEL_NAME"] = "/content/Top1AOG/models/phowhisper-small-ct2-fp16"
env["ASR_COMPUTE_TYPE"] = "float16"
env["TTS_ENABLED"] = "1"
env["TTS_PROVIDER"] = "auto"  # Tự dùng Edge-TTS, fallback sang Google Vietnamese TTS nếu bị chặn IP

subprocess.Popen(
    ["python3", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"],
    cwd="/content/Top1AOG",
    env=env,
    stdout=open("/tmp/uvicorn.log", "w"),
    stderr=subprocess.STDOUT,
)
subprocess.Popen(
    ["/usr/local/bin/cloudflared", "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:8000"],
    stdout=open("/tmp/cf.log", "w"),
    stderr=subprocess.STDOUT,
)

time.sleep(5)
!curl -s http://127.0.0.1:8000/health && echo ""
for _ in range(25):
    time.sleep(1)
    txt = open("/tmp/cf.log", errors="ignore").read()
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
    if m:
        print("LINK LIVE:", m.group(0))
        break
```

---

## 3. Hướng dẫn chạy trên Modal.com (GPU T4) & Chạy Local

### 3.1. Deploy lên Modal.com (Link HTTPS cố định, tự ngủ khi rảnh)
1. Trên [modal.com](https://modal.com) → **Settings → Billing → Spend limit** đặt mức giới hạn chi tiêu vượt gói miễn phí ở `$0` hoặc `$1` (không dùng UptimeRobot ping `/health`).
2. Cài CLI, xác thực và deploy:
   ```bash
   pip install modal
   python -m modal setup
   modal deploy modal_app.py
   ```
3. Kiểm tra sức khỏe dịch vụ:
   ```bash
   curl https://<workspace>--voice-shopping.modal.run/health
   ```
4. Tắt hẳn khi không sử dụng (`modal app stop voice-shopping-agent`) hoặc để trạng thái Deployed để tự ngủ về `0` container (`$0/giờ`) sau 10 phút rảnh (`min_containers=0`, `scaledown_window=600`).

### 3.2. Chạy cục bộ (Local) & Bộ kiểm thử tự động (`35/35` pytest PASS)
```bash
pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```
Chạy toàn bộ 35 bài kiểm thử tích hợp (Store API + Agent Harness + REST Adapter):
```bash
python -m pytest store_backend/test_store_api.py ai_service/harness/test_harness.py ai_service/harness/test_rest_integration.py -q
```

---

## 4. Công nghệ sử dụng, Tài sản có sẵn, Thư viện mã nguồn mở & Công cụ AI

### 4.1. Kiến trúc & Công nghệ chính
* **Backend & Store:** FastAPI, Uvicorn, SQLite (chế độ WAL + FTS5 BM25), RapidFuzz, Pydantic v2 (`strict=True`).
* **Frontend:** HTML5 / Vanilla ES Modules SPA, Tailwind CSS (CDN), Lucide Icons (CDN), Web Audio API (`OfflineAudioContext` sinc resampler + bộ lọc thông cao 85 Hz xuất WAV PCM 16kHz không nén).
* **Voice AI & Agent Harness:** `faster-whisper` (CTranslate2), Silero VAD (ONNX), `normalizer.py` (YAML), bộ khóa ngữ âm 3 tầng (`search_engine.py`), `edge-tts` / Google Vietnamese TTS có disk cache, vòng lặp Agent Harness (`loop.py`, `validator.py`, `guardrail.py`, `state_manager.py`) với Secure Handoff PIN (`123456`).
* **Hạ tầng triển khai:** Ollama (phục vụ GGUF trên GPU), Modal.com Serverless GPU T4 (`modal_app.py`), Docker (`Dockerfile`), Google Colab GPU T4 + Cloudflare Tunnel.

### 4.2. Tài sản có sẵn & Nguồn dữ liệu (Pre-existing Assets)
* **Mô hình nền tảng mã nguồn mở:**
  * `Qwen/Qwen2.5-3B-Instruct` (Apache-2.0) — mô hình nền được nhóm fine-tune QLoRA 4-bit và lượng tử hóa sang GGUF `Q4_K_M` (`manhha2502/voice-shopping-qwen-3b-gguf`).
  * `vinai/PhoWhisper-small` (BSD-3-Clause) — mô hình nhận diện giọng nói tiếng Việt của VinAI Research, được chuyển đổi sang định dạng CTranslate2 (`float16`/`int8`).
  * `openai/whisper` / `Systran/faster-whisper-large-v3-turbo` (MIT) — tùy chọn ASR dự phòng đa ngữ.
* **Dữ liệu kho sản phẩm giả lập (`store_backend/mock_store.db`):**
  * 1.675 sản phẩm gốc (tên, hãng, giá, ảnh thật) được thu thập từ Tiki Public API.
  * Các trường phân loại (`variants`: màu sắc, kích cỡ, dung lượng, switch), khu vực bán (`location`), 6 mã giảm giá (`vouchers`) và đánh giá dự phòng (`reviews`) được sinh bổ sung có kiểm soát theo `configs/seed_enrichment.yaml` phục vụ kiểm thử đầy đủ 6 công cụ.

### 4.3. Danh sách Thư viện Mã nguồn mở (Open-Source Libraries)
* **Web & Validation:** FastAPI (MIT), Uvicorn (BSD-3-Clause), Starlette (BSD-3-Clause), Pydantic v2 (MIT), HTTPX (BSD-3-Clause), Requests (Apache-2.0), PyYAML (MIT), Jinja2 (BSD-3-Clause), python-dotenv (BSD-3-Clause), python-multipart (Apache-2.0).
* **AI, Audio & Search:** `faster-whisper` (MIT), `ctranslate2` (MIT), Hugging Face `transformers` & `huggingface_hub` (Apache-2.0), PyTorch (BSD-3-Clause), Unsloth / PEFT / TRL (Apache-2.0, dùng trong notebook huấn luyện QLoRA), Ollama (MIT), `rapidfuzz` (MIT), `numpy` (BSD-3-Clause), `soundfile` (BSD-3-Clause), `imageio-ffmpeg` (BSD-2-Clause), `edge-tts` (LGPL-3.0), `jiwer` (Apache-2.0), `pytest` (MIT).
* **Frontend Assets:** Tailwind CSS (MIT), Lucide Icons (ISC).

### 4.4. Công cụ AI hỗ trợ phát triển (AI Coding Tools)
* Trong quá trình phát triển, kiểm thử và tinh chỉnh mã nguồn/tài liệu, nhóm có sử dụng trợ lý lập trình AI (**Antigravity / Gemini**, **Cursor / Codex**) hỗ trợ rà soát lỗi, viết kịch bản kiểm thử hồi quy và tối ưu quy trình triển khai; toàn bộ kiến trúc, huấn luyện mô hình Qwen 3B, thiết kế Guardrail/Harness và nghiệm thu thực nghiệm đều do nhóm trực tiếp xây dựng và kiểm chứng.

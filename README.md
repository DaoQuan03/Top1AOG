# Voice Shopping Agent (Agent Harness) — Hướng dẫn Chạy Thử trên Colab & Modal (GPU T4)

Trợ lý mua sắm điều khiển bằng giọng nói tiếng Việt theo kiến trúc **Agent Harness khép kín**:
* **ASR:** `vinai/PhoWhisper-small` (CTranslate2 `float16` trên GPU T4, `~120–260 ms`) + tiền xử lý âm thanh (`OfflineAudioContext` sinc resampler, bộ lọc 85 Hz, chuẩn hóa active-speech RMS) + chuẩn hóa tiếng lóng & ngữ âm 3 tầng phủ đủ 12 thương hiệu (`configs/slang_mapping.yaml` + `store_backend/search_engine.py`).
* **LLM:** `Qwen2.5-3B-Instruct` fine-tuned (`manhha2502/voice-shopping-qwen-3b-gguf`, GGUF `Q4_K_M`) chạy qua **Ollama** trên GPU T4 (`temperature=0`, `num_ctx=4096`).
* **Agent Harness:** Vòng lặp đa lượt (`max_steps=3`, `max_clarifications=3`), `Validator` Pydantic v2, `Guardrail` phân 3 mức rủi ro (0/1/2), tự sửa lỗi hãng (`SELF_CORRECTION`), hỏi lại biến thể thiếu (`CLARIFY`) và bàn giao xác nhận PIN bảo mật (`Secure Handoff`, mã PIN test: **`123456`**).
* **Mock Store & TTS:** 1.675 sản phẩm (`store_backend/mock_store.db`, SQLite FTS5 + RapidFuzz `< 30 ms`) + Edge-TTS (`vi-VN-HoaiMyNeural`, timeout 4 giây, có disk cache).

---

## PHẦN 1: HƯỚNG DẪN CHẠY THỬ TRÊN GOOGLE COLAB (GPU T4 — MIỄN PHÍ)

Trước khi chạy, mở một notebook Colab mới và chọn **Runtime → Change runtime type → T4 GPU**, sau đó chạy tuần tự **3 cell** dưới đây:

### Cell 1 — Cài công cụ, clone mã nguồn mới nhất & cài thư viện (~45 giây)
```python
import os
os.chdir("/content")

!apt-get -qq update && apt-get -qq install -y zstd psmisc
!curl -fsSL https://ollama.com/install.sh | sh
!curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared

!rm -rf /content/Top1AOG
!git clone https://github.com/DaoQuan03/Top1AOG.git /content/Top1AOG
os.chdir("/content/Top1AOG")
!git log -1 --oneline
!pip -q install -r requirements.txt nvidia-cublas-cu12 nvidia-cudnn-cu12 huggingface_hub
```

### Cell 2 — Nạp Qwen 3B vào Ollama (GPU) & convert PhoWhisper-small CT2 (`float16`) (~60 giây)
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
!curl -s http://127.0.0.1:11434/api/generate -d '{"model":"voice-shopping-qwen","prompt":"hi","stream":false}' > /dev/null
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
*(Xác nhận `!ollama ps` hiển thị `100% GPU` trước khi chạy Cell 3.)*

### Cell 3 — Khởi chạy `uvicorn` (bật Edge-TTS) & mở link HTTPS Cloudflare (~10 giây)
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
env["TTS_ENABLED"] = "1"  # Đổi sang "0" nếu muốn tắt giọng đọc Edge-TTS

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

### Reload nhanh khi có code mới trên GitHub (5 giây, giữ nguyên link Cloudflare)
```python
import os, subprocess, time, nvidia.cublas.lib, nvidia.cudnn.lib

os.chdir("/content/Top1AOG")
!git pull origin main
!git log -1 --oneline
!fuser -k 8000/tcp || true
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

subprocess.Popen(
    ["python3", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"],
    cwd="/content/Top1AOG",
    env=env,
    stdout=open("/tmp/uvicorn.log", "w"),
    stderr=subprocess.STDOUT,
)
time.sleep(4)
!curl -s http://127.0.0.1:8000/health && echo ""
```
> Khi không test Colab nữa, chọn **Runtime → Disconnect and delete runtime** để giải phóng GPU.

---

## PHẦN 2: HƯỚNG DẪN DEPLOY & CHẠY THỬ TRÊN MODAL.COM (GPU T4 — LINK HTTPS CỐ ĐỊNH)

Dự án đã chuẩn bị sẵn [`modal_app.py`](modal_app.py) và [`.modalignore`](.modalignore):
* Đóng gói sẵn **Ollama + Qwen 3B GGUF + PhoWhisper-small CT2 (`float16`) + CUDA `ldconfig`** ngay trong container image.
* Cấu hình tiết kiệm credit: `gpu="T4"`, `min_containers=0` (tự ngủ về `$0/giờ` khi rảnh), `max_containers=1` (bảo vệ phiên SQLite), `scaledown_window=600` (giữ ấm 10 phút sau lượt cuối).

### Bước 1 — Khóa giới hạn chi tiêu trên Dashboard Modal
1. Đăng nhập [modal.com](https://modal.com) (tài khoản Starter có `$30` credit miễn phí/tháng).
2. Vào **Settings → Billing → Spend limit / Usage limits** → đặt mức chi tiêu vượt gói ở `$0` hoặc `$1`.
3. **Tuyệt đối không** dùng UptimeRobot hoặc script ping `/health` liên tục (sẽ giữ GPU thức 24/7 và hết credit nhanh).

### Bước 2 — Clone repo, cài Modal CLI & xác thực tài khoản
Mở terminal (PowerShell / Bash) tại thư mục dự án:
```bash
git clone https://github.com/DaoQuan03/Top1AOG.git
cd Top1AOG
pip install modal
python -m modal setup
modal profile current
```
*(Trình duyệt sẽ mở trang xác nhận token — bấm **Accept / Authorize**. Token lưu cục bộ tại `~/.modal.toml`, **không** nằm trong repo Git.)*

### Bước 3 — Build & Deploy lên GPU T4
```bash
modal deploy modal_app.py
```
* Lần đầu mất khoảng **5–8 phút** để Modal build image và nạp sẵn 2 model trên mạng cloud; các lần deploy lại sau khi sửa code chỉ mất **~10–20 giây**.
* Deploy xong, terminal sẽ in đường dẫn HTTPS cố định dạng:
  `https://<workspace-cua-ban>--voice-shopping.modal.run`
* Kiểm tra tình trạng dịch vụ:
  ```bash
  curl https://<workspace-cua-ban>--voice-shopping.modal.run/health
  ```
  Trả về `{"status":"ok","products":1675,"vouchers":6,"asr_ready":true}` là sẵn sàng.
* *Lưu ý Cold Start:* Khi container đang ngủ (`0` container), lượt truy cập đầu tiên mất ~20–35 giây để đánh thức GPU T4 và nạp model; các lượt tương tác tiếp theo trong vòng 10 phút phản hồi nhanh bình thường.

### Bước 4 — Tắt / Bật lại server Modal để tiết kiệm credit
* **Tắt hẳn ngay lập tức (0 container, $0 credit):**
  ```bash
  modal app stop voice-shopping-agent
  modal app list
  ```
* **Bật lại bất cứ lúc nào (giữ nguyên URL cũ, mất ~10–15 giây dùng cache):**
  ```bash
  modal deploy modal_app.py
  ```
* **Để tự ngủ (khi bàn giao link cho BGK):** Chỉ cần để trạng thái *Deployed* và đóng tab trình duyệt; sau **10 phút** không có request, Modal tự hạ về `0` container (`$0/giờ`) và tự thức khi có người mở link.

---

## PHẦN 3: KỊCH BẢN CHẠY THỬ CHO NGƯỜI A

1. **Test 4 nút giọng mẫu `.wav` (không cần micro):** Bấm lần lượt 4 nút trên giao diện để kiểm tra tìm kiếm tiếng lóng, tự sửa lỗi hãng (`SELF_CORRECTION`), hỏi lại biến thể thiếu (`CLARIFY`) và chốt đơn PIN.
2. **Test Micro trực tiếp trên HTTPS:**
   * Nói câu tìm theo hãng: *"Tìm cho tớ các sản phẩm của hãng Sony / Logitech / Apple / Uniqlo..."*
   * Nói câu ngoài kho (Out-of-Catalog): *"Tìm laptop Dell"* hoặc *"Mua tủ lạnh Samsung"* → phải trả **`0` sản phẩm** trung thực.
3. **Test Secure Handoff PIN:** Thêm 1 sản phẩm (đủ màu/size) vào giỏ → nói *"Thanh toán toàn bộ giỏ hàng bằng ShopeePay giao nhanh về nhà riêng"* → kiểm tra Modal nhập PIN bật lên → nhập **`123456`** → kiểm tra đơn mới và tồn kho SQLite giảm đúng số lượng.
4. **Chạy bộ kiểm thử hồi quy cục bộ (`35/35` pytest PASS):**
   ```bash
   pip install -r requirements.txt
   python -m pytest store_backend/test_store_api.py ai_service/harness/test_harness.py ai_service/harness/test_rest_integration.py -q
   ```

---

## PHẦN 4: QUY TẮC BẢO MẬT KHI PUSH GIT

Tuyệt đối **không commit/push** các tệp chứa bí mật, token hoặc dữ liệu cục bộ nặng (đã được chặn sẵn trong [`.gitignore`](.gitignore) và [`.modalignore`](.modalignore)):
* `.env`, `.env.*`, `.modal.toml` (token Modal / API key)
* `models/` (trọng số model cục bộ ~250 MB)
* `data/live_test_trace.jsonl`, `data/asr_eval/*.wav`, `*.m4a`, `*.zip`, `.cache/`

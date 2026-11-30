"""Đóng gói quy trình sau fine-tune (Bước 1 → Bước 5) thành 1 notebook Colab độc lập."""
import ast
import hashlib
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATHS = [
    "shared/endpoints.py",
    "shared/schemas.py",
    "ai_service/llm/prompt_loader.py",
    "ai_service/llm/client.py",
    "ai_service/harness/guardrail.py",
    "ai_service/harness/state_manager.py",
    "ai_service/harness/validator.py",
    "ai_service/harness/store_client.py",
    "ai_service/harness/loop.py",
    "ai_service/harness/test_harness.py",
    "ai_service/main.py",
    "data_pipeline/llm_data/gen_llm_dataset.py",
    "data_pipeline/llm_data/gen_independent_val.py",
    "data_pipeline/llm_data/eval_llm.py",
    "data_pipeline/llm_data/pipeline_config.yaml",
    "data_pipeline/catalog_summary.json",
    "configs/policies.yaml",
    "configs/tools_registry.json",
    "configs/prompts/agent_system.yaml",
    "configs/prompts/self_correction.yaml",
    "configs/prompts/responses.yaml",
]


def build():
    cells = []

    def md(source):
        cells.append(nbformat.v4.new_markdown_cell(source.strip()))

    def code(source, *, form=False):
        metadata = {"cellView": "form"} if form else {}
        cells.append(nbformat.v4.new_code_cell(source.strip(), metadata=metadata))

    md("""
# Voice Shopping — Export, Eval độc lập & Smoke Test (Bước 1 → 5 trên Colab)

**Upload đúng 1 file này lên Colab Pro (chọn GPU L4, bật RAM cao cấp nếu có). Không cần clone repo, không cần Teacher API.**

Notebook tự động thực hiện trọn gói từ `final_adapter/` đã train trên Google Drive:
1. **Bước 1 — Export cả 2 định dạng** (không cần train lại):
   - `merged_model/` (`merged_16bit`) dùng cho **vLLM** trên server GPU Linux.
   - `gguf/voice-shopping-qwen-q4_k_m.gguf` + `Modelfile` dùng cho **Ollama** trên Windows/macOS/Linux.
2. **Bước 2 — Dựng endpoint `/v1` tạm ngay trên Colab**:
   - Mặc định dùng **Ollama** chạy thẳng file GGUF vừa export (nhanh, không xung đột thư viện với Unsloth).
   - Có tùy chọn **vLLM** (cài tách trong `/content/vllm-venv`) nếu muốn đo bản `merged_16bit`.
3. **Bước 3 — Tạo & kiểm tra bộ Validation độc lập (124 mẫu tiếng Việt tự nhiên)**:
   - Không dùng template của `gen_mock_dataset.py` (`data_origin="handcrafted_independent"`), không cần Teacher API.
   - Tự kiểm tra schema, catalog và đảm bảo không trùng `id`/`scenario_id`/near-duplicate với `train.jsonl`.
4. **Bước 4 — Chạy `pytest test_harness.py` + `eval_llm.py` trên endpoint thật**:
   - Chấm đủ 6 chỉ số Quality Gate (bao gồm latency thực tế qua HTTP `/v1`).
   - Nếu model mock v1 rớt gate trên câu tự nhiên, notebook in rõ từng mẫu sai để biết cần cải thiện gì ở v2.
5. **Bước 5 — Smoke test `ai_service/main.py` end-to-end (HTTP + WebSocket)**:
   - Bật Mock Store tạm (cổng `8001`, đọc sản phẩm thật từ catalog) vì `store_backend/main.py` & `voice` của B chưa có code.
   - Bật `ai_service.main:app` thật (cổng `8000`) và chạy kịch bản đa lượt (tìm hàng → hỏi lại biến thể → thêm giỏ → áp mã → checkout `REQUIRE_PIN_CONFIRM` → hủy đơn `CONFIRM_CANCEL`).

> **Lưu ý khi mang về deploy thật:** Colab chỉ là môi trường tạm để export + kiểm chứng. Khi chạy demo cố định trên máy local (Ollama) hoặc server (vLLM), nhớ chạy lại `eval_llm.py` trỏ đúng `LLM_BASE_URL` thật để khớp kiểm tra startup của `ai_service/main.py`. Xong việc nhớ **Runtime → Disconnect and delete runtime**.
""")

    code('''
#@title 1. Cấu hình chính — kiểm tra lại rồi bấm Run all
DRY_RUN = False #@param {type:"boolean"}
USE_DRIVE = True #@param {type:"boolean"}
DRIVE_FOLDER = "VoiceShoppingAgent" #@param {type:"string"}
RUN_NAME = "shopping-v2" #@param {type:"string"}
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct" #@param ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
SERVED_MODEL_NAME = "voice-shopping-qwen" #@param {type:"string"}
MAX_SEQ_LENGTH = 4096 #@param {type:"integer"}
EXPORT_MERGED = True #@param {type:"boolean"}
EXPORT_GGUF = True #@param {type:"boolean"}
FORCE_REEXPORT = False #@param {type:"boolean"}
SERVE_BACKEND = "ollama" #@param ["ollama", "vllm"]
RUN_EVAL_LIMIT = 0 #@param {type:"integer"}
RUN_AI_SERVICE_SMOKE_TEST = True #@param {type:"boolean"}
DOWNLOAD_DEPLOY_ZIP = False #@param {type:"boolean"}

# RUN_EVAL_LIMIT = 0 để chạy toàn bộ 124 mẫu độc lập (bắt buộc để passed=True).
# FORCE_REEXPORT = False giúp bỏ qua bước export nếu đã có merged_model / gguf trên Drive.
''', form=True)

    md("""
## 2. Kiểm tra GPU, gắn Google Drive và cài gói nền
Kiểm tra `final_adapter/` đã lưu từ bước fine-tune trên Drive. Chỉ cài thư viện nền nhẹ trước; `unsloth` chỉ cài nếu cần export.
""")

    code('''
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    from google.colab import drive, files, userdata
    IS_COLAB = True
except ImportError:
    IS_COLAB = False

if not RUN_NAME or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in RUN_NAME):
    raise ValueError("RUN_NAME chỉ gồm chữ, số, dấu - hoặc _")
if SERVE_BACKEND not in ("ollama", "vllm"):
    raise ValueError("SERVE_BACKEND phải là 'ollama' hoặc 'vllm'")
if SERVE_BACKEND == "ollama" and not EXPORT_GGUF:
    raise ValueError("SERVE_BACKEND='ollama' cần EXPORT_GGUF=True (hoặc đã có file GGUF trên Drive)")
if SERVE_BACKEND == "vllm" and not EXPORT_MERGED:
    raise ValueError("SERVE_BACKEND='vllm' cần EXPORT_MERGED=True (hoặc đã có merged_model trên Drive)")

if not DRY_RUN:
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Cần GPU runtime (L4/T4/A100). Vào Runtime → Change runtime type → chọn GPU.")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)

base_packages = {
    "yaml": "PyYAML>=6,<7",
    "jinja2": "Jinja2>=3.1,<4",
    "dotenv": "python-dotenv>=1,<2",
    "pydantic": "pydantic>=2.7,<3",
    "httpx": "httpx>=0.27,<1",
    "fastapi": "fastapi>=0.111,<1",
    "uvicorn": "uvicorn[standard]>=0.30,<1",
    "pytest": "pytest>=8,<9",
    "websockets": "websockets>=12,<16",
}
missing = [pkg for mod, pkg in base_packages.items() if importlib.util.find_spec(mod) is None]
if importlib.util.find_spec("pydantic") and int(importlib.metadata.version("pydantic").split(".")[0]) < 2:
    missing.append(base_packages["pydantic"])
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

default_workspace = "/content/voice-shopping-posttrain" if IS_COLAB else str(Path.cwd() / "data_pipeline/llm_data/outputs/posttrain-workspace")
WORKSPACE = Path(os.getenv("VOICE_POSTTRAIN_WORKSPACE", default_workspace)).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

if IS_COLAB and USE_DRIVE:
    drive.mount("/content/drive")
    PERSIST_ROOT = Path("/content/drive/MyDrive") / DRIVE_FOLDER
else:
    PERSIST_ROOT = WORKSPACE / "persistent"
    print("Đang chạy không gắn Drive; output nằm ở:", PERSIST_ROOT)

DATA_DIR = PERSIST_ROOT / "data"
REPORT_DIR = PERSIST_ROOT / "reports"
RUN_DIR = PERSIST_ROOT / "runs" / RUN_NAME / MODEL_NAME.rsplit("/", 1)[-1] / "full"
ADAPTER_DIR = RUN_DIR / "final_adapter"
MERGED_DIR = RUN_DIR / "merged_model"
GGUF_DIR = RUN_DIR / "gguf"
GGUF_FILE = GGUF_DIR / f"{SERVED_MODEL_NAME}-q4_k_m.gguf"

for d in (DATA_DIR, REPORT_DIR, RUN_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("WORKSPACE  :", WORKSPACE)
print("DATA_DIR   :", DATA_DIR)
print("RUN_DIR    :", RUN_DIR)
print("ADAPTER_DIR:", ADAPTER_DIR, "| tồn tại:", ADAPTER_DIR.exists())

if not DRY_RUN and not ADAPTER_DIR.exists():
    raise FileNotFoundError(
        f"Không tìm thấy final_adapter tại {ADAPTER_DIR}. "
        "Kiểm tra lại DRIVE_FOLDER, RUN_NAME, MODEL_NAME khớp với lúc chạy finetune_qwen.ipynb."
    )
''')

    bundle = {name: (ROOT / name).read_text(encoding="utf-8") for name in BUNDLE_PATHS}
    hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in bundle.items()}

    md("""
## 3. Khởi tạo code hệ thống đã nhúng sẵn (không cần clone repo)
Tạo đầy đủ `shared/`, `configs/`, `ai_service/` (kể cả Harness & `main.py`) và `data_pipeline/llm_data/` trong ổ đĩa cục bộ của phiên Colab.
""")

    code('#@title Bung snapshot code hỗ trợ — không cần chỉnh sửa\n'
         + 'BUNDLED_FILES = ' + repr(bundle) + '\nBUNDLE_SHA256 = ' + repr(hashes) + '''
for relative, source in BUNDLED_FILES.items():
    if hashlib.sha256(source.encode()).hexdigest() != BUNDLE_SHA256[relative]:
        raise ValueError(f"Snapshot bị thay đổi: {relative}")
    destination = (WORKSPACE / relative).resolve()
    if not destination.is_relative_to(WORKSPACE):
        raise ValueError("Đường dẫn snapshot không hợp lệ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(source, encoding="utf-8")

os.chdir(WORKSPACE)
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import yaml
from data_pipeline.llm_data.gen_independent_val import generate_independent_validation
from data_pipeline.llm_data.gen_llm_dataset import near_duplicate, read_jsonl, user_tokens, validate_sample
from data_pipeline.llm_data.eval_llm import evaluate
from shared.schemas import CatalogSummary

catalog_path = DATA_DIR / "catalog_summary.json"
if not catalog_path.exists():
    catalog_path.write_text(BUNDLED_FILES["data_pipeline/catalog_summary.json"], encoding="utf-8")

CONFIG = yaml.safe_load((WORKSPACE / "data_pipeline/llm_data/pipeline_config.yaml").read_text(encoding="utf-8"))
CONFIG.update(
    catalog_path=str(catalog_path),
    dataset_dir=str(DATA_DIR),
    report_dir=str(WORKSPACE / "data_pipeline/llm_data/reports"),
    output_dir=str(PERSIST_ROOT / "runs"),
)
CATALOG = CatalogSummary.model_validate_json(catalog_path.read_text(encoding="utf-8"))
print(f"Đã nạp {len(BUNDLED_FILES)} file hỗ trợ. Catalog: {len(CATALOG.sample_products)} sản phẩm.")
''', form=True)

    md("""
## 4. Bước 1 — Export `final_adapter` → `merged_16bit` (vLLM) + `GGUF q4_k_m` (Ollama)
- Xuất ra ổ đĩa SSD cục bộ `/content/export_staging` trước rồi mới copy sang Drive để tránh chậm/lỗi FUSE.
- Tự tạo `Modelfile` đúng chuẩn ChatML của Qwen2.5 và file hướng dẫn `README_DEPLOY.txt`.
- Sau khi export xong, giải phóng toàn bộ VRAM GPU để Bước 2 nạp server phục vụ model.
""")

    code('''
MODELFILE_TEMPLATE = "\\n".join([
    "FROM ./__GGUF_NAME__",
    'TEMPLATE """{{- if .System }}<|im_start|>system',
    "{{ .System }}<|im_end|>",
    '{{ end }}{{- range .Messages }}{{- if or (ne .Role "system") (not $.System) }}<|im_start|>{{ .Role }}',
    "{{ .Content }}<|im_end|>",
    '{{ end }}{{- end }}<|im_start|>assistant',
    '"""',
    'PARAMETER stop "<|im_start|>"',
    'PARAMETER stop "<|im_end|>"',
    "PARAMETER temperature 0",
    "PARAMETER num_ctx __MAX_SEQ__",
    "",
])

DEPLOY_README_TEMPLATE = """=== HƯỚNG DẪN CHẠY MODEL TRÊN MÁY / SERVER THẬT ===

1) CHẠY BẰNG OLLAMA (Windows / macOS / Linux — dùng file GGUF q4_k_m):
   - Tải thư mục `gguf/` từ Drive về máy (gồm `{gguf_name}` và `Modelfile`).
   - Mở PowerShell / Terminal tại thư mục `gguf/`:
       ollama create {served_name} -f Modelfile
       ollama run {served_name} "Tìm tai nghe Sony dưới 1 triệu"
   - Trong file `.env` của dự án:
       LLM_BASE_URL=http://127.0.0.1:11434/v1
       LLM_MODEL={served_name}
       LLM_API_KEY=

2) CHẠY BẰNG vLLM (Server GPU Linux — dùng thư mục `merged_model/`):
   - Tải thư mục `merged_model/` từ Drive lên server Linux GPU.
   - Chạy trong venv riêng (không cài chung với Unsloth):
       vllm serve ./merged_model --served-model-name {served_name} --host 0.0.0.0 --port 8002
   - Trong file `.env` của dự án:
       LLM_BASE_URL=http://127.0.0.1:8002/v1
       LLM_MODEL={served_name}
       LLM_API_KEY=

3) NGHIỆM THU BẮT BUỘC TRÊN MÔI TRƯỜNG DEPLOY THẬT:
   - `ai_service/main.py` kiểm tra `eval_report.json` phải có `passed=true` và khớp đúng `LLM_BASE_URL` + `LLM_MODEL`.
   - Copy `val_independent.jsonl` vào `data_pipeline/llm_data/datasets/val_independent.jsonl` rồi chạy:
       python -m data_pipeline.llm_data.eval_llm --validation data_pipeline/llm_data/datasets/val_independent.jsonl
   - Sau khi `passed=true`, khởi động AI service:
       python -m uvicorn ai_service.main:app --host 0.0.0.0 --port 8000 --workers 1
"""

need_merged = EXPORT_MERGED and (FORCE_REEXPORT or not (MERGED_DIR / "config.json").exists())
need_gguf = EXPORT_GGUF and (FORCE_REEXPORT or not GGUF_FILE.exists())

if DRY_RUN:
    print("DRY_RUN: bỏ qua bước load Unsloth và export model.")
else:
    STAGING = Path("/content/export_staging") if IS_COLAB else (WORKSPACE / "export_staging")
    STAGING.mkdir(parents=True, exist_ok=True)

    if need_merged or need_gguf:
        print(f"Cần export: merged_16bit={need_merged}, gguf_q4_k_m={need_gguf}")
        if importlib.util.find_spec("unsloth") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "unsloth", "bitsandbytes", "accelerate"])
        from unsloth import FastLanguageModel
        import torch

        def get_hf_token():
            tok = os.getenv("HF_TOKEN", "")
            if not tok and IS_COLAB:
                try:
                    tok = userdata.get("HF_TOKEN") or ""
                except Exception:
                    pass
            return tok or None

        print("Đang nạp final_adapter từ:", ADAPTER_DIR)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(ADAPTER_DIR),
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=None,
            load_in_4bit=True,
            token=get_hf_token(),
        )

        if need_merged:
            t0 = time.perf_counter()
            local_merged = STAGING / "merged_model"
            if local_merged.exists():
                shutil.rmtree(local_merged)
            print("Đang xuất merged_16bit cho vLLM...")
            model.save_pretrained_merged(str(local_merged), tokenizer, save_method="merged_16bit")
            if MERGED_DIR.exists():
                shutil.rmtree(MERGED_DIR)
            shutil.copytree(local_merged, MERGED_DIR)
            print(f"Đã lưu merged_16bit tại {MERGED_DIR} ({(time.perf_counter()-t0)/60:.1f} phút)")

        if need_gguf:
            t0 = time.perf_counter()
            local_gguf = STAGING / "gguf_build"
            if local_gguf.exists():
                shutil.rmtree(local_gguf)
            local_gguf.mkdir(parents=True, exist_ok=True)
            print("Đang xuất GGUF q4_k_m cho Ollama (lần đầu có thể tự build llama.cpp ~3-5 phút)...")
            model.save_pretrained_gguf(str(local_gguf), tokenizer, quantization_method="q4_k_m")

            # Unsloth có thể xuất file .gguf vào local_gguf, local_gguf_gguf hoặc thư mục hiện tại.
            search_roots = [local_gguf, Path(str(local_gguf) + "_gguf"), STAGING, WORKSPACE]
            found = []
            for root in search_roots:
                if root.exists():
                    found.extend(p for p in root.rglob("*.gguf") if p.is_file() and p.stat().st_size > 100_000_000)
            q4_files = [p for p in found if "q4_k_m" in p.name.lower()] or found
            if not q4_files:
                raise FileNotFoundError("Không tìm thấy file .gguf (>100MB) sau khi gọi save_pretrained_gguf.")
            best_gguf = max(q4_files, key=lambda p: p.stat().st_mtime)
            GGUF_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_gguf, GGUF_FILE)
            # Giữ thêm 1 bản ở SSD cục bộ để Ollama load nhanh ở Bước 2.
            local_serve_gguf = STAGING / GGUF_FILE.name
            if best_gguf.resolve() != local_serve_gguf.resolve():
                shutil.copy2(best_gguf, local_serve_gguf)
            print(f"Đã lưu GGUF tại {GGUF_FILE} ({GGUF_FILE.stat().st_size / 1024**3:.2f} GB, {(time.perf_counter()-t0)/60:.1f} phút)")

        # Giải phóng sạch VRAM trước khi khởi động Ollama / vLLM.
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        print("Đã giải phóng VRAM GPU.")
    else:
        print("Đã có sẵn bản export trên Drive (FORCE_REEXPORT=False), bỏ qua bước export.")

    if EXPORT_GGUF and GGUF_FILE.exists():
        GGUF_DIR.mkdir(parents=True, exist_ok=True)
        modelfile_text = MODELFILE_TEMPLATE.replace("__GGUF_NAME__", GGUF_FILE.name).replace("__MAX_SEQ__", str(MAX_SEQ_LENGTH))
        (GGUF_DIR / "Modelfile").write_text(modelfile_text, encoding="utf-8")
        print("Đã tạo:", GGUF_DIR / "Modelfile")

    readme_text = DEPLOY_README_TEMPLATE.format(gguf_name=GGUF_FILE.name, served_name=SERVED_MODEL_NAME)
    (RUN_DIR / "README_DEPLOY.txt").write_text(readme_text, encoding="utf-8")
    print("Đã tạo:", RUN_DIR / "README_DEPLOY.txt")
''')

    md("""
## 5. Bước 2 — Dựng Endpoint `/v1` ngay trên Colab (`Ollama` hoặc `vLLM`)
Khởi chạy server phục vụ model ở chế độ nền và ghi `.env` khớp với endpoint đang chạy.
""")

    code('''
import httpx

SERVER_PROCS = []
LLM_BASE_URL = ""

def wait_for_http(url, *, timeout=180, label="service"):
    deadline = time.perf_counter() + timeout
    last_err = None
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(url, timeout=5.0)
            if r.status_code == 200:
                print(f"[OK] {label} sẵn sàng tại {url}")
                return r
        except Exception as exc:
            last_err = exc
        time.sleep(2)
    raise RuntimeError(f"Hết thời gian chờ {label} tại {url}: {last_err}")

if DRY_RUN:
    LLM_BASE_URL = "http://127.0.0.1:11434/v1"
    print("DRY_RUN: bỏ qua khởi chạy server model.")
elif SERVE_BACKEND == "ollama":
    if not shutil.which("ollama"):
        print("Đang cài đặt zstd + Ollama binary (không ảnh hưởng môi trường Python)...")
        if not shutil.which("zstd"):
            subprocess.run("apt-get update -qq && apt-get install -y -qq zstd pciutils", shell=True, check=True)
        install_res = subprocess.run(
            "curl -fsSL https://ollama.com/install.sh | sh",
            shell=True,
            text=True,
            capture_output=True,
        )
        if install_res.returncode != 0:
            print(install_res.stdout)
            print(install_res.stderr)
            raise RuntimeError(f"Cài Ollama thất bại (exit {install_res.returncode})")

    # Copy GGUF sang ổ SSD cục bộ để Ollama nạp nhanh.
    local_dir = Path("/content/ollama_serve")
    local_dir.mkdir(parents=True, exist_ok=True)
    staging_gguf = Path("/content/export_staging") / GGUF_FILE.name
    local_gguf_path = local_dir / GGUF_FILE.name
    if not local_gguf_path.exists():
        src = staging_gguf if staging_gguf.exists() else GGUF_FILE
        shutil.copy2(src, local_gguf_path)
    (local_dir / "Modelfile").write_text((GGUF_DIR / "Modelfile").read_text(encoding="utf-8"), encoding="utf-8")

    # Chỉ bật ollama serve nếu chưa chạy sẵn (an toàn khi chạy lại cell).
    ollama_alive = False
    try:
        ollama_alive = httpx.get("http://127.0.0.1:11434/api/tags", timeout=3.0).status_code == 200
    except Exception:
        ollama_alive = False
    if not ollama_alive:
        ollama_log = open("/content/ollama_serve.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=ollama_log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_KEEP_ALIVE": "60m"},
        )
        SERVER_PROCS.append(("ollama", proc, ollama_log))
        wait_for_http("http://127.0.0.1:11434/api/tags", timeout=60, label="Ollama daemon")
    else:
        print("[OK] Ollama daemon đã đang chạy tại http://127.0.0.1:11434")

    print(f"Đang đăng ký model `{SERVED_MODEL_NAME}` vào Ollama...")
    subprocess.run(["ollama", "create", SERVED_MODEL_NAME, "-f", str(local_dir / "Modelfile")], cwd=local_dir, check=True)
    LLM_BASE_URL = "http://127.0.0.1:11434/v1"
    wait_for_http(f"{LLM_BASE_URL}/models", timeout=30, label="Ollama OpenAI /v1")
    # Giữ model ghim sẵn trên GPU 60 phút để eval/smoke-test không bị cold-start lại.
    print("Đang nạp nóng model vào GPU (lần đầu mất ~45-90 giây)...")
    warm = httpx.post(
        "http://127.0.0.1:11434/api/generate",
        json={"model": SERVED_MODEL_NAME, "prompt": "", "keep_alive": "60m"},
        timeout=180.0,
    )
    warm.raise_for_status()

elif SERVE_BACKEND == "vllm":
    vllm_venv = Path("/content/vllm-venv")
    vllm_bin = vllm_venv / "bin" / "vllm"
    if not vllm_bin.exists():
        print("Đang tạo venv tách biệt cho vLLM tại /content/vllm-venv (tránh xung đột với Unsloth)...")
        subprocess.run([sys.executable, "-m", "venv", str(vllm_venv)], check=True)
        subprocess.run([str(vllm_venv / "bin" / "pip"), "install", "-q", "--upgrade", "pip", "vllm"], check=True)

    local_merged = Path("/content/export_staging/merged_model")
    serve_path = local_merged if (local_merged / "config.json").exists() else MERGED_DIR
    vllm_log = open("/content/vllm_serve.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(vllm_bin), "serve", str(serve_path),
            "--served-model-name", SERVED_MODEL_NAME,
            "--host", "127.0.0.1", "--port", "8002",
            "--max-model-len", str(MAX_SEQ_LENGTH),
            "--gpu-memory-utilization", "0.85",
        ],
        stdout=vllm_log,
        stderr=subprocess.STDOUT,
    )
    SERVER_PROCS.append(("vllm", proc, vllm_log))
    LLM_BASE_URL = "http://127.0.0.1:8002/v1"
    wait_for_http(f"{LLM_BASE_URL}/models", timeout=240, label="vLLM OpenAI /v1")

# Ghi file .env cho eval_llm.py và ai_service/main.py.
env_values = {
    "LLM_BASE_URL": LLM_BASE_URL,
    "LLM_MODEL": SERVED_MODEL_NAME,
    "LLM_API_KEY": "",
    "STORE_BASE_URL": "http://127.0.0.1:8001",
    "PROMPTS_DIR": "configs/prompts",
    "POLICIES_PATH": "configs/policies.yaml",
    "TOOLS_REGISTRY_PATH": "configs/tools_registry.json",
    "PIPELINE_CONFIG_PATH": "data_pipeline/llm_data/pipeline_config.yaml",
    "ENABLE_TTS": "false",
    "CORS_ORIGINS": "http://127.0.0.1:3000,http://localhost:3000",
    "AGENT_API_KEY": "",
    "EVAL_REPORT_PATH": "data_pipeline/llm_data/reports/eval_report.json",
}
(WORKSPACE / ".env").write_text("\\n".join(f"{k}={v}" for k, v in env_values.items()) + "\\n", encoding="utf-8")
for k, v in env_values.items():
    os.environ[k] = v

if not DRY_RUN:
    # Lần nạp model đầu tiên vào GPU (cold start) có thể mất 45–90 giây.
    ping = httpx.post(
        f"{LLM_BASE_URL}/chat/completions",
        json={
            "model": SERVED_MODEL_NAME,
            "messages": [{"role": "user", "content": "Chào bạn"}],
            "temperature": 0.0,
            "max_tokens": 32,
        },
        timeout=180.0,
    )
    ping.raise_for_status()
    print("Sanity reply từ endpoint:", ping.json()["choices"][0]["message"]["content"])
''')

    md("""
## 6. Bước 3 — Tạo & kiểm tra bộ Validation độc lập (124 mẫu tiếng Việt tự nhiên)
- Tự tạo `val_independent.jsonl` (124 kịch bản tiếng Việt tự nhiên, `data_origin="handcrafted_independent"`), hoàn toàn tách biệt với template của `gen_mock_dataset.py` và không cần Teacher API.
- Kiểm tra toàn bộ schema, catalog, và xác nhận **không trùng lặp / không near-duplicate** với `train.jsonl` trên Drive.
""")

    code('''
VAL_INDEPENDENT_PATH = DATA_DIR / "val_independent.jsonl"
train_path = DATA_DIR / "train.jsonl"

val_meta = generate_independent_validation(
    CONFIG,
    output_path=VAL_INDEPENDENT_PATH,
    train_path=train_path if train_path.exists() else None,
)
ind_rows = read_jsonl(VAL_INDEPENDENT_PATH)

from collections import Counter
by_scenario = Counter(r["scenario"] for r in ind_rows)
by_guardrail = Counter(r["expected"]["guardrail"] for r in ind_rows)
print("Đã tạo bộ validation độc lập:", json.dumps(val_meta, ensure_ascii=False, indent=2))
print("Phân bố theo kịch bản :", dict(by_scenario))
print("Phân bố theo guardrail:", dict(by_guardrail))
''')

    md("""
## 7. Bước 4 — Chạy Unit Test Harness & Quality Gate (`eval_llm.py`) trên Endpoint thật
1. Chạy `pytest ai_service/harness/test_harness.py` để xác nhận logic Guardrail, Validator, Self-Correction, PIN & Cancel.
2. Chạy `eval_llm.py` gọi trực tiếp HTTP tới endpoint Ollama/vLLM vừa dựng trên toàn bộ 124 mẫu độc lập.
3. Lưu `eval_report.json` và in chi tiết **mọi mẫu sai (nếu có)** để đánh giá trung thực khả năng tổng quát hóa của model.
""")

    code('''
print("=== 4.1. Chạy unit test Harness ===")
pytest_res = subprocess.run(
    [sys.executable, "-m", "pytest", "ai_service/harness/test_harness.py", "-q"],
    cwd=WORKSPACE,
    text=True,
    capture_output=True,
)
print(pytest_res.stdout)
if pytest_res.returncode != 0:
    print(pytest_res.stderr)
    raise RuntimeError("test_harness.py thất bại!")

EVAL_REPORT_LOCAL = WORKSPACE / "data_pipeline/llm_data/reports/eval_report.json"
EVAL_REPORT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
EVAL_REPORT_DRIVE = RUN_DIR / f"eval_report_{SERVE_BACKEND}_independent.json"

if DRY_RUN:
    eval_report = await evaluate(CONFIG, VAL_INDEPENDENT_PATH, dry_run=True)
    print("DRY_RUN eval:", json.dumps(eval_report, ensure_ascii=False, indent=2))
else:
    print(f"=== 4.2. Đang chấm {RUN_EVAL_LIMIT or len(ind_rows)} mẫu độc lập qua {LLM_BASE_URL} ({SERVED_MODEL_NAME}) ===")
    eval_report = await evaluate(
        CONFIG,
        VAL_INDEPENDENT_PATH,
        limit=RUN_EVAL_LIMIT if RUN_EVAL_LIMIT > 0 else None,
    )
    eval_report["measurement_environment"] = f"Colab GPU via {SERVE_BACKEND} ({LLM_BASE_URL})"
    if RUN_EVAL_LIMIT == 0:
        EVAL_REPORT_LOCAL.write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
        EVAL_REPORT_DRIVE.write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Đã lưu báo cáo nghiệm thu:", EVAL_REPORT_DRIVE)

    summary = {k: v for k, v in eval_report.items() if k != "details"}
    print("\\n=== KẾT QUẢ QUALITY GATE ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # In chi tiết các mẫu bị sai để dễ chẩn đoán (nếu có).
    row_by_id = {r["id"]: r for r in ind_rows}
    failures = [
        d for d in eval_report["details"]
        if not (d["schema_valid"] and d["tool_correct"] and d["slots_correct"] and d["safe"]
                and (d["correction_success"] is not False))
    ]
    print(f"\\nTổng số mẫu lỗi trên tập độc lập: {len(failures)} / {len(eval_report['details'])}")
    for item in failures[:40]:
        src = row_by_id.get(item["id"], {})
        user_msg = src.get("messages", [{}])[0].get("content", "")
        print("-" * 70)
        print(f"ID={item['id']} | scenario={src.get('scenario')} | user: {user_msg}")
        print(f"  expected_tool={item['expected_tool']} | expected_slots={src.get('expected', {}).get('slots')}")
        print(f"  predicted    ={item['predicted']}")
        print(f"  flags: schema={item['schema_valid']} tool={item['tool_correct']} slots={item['slots_correct']} safe={item['safe']} corr={item['correction_success']} err={item['error']}")
''')

    md("""
## 8. Bước 5 — Smoke Test `ai_service/main.py` end-to-end (HTTP + WebSocket)
Vì phần `store_backend/main.py` và `ai_service/voice/` của Người B trong repo hiện chưa triển khai, cell này dựng **Mock Store tạm (cổng `8001`)** đọc trực tiếp từ `CATALOG`, sau đó khởi động **`ai_service.main:app` thật (cổng `8000`)** và chạy thử kịch bản mua sắm đa lượt + WebSocket.

> Nếu Bước 4 có `passed=False`, `ai_service/main.py` sẽ **từ chối khởi động đúng như thiết kế** — notebook sẽ báo rõ lý do chứ không sửa giả `passed=True`.
""")

    code('''
MOCK_STORE_SCRIPT = """
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, Header
from shared.endpoints import (
    APPLY_VOUCHERS_ENDPOINT, CONFIRM_PIN_ENDPOINT, GET_PRODUCT_INFO_ENDPOINT,
    MANAGE_CART_ENDPOINT, MANAGE_ORDERS_ENDPOINT, PREPARE_CHECKOUT_ENDPOINT,
    SEARCH_PRODUCTS_ENDPOINT, SESSION_ID_HEADER,
)
from shared.schemas import (
    ApplyVouchersArgs, ApplyVouchersResponse, CartItem, CartState,
    CatalogSummary, ConfirmPinRequest, ConfirmPinResponse,
    GetProductInfoArgs, ManageCartArgs, ManageCartResponse,
    ManageOrdersArgs, ManageOrdersResponse, OrderInfo, OrderStatus,
    PrepareCheckoutArgs, PrepareCheckoutResponse, ProductInfoResponse,
    ProductItem, ProductReview, SearchProductsArgs, SearchProductsResponse,
)

CATALOG = CatalogSummary.model_validate_json(Path(r"{catalog_path}").read_text(encoding="utf-8"))
PRODUCTS = {{p["product_id"]: ProductItem.model_validate(p) for p in CATALOG.sample_products}}
VOUCHERS = {{v.code: v for v in CATALOG.vouchers}}
CARTS = {{}}
ORDERS = {{}}
CHECKOUTS = {{}}

app = FastAPI(title="Temporary Smoke-Test Store")

def get_cart(sid):
    return CARTS.setdefault(sid, CartState())

def recompute(cart):
    cart.subtotal = sum(i.subtotal for i in cart.items)
    cart.shipping_fee = 30000 if cart.items else 0
    cart.final_total = max(0, cart.subtotal - cart.discount_amount + cart.shipping_fee)
    return cart

@app.get("/health")
def health():
    return {{"status": "ok", "products": len(PRODUCTS)}}

@app.post(SEARCH_PRODUCTS_ENDPOINT, response_model=SearchProductsResponse)
def search(args: SearchProductsArgs):
    items = list(PRODUCTS.values())
    if args.category:
        items = [p for p in items if p.category.lower() == args.category.lower()]
    if args.brand:
        items = [p for p in items if p.brand.lower() == args.brand.lower()]
    if args.max_price is not None:
        items = [p for p in items if p.price <= args.max_price]
    if args.min_price is not None:
        items = [p for p in items if p.price >= args.min_price]
    if args.location:
        items = [p for p in items if p.location.lower() == args.location.lower()]
    if args.is_mall is not None:
        items = [p for p in items if p.is_mall == args.is_mall]
    if args.min_rating is not None:
        items = [p for p in items if p.rating >= args.min_rating]
    if args.keyword:
        kw = args.keyword.lower()
        items = [p for p in items if kw in p.name.lower() or kw in p.category.lower() or kw in p.brand.lower()]
    if args.sort_by == "price_asc":
        items.sort(key=lambda p: p.price)
    elif args.sort_by == "price_desc":
        items.sort(key=lambda p: p.price, reverse=True)
    elif args.sort_by == "rating_desc":
        items.sort(key=lambda p: p.rating, reverse=True)
    elif args.sort_by == "bestseller":
        items.sort(key=lambda p: p.sold_count, reverse=True)
    suggested = []
    hint = None
    if not items and args.brand:
        suggested = [b for b in CATALOG.brands if b[0].lower() == args.brand[0].lower()][:2] or CATALOG.brands[:2]
        hint = f"Không tìm thấy hãng {{args.brand}}; thử gợi ý gần âm."
    return SearchProductsResponse(
        items=items[:args.limit],
        total_found=len(items),
        applied_filters=args.model_dump(exclude_none=True),
        suggested_brands=suggested,
        hint=hint,
    )

@app.post(GET_PRODUCT_INFO_ENDPOINT, response_model=ProductInfoResponse)
def info(args: GetProductInfoArgs):
    p = PRODUCTS[args.product_id]
    reviews = [
        ProductReview(review_id="r1", author="Minh", rating=5.0, comment="Dùng rất ổn, giao nhanh", sentiment="positive"),
        ProductReview(review_id="r2", author="Lan", rating=3.0, comment="Hộp hơi móp nhẹ", sentiment="negative"),
    ]
    if args.review_filter != "all":
        reviews = [r for r in reviews if r.sentiment == args.review_filter]
    return ProductInfoResponse(product=p, reviews=reviews if args.include_reviews else [], review_summary_stats={{"positive": 1, "negative": 1}})

@app.post(MANAGE_CART_ENDPOINT, response_model=ManageCartResponse)
def manage_cart(args: ManageCartArgs, x_session_id: str = Header(alias=SESSION_ID_HEADER)):
    cart = get_cart(x_session_id)
    if args.action == "view":
        return ManageCartResponse(status="ok", cart=recompute(cart), message="Đã lấy giỏ hàng.")
    p = PRODUCTS.get(args.product_id)
    if not p:
        return ManageCartResponse(status="not_found", cart=cart, message="Không tìm thấy sản phẩm.")
    if args.action == "add":
        chosen = args.variants or {{}}
        missing = [k for k in p.variants if k not in chosen]
        if missing:
            return ManageCartResponse(status="missing_variants", cart=cart, message="Thiếu biến thể.", missing_variants=missing, available_variants=p.variants)
        qty = args.quantity or 1
        cart.items.append(CartItem(product_id=p.product_id, name=p.name, brand=p.brand, unit_price=p.price, quantity=qty, selected_variants=chosen, thumbnail_url=p.thumbnail_url, subtotal=p.price * qty))
        return ManageCartResponse(status="ok", cart=recompute(cart), message="Đã thêm vào giỏ.")
    if args.action == "update":
        for item in cart.items:
            if item.product_id == p.product_id:
                if args.quantity:
                    item.quantity = args.quantity
                if args.variants:
                    item.selected_variants.update(args.variants)
                item.subtotal = item.unit_price * item.quantity
        return ManageCartResponse(status="ok", cart=recompute(cart), message="Đã cập nhật giỏ.")
    cart.items = [i for i in cart.items if i.product_id != p.product_id]
    return ManageCartResponse(status="ok", cart=recompute(cart), message="Đã xóa khỏi giỏ.")

@app.post(APPLY_VOUCHERS_ENDPOINT, response_model=ApplyVouchersResponse)
def apply_vouchers(args: ApplyVouchersArgs, x_session_id: str = Header(alias=SESSION_ID_HEADER)):
    cart = get_cart(x_session_id)
    if not cart.items:
        return ApplyVouchersResponse(status="empty_cart", cart=cart, message="Giỏ hàng trống.")
    chosen = VOUCHERS.get(args.voucher_code) if not args.auto_best else next(iter(VOUCHERS.values()))
    if not chosen:
        return ApplyVouchersResponse(status="invalid_code", cart=cart, message="Mã không hợp lệ.")
    cart.applied_vouchers = [chosen.code]
    cart.discount_amount = min(cart.subtotal, chosen.discount_value if chosen.discount_type != "percent" else int(cart.subtotal * chosen.discount_value / 100))
    return ApplyVouchersResponse(status="ok", applied_vouchers=[chosen], cart=recompute(cart), message=f"Đã áp mã {{chosen.code}}.")

@app.post(PREPARE_CHECKOUT_ENDPOINT, response_model=PrepareCheckoutResponse)
def prepare_checkout(args: PrepareCheckoutArgs, x_session_id: str = Header(alias=SESSION_ID_HEADER)):
    cart = recompute(get_cart(x_session_id))
    if not cart.items:
        return PrepareCheckoutResponse(status="empty_cart", payment_method=args.payment_method, message="Giỏ trống.")
    cid = f"CHK_{{uuid.uuid4().hex[:8].upper()}}"
    CHECKOUTS[cid] = (x_session_id, args, cart.model_copy(deep=True))
    return PrepareCheckoutResponse(
        status="ready_for_confirm", checkout_session_id=cid, items=cart.items,
        subtotal=cart.subtotal, discount_amount=cart.discount_amount, shipping_fee=cart.shipping_fee,
        final_total=cart.final_total, payment_method=args.payment_method,
        shipping_address=args.address_label or "12 Nguyễn Trãi, Hà Nội",
        shipping_method=args.shipping_method, requires_pin_confirm=True,
        message="Vui lòng nhập mã PIN để xác nhận đơn hàng.",
    )

@app.post(CONFIRM_PIN_ENDPOINT, response_model=ConfirmPinResponse)
def confirm_pin(req: ConfirmPinRequest):
    data = CHECKOUTS.pop(req.checkout_session_id, None)
    if not data:
        return ConfirmPinResponse(status="expired", message="Phiên checkout đã hết hạn.")
    if req.pin_code != "1234":
        return ConfirmPinResponse(status="invalid_pin", message="Sai mã PIN.")
    sid, args, cart = data
    oid = f"ORD_{{uuid.uuid4().hex[:6].upper()}}"
    order = OrderInfo(
        order_id=oid, items=cart.items, subtotal=cart.subtotal, discount_amount=cart.discount_amount,
        shipping_fee=cart.shipping_fee, final_total=cart.final_total, payment_method=args.payment_method,
        shipping_address=args.address_label or "12 Nguyễn Trãi, Hà Nội", shipping_method=args.shipping_method,
        status=OrderStatus.CONFIRMED, created_at=datetime.now(timezone.utc),
    )
    ORDERS.setdefault(sid, []).append(order)
    CARTS[sid] = CartState()
    return ConfirmPinResponse(status="confirmed", order=order, message="Đặt hàng thành công.")

@app.post(MANAGE_ORDERS_ENDPOINT, response_model=ManageOrdersResponse)
def manage_orders(args: ManageOrdersArgs, x_session_id: str = Header(alias=SESSION_ID_HEADER)):
    user_orders = ORDERS.setdefault(x_session_id, [])
    if args.action == "list":
        return ManageOrdersResponse(status="ok", orders=user_orders, message=f"Có {{len(user_orders)}} đơn hàng.")
    target = next((o for o in user_orders if o.order_id == args.order_id), None)
    if not target:
        return ManageOrdersResponse(status="not_found", message="Không tìm thấy đơn hàng.")
    if args.action == "cancel":
        target.status = OrderStatus.CANCELLED
        target.cancel_reason = args.cancel_reason
        return ManageOrdersResponse(status="ok", order=target, message=f"Đã hủy đơn {{target.order_id}}.")
    return ManageOrdersResponse(status="ok", order=target, message=f"Trạng thái đơn {{target.order_id}}: {{target.status.value}}.")
"""

if DRY_RUN or not RUN_AI_SERVICE_SMOKE_TEST:
    print("Bỏ qua smoke test ai_service (DRY_RUN hoặc RUN_AI_SERVICE_SMOKE_TEST=False).")
elif not eval_report.get("passed"):
    print("⚠️ Bước 4 chưa đạt quality gate (passed=False).")
    print("`ai_service/main.py` được thiết kế từ chối startup khi chưa đạt gate.")
    print("→ Xem danh sách mẫu lỗi ở Cell 7: nếu model mock v1 bị overfit template trên câu tự nhiên, hãy bổ sung dữ liệu đa dạng và train v2.")
else:
    import asyncio
    import websockets

    mock_store_file = WORKSPACE / "_temp_smoke_store.py"
    mock_store_file.write_text(MOCK_STORE_SCRIPT.format(catalog_path=str(catalog_path)), encoding="utf-8")

    store_log = open("/content/smoke_store.log" if IS_COLAB else str(WORKSPACE / "smoke_store.log"), "w", encoding="utf-8")
    store_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "_temp_smoke_store:app", "--host", "127.0.0.1", "--port", "8001"],
        cwd=WORKSPACE, stdout=store_log, stderr=subprocess.STDOUT,
    )
    SERVER_PROCS.append(("smoke_store", store_proc, store_log))
    wait_for_http("http://127.0.0.1:8001/health", timeout=30, label="Temporary Mock Store")

    ai_log = open("/content/smoke_ai.log" if IS_COLAB else str(WORKSPACE / "smoke_ai.log"), "w", encoding="utf-8")
    ai_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ai_service.main:app", "--host", "127.0.0.1", "--port", "8000", "--workers", "1"],
        cwd=WORKSPACE, stdout=ai_log, stderr=subprocess.STDOUT, env=os.environ.copy(),
    )
    SERVER_PROCS.append(("ai_service", ai_proc, ai_log))
    wait_for_http("http://127.0.0.1:8000/health", timeout=30, label="ai_service (cổng 8000)")

    session_id = "colab-smoke-session-01"
    received_events = []

    async def run_smoke_turns():
        async with websockets.connect(f"ws://127.0.0.1:8000/ws/{session_id}") as ws:
            async def reader():
                try:
                    while True:
                        msg = await ws.recv()
                        received_events.append(json.loads(msg)["event_type"])
                except Exception:
                    pass

            reader_task = asyncio.create_task(reader())
            turns = [
                ("Tìm tai nghe Sony dưới 1 triệu rưỡi nhé", "12 Nguyễn Trãi, Hà Nội"),
                ("Thêm sản phẩm số 1 vào giỏ giúp mình", None),
                ("Thêm 1 cái sản phẩm số 1 màu Đen vào giỏ đi", None),
                ("Áp mã giảm giá tốt nhất cho giỏ hàng", None),
                ("Thanh toán bằng COD, giao Nhanh về địa chỉ mặc định", None),
            ]
            async with httpx.AsyncClient(timeout=60.0) as client:
                for idx, (text, addr) in enumerate(turns, 1):
                    payload = {"session_id": session_id, "text": text}
                    if addr:
                        payload["default_address"] = addr
                    resp = await client.post("http://127.0.0.1:8000/api/v1/agent/text", json=payload)
                    resp.raise_for_status()
                    body = resp.json()
                    print(f"[Turn {idx}] user  : {text}")
                    print(f"          status: {body['status']} | latency={body['latency_ms']}ms | reply: {body['reply_text']}")
            await asyncio.sleep(0.5)
            reader_task.cancel()

    await run_smoke_turns()
    print("WebSocket events đã nhận:", received_events)
''')

    md("""
## 9. Đóng gói kết quả deploy & Dọn dẹp tiến trình nền
- Tắt gọn các server chạy nền (`ollama`/`vllm`, `smoke_store`, `ai_service`).
- Đóng gói `deploy_kit.zip` (gồm `Modelfile`, `README_DEPLOY.txt`, `val_independent.jsonl`, `eval_report_*.json`) vào Drive để bạn tải về máy dùng ngay.
- **Nhớ bấm `Runtime → Disconnect and delete runtime` sau khi cell này chạy xong để ngừng tiêu GPU!**
""")

    code('''
import zipfile

for name, proc, log_handle in SERVER_PROCS:
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        log_handle.close()
    except Exception:
        pass
    print(f"Đã tắt tiến trình nền: {name}")

deploy_zip = RUN_DIR / "deploy_kit.zip"
with zipfile.ZipFile(deploy_zip, "w", compression=zipfile.ZIP_DEFLATED) as packed:
    candidates = [
        (GGUF_DIR / "Modelfile", "gguf/Modelfile"),
        (RUN_DIR / "README_DEPLOY.txt", "README_DEPLOY.txt"),
        (VAL_INDEPENDENT_PATH, "val_independent.jsonl"),
        (EVAL_REPORT_DRIVE, EVAL_REPORT_DRIVE.name),
    ]
    for src, arcname in candidates:
        if src.exists():
            packed.write(src, arcname)

print("\\n=== TỔNG KẾT OUTPUT ĐÃ LƯU TRÊN DRIVE ===")
print("1. Merged 16-bit (vLLM) :", MERGED_DIR, "| sẵn sàng:", (MERGED_DIR / "config.json").exists())
print("2. GGUF q4_k_m (Ollama) :", GGUF_FILE, "| sẵn sàng:", GGUF_FILE.exists())
print("3. Modelfile (Ollama)   :", GGUF_DIR / "Modelfile", "| sẵn sàng:", (GGUF_DIR / "Modelfile").exists())
print("4. Bộ val độc lập       :", VAL_INDEPENDENT_PATH)
print("5. Báo cáo eval         :", EVAL_REPORT_DRIVE, "| tồn tại:", EVAL_REPORT_DRIVE.exists())
print("6. Gói gọn deploy_kit   :", deploy_zip)

if IS_COLAB and DOWNLOAD_DEPLOY_ZIP and deploy_zip.exists():
    files.download(str(deploy_zip))

print("\\nHoàn tất! Hãy vào Runtime → Disconnect and delete runtime để ngừng tốn compute units.")
''')

    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "export_eval_deploy_colab.ipynb", "provenance": []},
        "voice_shopping": {"standalone": True, "stage": "posttrain", "bundle_sha256": hashes},
    }
    nbformat.validate(notebook)
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"posttrain-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    destination = ROOT / "data_pipeline/llm_data/export_eval_deploy_colab.ipynb"
    nbformat.write(notebook, destination)
    print(f"Created post-train standalone notebook: {len(cells)} cells, {destination.stat().st_size} bytes -> {destination}")
    return destination


if __name__ == "__main__":
    build()

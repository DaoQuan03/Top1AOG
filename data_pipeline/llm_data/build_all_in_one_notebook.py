"""Đóng gói TOÀN BỘ quy trình (Data v2 → Train QLoRA → Export vLLM+Ollama → Eval độc lập → Smoke Test) thành 1 notebook Colab duy nhất."""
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
    "data_pipeline/llm_data/gen_mock_dataset.py",
    "data_pipeline/llm_data/gen_independent_val.py",
    "data_pipeline/llm_data/eval_llm.py",
    "data_pipeline/llm_data/pipeline_config.yaml",
    "data_pipeline/catalog_summary.json",
    "configs/policies.yaml",
    "configs/tools_registry.json",
    "configs/prompts/agent_system.yaml",
    "configs/prompts/self_correction.yaml",
    "configs/prompts/teacher_datagen.yaml",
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
# Voice Shopping — 1 Notebook Colab Pro Duy Nhất (Train v2 → Export → Eval độc lập → Smoke Test)

**Upload đúng 1 file này lên Colab Pro (chọn GPU L4, bật RAM cao cấp nếu có) rồi bấm `Run all`.**
Không cần clone repo, không cần Teacher API, không cần chạy 2 notebook rời.

Quy trình tự động 6 giai đoạn (có tự bỏ qua bước đã làm nếu chạy lại):
1. **Dữ liệu v2**: Sinh & kiểm tra **1.800 mẫu** hội thoại v2 (đủ index 1/2/3, giá lẻ tiếng Việt, tổ hợp brand + filter, đủ 6 dạng `CLARIFY`, sửa lỗi phát âm ASR) + tạo **124 mẫu validation độc lập** (`val_independent.jsonl`, 0 rò rỉ với train).
2. **Train QLoRA 4-bit**: Fine-tune `Qwen2.5-3B-Instruct` 2 epoch (~50–60 phút trên L4), lưu `final_adapter/` + `checkpoints/` lên Drive. *(Tự bỏ qua nếu `final_adapter/` của `RUN_NAME` đã tồn tại và `SKIP_TRAIN_IF_ADAPTER_EXISTS=True`).*
3. **Export cả 2 định dạng**:
   - `merged_model/` (`merged_16bit`) dùng cho **vLLM** trên server Linux GPU.
   - `gguf/voice-shopping-qwen-q4_k_m.gguf` + `Modelfile` dùng cho **Ollama** trên Windows/macOS/Linux.
4. **Dựng endpoint `/v1` tạm ngay trên Colab**: Giải phóng VRAM PyTorch → cài `zstd` + Ollama → nạp nóng model 60 phút trên GPU L4.
5. **Nghiệm thu Quality Gate**: Chạy `pytest test_harness.py` + `eval_llm.py` trên **124 mẫu tiếng Việt tự nhiên độc lập** qua HTTP `/v1`.
6. **Smoke Test `ai_service/main.py`**: Nếu đạt `passed=True`, bật Mock Store tạm (8001) + `ai_service.main:app` thật (8000) chạy thử kịch bản đa lượt HTTP + WebSocket, rồi đóng gói `deploy_kit.zip` về Drive.

> Xong việc nhớ **Runtime → Disconnect and delete runtime** để ngừng tiêu compute units.
""")

    code('''
#@title 1. Cấu hình chính — kiểm tra rồi bấm Chạy tất cả (Run all)
DRY_RUN = False #@param {type:"boolean"}
DEBUG = False #@param {type:"boolean"}
USE_DRIVE = True #@param {type:"boolean"}
DRIVE_FOLDER = "VoiceShoppingAgent" #@param {type:"string"}
RUN_NAME = "shopping-v2" #@param {type:"string"}
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct" #@param ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
SERVED_MODEL_NAME = "voice-shopping-qwen" #@param {type:"string"}
TARGET_SAMPLES = 1800 #@param {type:"integer"}
MAX_SEQ_LENGTH = 4096 #@param {type:"integer"}
BATCH_SIZE = 0 #@param {type:"integer"}
EPOCHS = 2 #@param {type:"integer"}
RESUME_FROM_CHECKPOINT = "" #@param {type:"string"}
SKIP_TRAIN_IF_ADAPTER_EXISTS = True #@param {type:"boolean"}
EXPORT_MERGED = True #@param {type:"boolean"}
EXPORT_GGUF = True #@param {type:"boolean"}
FORCE_REEXPORT = False #@param {type:"boolean"}
SERVE_BACKEND = "ollama" #@param ["ollama", "vllm"]
RUN_AI_SERVICE_SMOKE_TEST = True #@param {type:"boolean"}
DOWNLOAD_ZIP = False #@param {type:"boolean"}

# BATCH_SIZE=0 tự chọn theo VRAM (L4 -> batch 2, accum 4).
# SKIP_TRAIN_IF_ADAPTER_EXISTS=True giúp không phải train lại nếu đã có final_adapter trên Drive.
''', form=True)

    md("""
## 2. Kiểm tra GPU, gắn Google Drive và cài gói nền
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
import zipfile
from collections import Counter
from pathlib import Path

try:
    from google.colab import drive, files, userdata
    IS_COLAB = True
except ImportError:
    IS_COLAB = False

if not RUN_NAME or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in RUN_NAME):
    raise ValueError("RUN_NAME chỉ gồm chữ, số, dấu - hoặc _")
if MAX_SEQ_LENGTH < 512 or EPOCHS < 1 or BATCH_SIZE < 0:
    raise ValueError("Kiểm tra MAX_SEQ_LENGTH, EPOCHS và BATCH_SIZE")
if SERVE_BACKEND not in ("ollama", "vllm"):
    raise ValueError("SERVE_BACKEND phải là 'ollama' hoặc 'vllm'")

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

default_workspace = "/content/voice-shopping-allinone" if IS_COLAB else str(Path.cwd() / "data_pipeline/llm_data/outputs/allinone-workspace")
WORKSPACE = Path(os.getenv("VOICE_ALLINONE_WORKSPACE", default_workspace)).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

if IS_COLAB and USE_DRIVE:
    drive.mount("/content/drive")
    PERSIST_ROOT = Path("/content/drive/MyDrive") / DRIVE_FOLDER
else:
    PERSIST_ROOT = WORKSPACE / "persistent"
    print("Đang chạy không gắn Drive; output nằm ở:", PERSIST_ROOT)

DATA_DIR = PERSIST_ROOT / "data"
REPORT_DIR = PERSIST_ROOT / "reports"
mode = "dry-run" if DRY_RUN else "debug" if DEBUG else "full"
RUN_DIR = PERSIST_ROOT / "runs" / RUN_NAME / MODEL_NAME.rsplit("/", 1)[-1] / mode
ADAPTER_DIR = RUN_DIR / "final_adapter"
MERGED_DIR = RUN_DIR / "merged_model"
GGUF_DIR = RUN_DIR / "gguf"
GGUF_FILE = GGUF_DIR / f"{SERVED_MODEL_NAME}-q4_k_m.gguf"

for d in (DATA_DIR, REPORT_DIR, RUN_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("WORKSPACE:", WORKSPACE)
print("DATA_DIR :", DATA_DIR)
print("RUN_DIR  :", RUN_DIR)
''')

    bundle = {name: (ROOT / name).read_text(encoding="utf-8") for name in BUNDLE_PATHS}
    hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in bundle.items()}

    md("""
## 3. Bung toàn bộ code & cấu hình đã nhúng sẵn (không cần clone repo)
""")

    code('#@title Khởi tạo snapshot hệ thống — không cần chỉnh sửa\n'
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
from ai_service.llm.prompt_loader import load_tools
from data_pipeline.llm_data.eval_llm import evaluate
from data_pipeline.llm_data.gen_independent_val import generate_independent_validation
from data_pipeline.llm_data.gen_llm_dataset import (
    catalog_issues, near_duplicate, read_jsonl, training_messages, user_tokens, validate_sample,
)
from data_pipeline.llm_data.gen_mock_dataset import MOCK_GENERATOR_VERSION, generate_mock_dataset
from shared.schemas import CatalogSummary, TOOL_ARGS_SCHEMA_MAP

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
CONFIG["dataset"].update(target_samples=TARGET_SAMPLES)
CONFIG["training"].update(model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH, epochs=EPOCHS,
                           export_merged=EXPORT_MERGED, export_gguf=EXPORT_GGUF)
TOOLS = load_tools()

def get_secret(name):
    value = os.getenv(name, "")
    if not value and IS_COLAB:
        try:
            value = userdata.get(name) or ""
        except Exception:
            pass
    return value or None

print(f"Đã nạp {len(BUNDLED_FILES)} file hỗ trợ. Mock generator: {MOCK_GENERATOR_VERSION}.")
''', form=True)

    md("""
## 4. Giai đoạn 1 — Sinh & kiểm tra dữ liệu train v2 (1.800 mẫu) + bộ val độc lập (124 mẫu)
- Tự phát hiện nếu trên Drive đang là bộ mock v1 (1.000 mẫu cũ) để tự sinh lại bộ mock **v2 (1.800 mẫu)** sạch từ `mock_store.db` (hoặc `catalog_summary.json` 347 sản phẩm đã lọc).
- Đồng thời sinh & xác minh `val_independent.jsonl` (124 mẫu tiếng Việt tự nhiên) đảm bảo **0 rò rỉ / 0 near-duplicate** với `train.jsonl`.
""")

    code('''
required_inputs = [DATA_DIR / "train.jsonl", DATA_DIR / "val.jsonl"]
report_path = DATA_DIR / "mock_dataset_report.json"

need_mock_regen = not all(p.exists() for p in required_inputs)
if not need_mock_regen and report_path.exists():
    prev = json.loads(report_path.read_text(encoding="utf-8"))
    if prev.get("data_origin") == "synthetic_templates" and (
        prev.get("generator_version") != MOCK_GENERATOR_VERSION
        or prev.get("target_samples") != TARGET_SAMPLES
    ):
        print(f"Phát hiện bản gen_mock_dataset mới ({MOCK_GENERATOR_VERSION}, {TARGET_SAMPLES} mẫu) → tự động sinh lại bộ mock...")
        need_mock_regen = True

if need_mock_regen and not DRY_RUN:
    database = DATA_DIR / "mock_store.db"
    mock_report = generate_mock_dataset(CONFIG, database_path=database if database.exists() else None)
    print("Đã sinh dữ liệu train/val v2:", mock_report["train"], "train /", mock_report["validation"], "val")
    print("Sản phẩm giữ lại:", mock_report["retained_products"], "/", mock_report["source_products"])
elif DRY_RUN and not all(p.exists() for p in required_inputs):
    print("DRY_RUN: chưa sinh mock train/val trên ổ đĩa.")

CATALOG = CatalogSummary.model_validate_json(catalog_path.read_text(encoding="utf-8"))
suspicions = catalog_issues(CATALOG, CONFIG)
print("Catalog:", len(CATALOG.sample_products), "sản phẩm |", len(suspicions), "nghi vấn heuristic.")

rows = {}
DATA_READY = all(p.exists() for p in required_inputs)
if DATA_READY:
    for name in ("train", "val"):
        rows[name] = [validate_sample(r, CATALOG) for r in read_jsonl(DATA_DIR / f"{name}.jsonl")]
    for field in ("scenario_id", "id"):
        if {r[field] for r in rows["train"]} & {r[field] for r in rows["val"]}:
            raise ValueError(f"Rò rỉ dữ liệu train/val: {field}")
    train_tokens = [user_tokens(r) for r in rows["train"]]
    for row in rows["val"]:
        if near_duplicate(row, train_tokens, CONFIG["dataset"]["near_duplicate_threshold"]):
            raise ValueError(f"Mẫu val gần trùng train: {row['id']}")
    expected_tools = {(r["expected"].get("tool_call") or {}).get("name") for r in rows["val"]}
    if not set(TOOL_ARGS_SCHEMA_MAP).issubset(expected_tools):
        raise ValueError("Validation chưa phủ đủ sáu tool")
    print("Dữ liệu train/val hợp lệ:", {k: len(v) for k, v in rows.items()})

VAL_INDEPENDENT_PATH = DATA_DIR / "val_independent.jsonl"
val_meta = generate_independent_validation(
    CONFIG,
    output_path=VAL_INDEPENDENT_PATH,
    train_path=(DATA_DIR / "train.jsonl") if DATA_READY else None,
)
ind_rows = read_jsonl(VAL_INDEPENDENT_PATH)
print("Bộ validation độc lập hợp lệ (0 rò rỉ với train):", val_meta["sample_count"], "mẫu | sha256:", val_meta["sha256"][:16])

dataset_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [*required_inputs, catalog_path, VAL_INDEPENDENT_PATH] if p.exists()}
manifest = {
    "dry_run": DRY_RUN, "debug": DEBUG, "run_name": RUN_NAME, "model": MODEL_NAME,
    "generator_version": MOCK_GENERATOR_VERSION, "target_samples": TARGET_SAMPLES,
    "dataset_sha256": dataset_hashes, "bundle_sha256": BUNDLE_SHA256, "python": sys.version,
}
(RUN_DIR / "preflight.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
''')

    md("""
## 5. Giai đoạn 2 — Train QLoRA 4-bit (Unsloth) & Lưu `final_adapter/`
- Tự chọn batch size theo VRAM thực tế (L4: batch 2 × accum 4 = effective batch 8).
- Chỉ tính loss trên đáp án cuối của assistant (`completion_only_loss=True`), tự lưu checkpoint mỗi 25 step.
- Nếu `final_adapter/adapter_config.json` đã có sẵn trên Drive và `SKIP_TRAIN_IF_ADAPTER_EXISTS=True`, tự bỏ qua bước train.
""")

    code('''
model = None
tokenizer = None
trainer = None
already_trained = (ADAPTER_DIR / "adapter_config.json").exists()

if DRY_RUN:
    print("DRY_RUN: bỏ qua bước cài Unsloth và train.")
elif already_trained and SKIP_TRAIN_IF_ADAPTER_EXISTS and not RESUME_FROM_CHECKPOINT:
    print(f"Đã có sẵn final_adapter tại {ADAPTER_DIR} (SKIP_TRAIN_IF_ADAPTER_EXISTS=True) → bỏ qua bước train.")
else:
    if importlib.util.find_spec("unsloth") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "unsloth", "trl", "datasets", "accelerate", "bitsandbytes"])
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("Chưa có CUDA GPU; chọn L4/T4/A100")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    is_7b = "7B" in MODEL_NAME
    automatic_batch = (2 if is_7b else 4) if vram_gb >= 35 else (1 if is_7b else 2) if vram_gb >= 20 else 1
    actual_batch = BATCH_SIZE or automatic_batch
    train_config = CONFIG["training"]
    accumulation = 1 if DEBUG else max(1, 8 // actual_batch)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB) | batch={actual_batch} | accum={accumulation} | epochs={1 if DEBUG else EPOCHS}")

    checkpoint_dir = RUN_DIR / "checkpoints"
    if not RESUME_FROM_CHECKPOINT and checkpoint_dir.exists() and any(checkpoint_dir.glob("checkpoint-*")):
        raise ValueError('Đã có checkpoint trong RUN_DIR: đặt RESUME_FROM_CHECKPOINT="latest" hoặc đổi RUN_NAME.')

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH,
        dtype=None, load_in_4bit=True, token=get_secret("HF_TOKEN"),
    )
    model = FastLanguageModel.get_peft_model(
        model, r=train_config["lora_rank"], lora_alpha=train_config["lora_alpha"],
        target_modules=train_config["target_modules"], lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=CONFIG["seed"],
    )

    datasets_hf = {}
    token_stats = {}
    for name, source in rows.items():
        selected = source[:train_config["debug_samples"]] if DEBUG else source
        examples, lengths, overflow = [], [], []
        for row in selected:
            msgs = training_messages(row, TOOLS)
            length = len(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
            lengths.append(length)
            if length > MAX_SEQ_LENGTH:
                overflow.append({"id": row["id"], "tokens": length})
            examples.append({"prompt": msgs[:-1], "completion": [msgs[-1]]})
        if overflow:
            raise ValueError(f"{len(overflow)} mẫu {name} vượt MAX_SEQ_LENGTH={MAX_SEQ_LENGTH}")
        token_stats[name] = {"max": max(lengths), "mean": round(sum(lengths) / len(lengths), 1)}
        datasets_hf[name] = Dataset.from_list(examples)
    print("Độ dài token:", token_stats)
    (RUN_DIR / "token_statistics.json").write_text(json.dumps(token_stats, indent=2), encoding="utf-8")

    class ProgressCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()
            self.first_step = state.global_step

        def on_log(self, args, state, control, logs=None, **kwargs):
            done = state.global_step - self.first_step
            elapsed = time.perf_counter() - self.started
            progress = {"step": state.global_step, "max_steps": state.max_steps, "elapsed_min": round(elapsed / 60, 2)}
            if done:
                progress["eta_min"] = round(elapsed / done * (state.max_steps - state.global_step) / 60, 2)
            (RUN_DIR / "progress.json").write_text(json.dumps({**progress, "logs": logs or {}}, indent=2), encoding="utf-8")
            print(progress)

    sft_args = SFTConfig(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=actual_batch, per_device_eval_batch_size=1,
        gradient_accumulation_steps=accumulation,
        num_train_epochs=1 if DEBUG else EPOCHS, max_steps=train_config["debug_steps"] if DEBUG else -1,
        learning_rate=train_config["learning_rate"], warmup_ratio=train_config["warmup_ratio"],
        weight_decay=train_config["weight_decay"],
        fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported(),
        optim="adamw_8bit", lr_scheduler_type="linear",
        logging_steps=1 if DEBUG else train_config["logging_steps"],
        eval_strategy="steps", eval_steps=1 if DEBUG else train_config["eval_steps"],
        save_strategy="steps", save_steps=1 if DEBUG else train_config["save_steps"],
        save_total_limit=train_config["save_total_limit"], load_best_model_at_end=True,
        metric_for_best_model="eval_loss", max_length=MAX_SEQ_LENGTH,
        completion_only_loss=True, packing=False, eos_token=tokenizer.eos_token,
        seed=CONFIG["seed"], data_seed=CONFIG["seed"], report_to="none",
    )
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, args=sft_args,
        train_dataset=datasets_hf["train"], eval_dataset=datasets_hf["val"],
        callbacks=[ProgressCallback()],
    )
    resume = RESUME_FROM_CHECKPOINT or None
    if resume == "latest":
        resume = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
        if resume is None:
            raise FileNotFoundError("Không có checkpoint để resume.")

    t0 = time.perf_counter()
    try:
        train_result = trainer.train(resume_from_checkpoint=resume)
    except BaseException:
        (RUN_DIR / "training_log.json").write_text(json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    train_minutes = round((time.perf_counter() - t0) / 60, 2)
    trainer.save_state()
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    (RUN_DIR / "training_log.json").write_text(json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8")
    (RUN_DIR / "packages.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    manifest.update(gpu=gpu_name, vram_gb=vram_gb, batch=actual_batch, accumulation=accumulation, train_minutes=train_minutes)
    (RUN_DIR / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Train xong trong {train_minutes} phút! Đã lưu adapter tại: {ADAPTER_DIR}")
''')

    md("""
## 6. Giai đoạn 3 — Export cả `merged_16bit` (vLLM) + `GGUF q4_k_m` & `Modelfile` (Ollama)
- Tận dụng luôn `model, tokenizer` đang ở trong RAM sau bước train (không cần nạp lại nếu vừa train xong).
- Xuất ra SSD cục bộ `/content/export_staging` rồi copy sạch sang Drive; sau đó giải phóng toàn bộ VRAM GPU cho Ollama/vLLM.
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

DEPLOY_README_TEMPLATE = """=== HƯỚNG DẪN CHẠY MODEL ({run_name}) TRÊN MÁY / SERVER THẬT ===

1) OLLAMA (Windows / macOS / Linux — dùng thư mục `gguf/`):
   ollama create {served_name} -f Modelfile
   # .env: LLM_BASE_URL=http://127.0.0.1:11434/v1 | LLM_MODEL={served_name}

2) vLLM (Server GPU Linux — dùng thư mục `merged_model/`):
   vllm serve ./merged_model --served-model-name {served_name} --host 0.0.0.0 --port 8002
   # .env: LLM_BASE_URL=http://127.0.0.1:8002/v1 | LLM_MODEL={served_name}

3) NGHIỆM THU BẮT BUỘC TRÊN MÔI TRƯỜNG DEPLOY THẬT:
   python -m data_pipeline.llm_data.eval_llm --validation data_pipeline/llm_data/datasets/val_independent.jsonl
   python -m uvicorn ai_service.main:app --host 0.0.0.0 --port 8000 --workers 1
"""

need_merged = (not DEBUG) and EXPORT_MERGED and (FORCE_REEXPORT or not (MERGED_DIR / "config.json").exists())
need_gguf = (not DEBUG) and EXPORT_GGUF and (FORCE_REEXPORT or not GGUF_FILE.exists())

if DRY_RUN:
    print("DRY_RUN: bỏ qua bước export.")
else:
    STAGING = Path("/content/export_staging") if IS_COLAB else (WORKSPACE / "export_staging")
    STAGING.mkdir(parents=True, exist_ok=True)

    if need_merged or need_gguf:
        if model is None or tokenizer is None:
            if importlib.util.find_spec("unsloth") is None:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "unsloth", "bitsandbytes", "accelerate"])
            from unsloth import FastLanguageModel
            print("Đang nạp final_adapter để export:", ADAPTER_DIR)
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(ADAPTER_DIR), max_seq_length=MAX_SEQ_LENGTH,
                dtype=None, load_in_4bit=True, token=get_secret("HF_TOKEN"),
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
            print("Đang xuất GGUF q4_k_m cho Ollama...")
            model.save_pretrained_gguf(str(local_gguf), tokenizer, quantization_method="q4_k_m")
            found = []
            for root in (local_gguf, Path(str(local_gguf) + "_gguf"), STAGING, WORKSPACE):
                if root.exists():
                    found.extend(p for p in root.rglob("*.gguf") if p.is_file() and p.stat().st_size > 100_000_000)
            q4_files = [p for p in found if "q4_k_m" in p.name.lower()] or found
            if not q4_files:
                raise FileNotFoundError("Không tìm thấy file .gguf (>100MB) sau khi export.")
            best_gguf = max(q4_files, key=lambda p: p.stat().st_mtime)
            GGUF_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_gguf, GGUF_FILE)
            local_serve_gguf = STAGING / GGUF_FILE.name
            if best_gguf.resolve() != local_serve_gguf.resolve():
                shutil.copy2(best_gguf, local_serve_gguf)
            print(f"Đã lưu GGUF tại {GGUF_FILE} ({GGUF_FILE.stat().st_size / 1024**3:.2f} GB, {(time.perf_counter()-t0)/60:.1f} phút)")
    else:
        print("Đã có sẵn bản export trên Drive (FORCE_REEXPORT=False), bỏ qua.")

    # Giải phóng sạch VRAM PyTorch trước khi bật Ollama / vLLM.
    trainer = None
    model = None
    tokenizer = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    print("Đã giải phóng VRAM PyTorch.")

    if EXPORT_GGUF and GGUF_FILE.exists():
        GGUF_DIR.mkdir(parents=True, exist_ok=True)
        modelfile_text = MODELFILE_TEMPLATE.replace("__GGUF_NAME__", GGUF_FILE.name).replace("__MAX_SEQ__", str(MAX_SEQ_LENGTH))
        (GGUF_DIR / "Modelfile").write_text(modelfile_text, encoding="utf-8")
        print("Đã tạo:", GGUF_DIR / "Modelfile")

    (RUN_DIR / "README_DEPLOY.txt").write_text(
        DEPLOY_README_TEMPLATE.format(run_name=RUN_NAME, served_name=SERVED_MODEL_NAME),
        encoding="utf-8",
    )
''')

    md("""
## 7. Giai đoạn 4 — Dựng Endpoint `/v1` (`Ollama` hoặc `vLLM`) & Ghim nóng GPU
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

if DRY_RUN or DEBUG:
    LLM_BASE_URL = "http://127.0.0.1:11434/v1"
    print("DRY_RUN/DEBUG: bỏ qua khởi chạy server model.")
elif SERVE_BACKEND == "ollama":
    if not shutil.which("ollama"):
        print("Đang cài đặt zstd + Ollama binary...")
        if not shutil.which("zstd"):
            subprocess.run("apt-get update -qq && apt-get install -y -qq zstd pciutils", shell=True, check=True)
        install_res = subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, text=True, capture_output=True)
        if install_res.returncode != 0:
            print(install_res.stdout)
            print(install_res.stderr)
            raise RuntimeError(f"Cài Ollama thất bại (exit {install_res.returncode})")

    local_dir = Path("/content/ollama_serve")
    local_dir.mkdir(parents=True, exist_ok=True)
    staging_gguf = Path("/content/export_staging") / GGUF_FILE.name
    local_gguf_path = local_dir / GGUF_FILE.name
    shutil.copy2(staging_gguf if staging_gguf.exists() else GGUF_FILE, local_gguf_path)
    (local_dir / "Modelfile").write_text((GGUF_DIR / "Modelfile").read_text(encoding="utf-8"), encoding="utf-8")

    ollama_alive = False
    try:
        ollama_alive = httpx.get("http://127.0.0.1:11434/api/tags", timeout=3.0).status_code == 200
    except Exception:
        ollama_alive = False
    if not ollama_alive:
        ollama_log = open("/content/ollama_serve.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            ["ollama", "serve"], stdout=ollama_log, stderr=subprocess.STDOUT,
            env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_KEEP_ALIVE": "60m"},
        )
        SERVER_PROCS.append(("ollama", proc, ollama_log))
        wait_for_http("http://127.0.0.1:11434/api/tags", timeout=60, label="Ollama daemon")
    else:
        print("[OK] Ollama daemon đã đang chạy.")

    print(f"Đang đăng ký model `{SERVED_MODEL_NAME}` vào Ollama...")
    subprocess.run(["ollama", "create", SERVED_MODEL_NAME, "-f", str(local_dir / "Modelfile")], cwd=local_dir, check=True)
    LLM_BASE_URL = "http://127.0.0.1:11434/v1"
    wait_for_http(f"{LLM_BASE_URL}/models", timeout=30, label="Ollama OpenAI /v1")
    print("Đang nạp nóng model vào GPU (~45-90 giây lần đầu)...")
    httpx.post(
        "http://127.0.0.1:11434/api/generate",
        json={"model": SERVED_MODEL_NAME, "prompt": "", "keep_alive": "60m"},
        timeout=180.0,
    ).raise_for_status()

elif SERVE_BACKEND == "vllm":
    vllm_venv = Path("/content/vllm-venv")
    vllm_bin = vllm_venv / "bin" / "vllm"
    if not vllm_bin.exists():
        subprocess.run([sys.executable, "-m", "venv", str(vllm_venv)], check=True)
        subprocess.run([str(vllm_venv / "bin" / "pip"), "install", "-q", "--upgrade", "pip", "vllm"], check=True)
    local_merged = Path("/content/export_staging/merged_model")
    serve_path = local_merged if (local_merged / "config.json").exists() else MERGED_DIR
    vllm_log = open("/content/vllm_serve.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(vllm_bin), "serve", str(serve_path), "--served-model-name", SERVED_MODEL_NAME,
         "--host", "127.0.0.1", "--port", "8002", "--max-model-len", str(MAX_SEQ_LENGTH),
         "--gpu-memory-utilization", "0.85"],
        stdout=vllm_log, stderr=subprocess.STDOUT,
    )
    SERVER_PROCS.append(("vllm", proc, vllm_log))
    LLM_BASE_URL = "http://127.0.0.1:8002/v1"
    wait_for_http(f"{LLM_BASE_URL}/models", timeout=240, label="vLLM OpenAI /v1")

env_values = {
    "LLM_BASE_URL": LLM_BASE_URL, "LLM_MODEL": SERVED_MODEL_NAME, "LLM_API_KEY": "",
    "STORE_BASE_URL": "http://127.0.0.1:8001", "PROMPTS_DIR": "configs/prompts",
    "POLICIES_PATH": "configs/policies.yaml", "TOOLS_REGISTRY_PATH": "configs/tools_registry.json",
    "PIPELINE_CONFIG_PATH": "data_pipeline/llm_data/pipeline_config.yaml", "ENABLE_TTS": "false",
    "CORS_ORIGINS": "http://127.0.0.1:3000,http://localhost:3000", "AGENT_API_KEY": "",
    "EVAL_REPORT_PATH": "data_pipeline/llm_data/reports/eval_report.json",
}
(WORKSPACE / ".env").write_text("\\n".join(f"{k}={v}" for k, v in env_values.items()) + "\\n", encoding="utf-8")
for k, v in env_values.items():
    os.environ[k] = v

if not DRY_RUN and not DEBUG:
    ping = httpx.post(
        f"{LLM_BASE_URL}/chat/completions",
        json={"model": SERVED_MODEL_NAME, "messages": [{"role": "user", "content": "Chào bạn"}], "temperature": 0.0, "max_tokens": 32},
        timeout=180.0,
    )
    ping.raise_for_status()
    print("Sanity reply từ endpoint:", ping.json()["choices"][0]["message"]["content"])
''')

    md("""
## 8. Giai đoạn 5 — Chạy Unit Test Harness & Quality Gate (`eval_llm.py`) trên 124 mẫu độc lập
""")

    code('''
print("=== 5.1. Chạy unit test Harness ===")
pytest_res = subprocess.run([sys.executable, "-m", "pytest", "ai_service/harness/test_harness.py", "-q"], cwd=WORKSPACE, text=True, capture_output=True)
print(pytest_res.stdout)
if pytest_res.returncode != 0:
    print(pytest_res.stderr)
    raise RuntimeError("test_harness.py thất bại!")

EVAL_REPORT_LOCAL = WORKSPACE / "data_pipeline/llm_data/reports/eval_report.json"
EVAL_REPORT_LOCAL.parent.mkdir(parents=True, exist_ok=True)
EVAL_REPORT_DRIVE = RUN_DIR / f"eval_report_{SERVE_BACKEND}_independent.json"

if DRY_RUN or DEBUG:
    eval_report = await evaluate(CONFIG, VAL_INDEPENDENT_PATH, dry_run=True)
    print("DRY_RUN/DEBUG eval:", json.dumps(eval_report, ensure_ascii=False, indent=2))
else:
    print(f"=== 5.2. Đang chấm {len(ind_rows)} mẫu độc lập qua {LLM_BASE_URL} ({SERVED_MODEL_NAME}) ===")
    eval_report = await evaluate(CONFIG, VAL_INDEPENDENT_PATH)
    eval_report["measurement_environment"] = f"Colab GPU via {SERVE_BACKEND} ({LLM_BASE_URL})"
    EVAL_REPORT_LOCAL.write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
    EVAL_REPORT_DRIVE.write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã lưu báo cáo nghiệm thu:", EVAL_REPORT_DRIVE)

    print("\\n=== KẾT QUẢ QUALITY GATE ===")
    print(json.dumps({k: v for k, v in eval_report.items() if k != "details"}, ensure_ascii=False, indent=2))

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
## 9. Giai đoạn 6 — Smoke Test `ai_service/main.py` end-to-end (HTTP + WebSocket)
Chỉ chạy khi Giai đoạn 5 đạt `passed=True` (đúng kiểm tra startup của `ai_service/main.py`).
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
        items=items[:args.limit], total_found=len(items),
        applied_filters=args.model_dump(exclude_none=True),
        suggested_brands=suggested, hint=hint,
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

if DRY_RUN or DEBUG or not RUN_AI_SERVICE_SMOKE_TEST:
    print("Bỏ qua smoke test ai_service (DRY_RUN / DEBUG / tắt cờ).")
elif not eval_report.get("passed"):
    print("⚠️ Chưa đạt quality gate (passed=False) nên ai_service/main.py từ chối startup đúng thiết kế.")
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

    session_id = "colab-smoke-session-v2"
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
## 10. Đóng gói kết quả & Dọn dẹp tiến trình nền
Nhớ bấm **Runtime → Disconnect and delete runtime** ngay sau khi cell này chạy xong để ngừng tốn compute units!
""")

    code('''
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
    if ADAPTER_DIR.exists():
        for path in ADAPTER_DIR.rglob("*"):
            if path.is_file():
                packed.write(path, path.relative_to(RUN_DIR))
    for src, arcname in [
        (GGUF_DIR / "Modelfile", "gguf/Modelfile"),
        (RUN_DIR / "README_DEPLOY.txt", "README_DEPLOY.txt"),
        (VAL_INDEPENDENT_PATH, "val_independent.jsonl"),
        (EVAL_REPORT_DRIVE, EVAL_REPORT_DRIVE.name),
        (RUN_DIR / "preflight.json", "preflight.json"),
        (RUN_DIR / "run_manifest.json", "run_manifest.json"),
        (RUN_DIR / "training_log.json", "training_log.json"),
        (RUN_DIR / "token_statistics.json", "token_statistics.json"),
    ]:
        if src.exists():
            packed.write(src, arcname)

print("\\n=== TỔNG KẾT OUTPUT ĐÃ LƯU TRÊN DRIVE ===")
print("1. Final Adapter        :", ADAPTER_DIR, "| sẵn sàng:", (ADAPTER_DIR / "adapter_config.json").exists())
print("2. Merged 16-bit (vLLM) :", MERGED_DIR, "| sẵn sàng:", (MERGED_DIR / "config.json").exists())
print("3. GGUF q4_k_m (Ollama) :", GGUF_FILE, "| sẵn sàng:", GGUF_FILE.exists())
print("4. Modelfile (Ollama)   :", GGUF_DIR / "Modelfile", "| sẵn sàng:", (GGUF_DIR / "Modelfile").exists())
print("5. Bộ val độc lập       :", VAL_INDEPENDENT_PATH)
print("6. Báo cáo eval         :", EVAL_REPORT_DRIVE, "| tồn tại:", EVAL_REPORT_DRIVE.exists())
print("7. Gói gọn deploy_kit   :", deploy_zip)

if IS_COLAB and DOWNLOAD_ZIP and deploy_zip.exists():
    files.download(str(deploy_zip))

print("\\nHoàn tất! Vào Runtime → Disconnect and delete runtime để ngừng tốn compute units.")
''')

    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "voice_shopping_all_in_one_colab.ipynb", "provenance": []},
        "voice_shopping": {"standalone": True, "stage": "all_in_one", "bundle_sha256": hashes},
    }
    nbformat.validate(notebook)
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"allinone-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    destination = ROOT / "data_pipeline/llm_data/voice_shopping_all_in_one_colab.ipynb"
    nbformat.write(notebook, destination)
    print(f"Created all-in-one standalone notebook: {len(cells)} cells, {destination.stat().st_size} bytes -> {destination}")
    return destination


if __name__ == "__main__":
    build()

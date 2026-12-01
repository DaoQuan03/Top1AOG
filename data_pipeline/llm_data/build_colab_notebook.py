"""Đóng gói code/cấu hình vào một notebook độc lập; không nhúng key hoặc dataset train."""
import ast
import hashlib
import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATHS = [
    "shared/schemas.py",
    "ai_service/llm/prompt_loader.py",
    "ai_service/llm/client.py",
    "ai_service/harness/guardrail.py",
    "data_pipeline/llm_data/gen_llm_dataset.py",
    "data_pipeline/llm_data/gen_mock_dataset.py",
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
# Voice Shopping — một notebook Colab Pro duy nhất

**Upload đúng file này lên Colab; không cần clone repo, không cần upload code Python/YAML.**
Notebook chứa snapshot code, schema, prompt, cấu hình và bộ sinh hội thoại từ mock data, không cần API key.

1. Upload `mock_store.db` vào **MyDrive/VoiceShoppingAgent/data/**, giữ `DATA_SOURCE="mock"`.
   Hoặc upload `mock_training_data.zip` đã chuẩn bị sẵn vào thư mục đó. Không cần API.
   Nếu đã có train/val riêng thì chọn `DATA_SOURCE="drive"`.
2. Chọn **L4**, bật RAM cao cấp nếu có. Notebook mặc định **train thật**:
   `DRY_RUN=False`, `DEBUG=False`, `DATA_SOURCE="mock"`, `USE_DRIVE=True`.
3. Cell dữ liệu đọc DB ở chế độ chỉ đọc, lọc nhãn nghi vấn, sinh 1.000 hội thoại có đáp án sáu tool.
   Không sửa DB gốc. Nếu không upload DB, có thể sinh từ catalog đã có nhưng ít sản phẩm hơn.
4. Chạy từ trên xuống: đọc Drive → sinh/kiểm tra hội thoại → tải model → train hai epoch → lưu kết quả.
5. Dataset từ template được ghi nhãn tổng hợp. Validation cùng nguồn chỉ đo học luật/định dạng;
   không dùng nó để tự chứng nhận đã đạt quality gate trên hội thoại người thật.

Với ảnh tài khoản hiện tại có **495,42 compute units**, bắt đầu bằng Qwen2.5-3B + QLoRA 4-bit.
Chỉ cân nhắc 7B/A100 sau khi đo 3B. Không dùng CPU/TPU cho các cell train QLoRA này.
Không cần H100 để bắt đầu. Runtime thực tế có thể khác lựa chọn; notebook kiểm tra GPU được cấp.
Mức `0 đơn vị/giờ` khi đang chọn CPU không phải mức tiêu thụ GPU. Có thể điền mức đang hiện
trong Colab vào `CU_PER_HOUR` để xem ước lượng; notebook không đọc được số dư/thanh toán Colab.

**Đọc cấu hình trước khi Run all.** Teacher có phí API riêng, không trừ vào credit GPU Colab.
Notebook không tự publish model hoặc mở server và không tự ngắt runtime trước khi lưu kết quả.
""")
    code('''
#@title 1. Cấu hình chính — chỉ cần sửa cell này để bắt đầu
DRY_RUN = False #@param {type:"boolean"}
DEBUG = False #@param {type:"boolean"}
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct" #@param ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
DATA_SOURCE = "mock" #@param ["mock", "drive", "upload", "teacher"]
USE_DRIVE = True #@param {type:"boolean"}
DRIVE_FOLDER = "VoiceShoppingAgent" #@param {type:"string"}
CATALOG_REVIEWED = False #@param {type:"boolean"}
GENERATE_DATASET = False #@param {type:"boolean"}
TARGET_SAMPLES = 1800 #@param {type:"integer"}
RUN_NAME = "shopping-v2" #@param {type:"string"}
RESUME_FROM_CHECKPOINT = "" #@param {type:"string"}
MAX_SEQ_LENGTH = 4096 #@param {type:"integer"}
BATCH_SIZE = 0 #@param {type:"integer"}
EPOCHS = 2 #@param {type:"integer"}
EXPORT_MERGED = False #@param {type:"boolean"}
EXPORT_GGUF = False #@param {type:"boolean"}
DOWNLOAD_ZIP = False #@param {type:"boolean"}
CU_BALANCE_REFERENCE = 495.42 #@param {type:"number"}
CU_PER_HOUR = 0.0 #@param {type:"number"}
TEACHER_BASE_URL = "" #@param {type:"string"}
TEACHER_MODEL = "" #@param {type:"string"}

# BATCH_SIZE=0 tự chọn theo VRAM; RESUME_FROM_CHECKPOINT="latest" hoặc đường dẫn checkpoint.
# Colab Secrets: thêm HF_TOKEN (nếu cần) và TEACHER_API_KEY; không dán key vào cell.
# GENERATE_DATASET chỉ bật nếu muốn gọi Teacher thật. Không sinh lại khi đã có đủ train/val.
''', form=True)
    md("""
## 2. Chuẩn bị runtime và thư viện
Kiểm tra GPU và cài dependency nhỏ để đọc dữ liệu. Bộ train GPU chỉ cài sau khi dữ liệu đạt kiểm tra.
Nếu vừa đổi GPU hoặc Colab yêu cầu restart sau cài thư viện, restart rồi chạy lại từ đầu.
Đừng import torch trước cell này. Dữ liệu và checkpoint trên Drive sẽ được dùng lại.
""")
    code('''
import os
import sys
import json
import time
import shutil
import hashlib
import importlib.util
import importlib.metadata
import subprocess
from pathlib import Path

try:
    from google.colab import drive, files, userdata
    IS_COLAB = True
except ImportError:
    IS_COLAB = False

if not RUN_NAME or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in RUN_NAME):
    raise ValueError("RUN_NAME chỉ gồm chữ, số, dấu - hoặc _")
if MAX_SEQ_LENGTH < 512 or EPOCHS < 1 or BATCH_SIZE < 0:
    raise ValueError("Kiểm tra context, epochs và batch size")
if not DRY_RUN:
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Đổi Runtime sang GPU L4/T4/A100 rồi chạy lại, chưa cài thư viện train")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)

runtime_packages = {"yaml": "PyYAML>=6,<7", "jinja2": "Jinja2>=3.1,<4", "dotenv": "python-dotenv>=1,<2",
                    "pydantic": "pydantic>=2.7,<3", "httpx": "httpx>=0.27,<1"}
missing = [package for module, package in runtime_packages.items() if importlib.util.find_spec(module) is None]
if importlib.util.find_spec("pydantic") and int(importlib.metadata.version("pydantic").split(".")[0]) < 2:
    missing.append(runtime_packages["pydantic"])
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
default_workspace = "/content/voice-shopping-standalone" if IS_COLAB else str(Path.cwd() / "data_pipeline/llm_data/outputs/colab-workspace")
WORKSPACE = Path(os.getenv("VOICE_COLAB_WORKSPACE", default_workspace)).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)
if IS_COLAB and USE_DRIVE:
    drive.mount("/content/drive")
    PERSIST_ROOT = Path("/content/drive/MyDrive") / DRIVE_FOLDER
else:
    PERSIST_ROOT = WORKSPACE / "persistent"
    print("Output ở disk runtime; tải ZIP/sao lưu trước khi đóng phiên.")
DATA_DIR = PERSIST_ROOT / "data"
REPORT_DIR = PERSIST_ROOT / "reports"
for directory in (DATA_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
print("Dữ liệu:", DATA_DIR)
print("Kết quả:", PERSIST_ROOT)
if CU_PER_HOUR > 0:
    print("Số giờ tham khảo từ số dư đã nhập:", round(CU_BALANCE_REFERENCE / CU_PER_HOUR, 2))
    print("Đây là ước lượng theo mức đã nhập, không phải số giờ Colab bảo đảm.")
''')

    bundle = {name: (ROOT / name).read_text(encoding="utf-8") for name in BUNDLE_PATHS}
    hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in bundle.items()}
    md("""
## 3. Code và cấu hình đã nhúng sẵn
Cell này tạo các module/schema/prompt bên trong disk tạm của notebook; không tải source từ GitHub.
Prompt vẫn được ghi thành YAML để dùng thống nhất khi sinh dữ liệu/train/eval.
Catalog đã upload trên Drive được ưu tiên; bản catalog nhúng chỉ là điểm bắt đầu để rà dữ liệu.
""")
    code('#@title Khởi tạo code hỗ trợ đã đóng gói — không cần chỉnh sửa\n'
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
from ai_service.llm.prompt_loader import load_tools, resolve_path
from data_pipeline.llm_data.gen_llm_dataset import (
    generate, read_jsonl, validate_sample, training_messages, catalog_issues,
)
from data_pipeline.llm_data.eval_llm import evaluate
from data_pipeline.llm_data.gen_mock_dataset import MOCK_GENERATOR_VERSION, generate_mock_dataset
from shared.schemas import CatalogSummary, TOOL_ARGS_SCHEMA_MAP

CONFIG = yaml.safe_load((WORKSPACE / "data_pipeline/llm_data/pipeline_config.yaml").read_text(encoding="utf-8"))
CONFIG.update(catalog_path=str(DATA_DIR / "catalog_summary.json"), dataset_dir=str(DATA_DIR),
              report_dir=str(REPORT_DIR), output_dir=str(PERSIST_ROOT / "runs"))
CONFIG["dataset"].update(catalog_reviewed=CATALOG_REVIEWED, target_samples=TARGET_SAMPLES)
CONFIG["training"].update(model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH, epochs=EPOCHS,
                           export_merged=EXPORT_MERGED, export_gguf=EXPORT_GGUF)
catalog_path = Path(CONFIG["catalog_path"])
if not catalog_path.exists():
    catalog_path.write_text(BUNDLED_FILES["data_pipeline/catalog_summary.json"], encoding="utf-8")
mode = "dry-run" if DRY_RUN else "debug" if DEBUG else "full"
RUN_DIR = PERSIST_ROOT / "runs" / RUN_NAME / MODEL_NAME.rsplit("/", 1)[-1] / mode
RUN_DIR.mkdir(parents=True, exist_ok=True)
print("Đã nhúng", len(BUNDLED_FILES), "file hỗ trợ. RUN_DIR:", RUN_DIR)
''', form=True)
    md("""
## 4. Đưa dữ liệu vào notebook
**mock (mặc định, không API):** đặt `mock_store.db` hoặc `mock_training_data.zip` trong DATA_DIR.
ZIP được giải nén đúng các file dữ liệu được phép. Nếu chưa có train/val, đọc DB hoặc catalog
để sinh hội thoại tổng hợp có nhãn bằng template; tự loại sản phẩm nghi vấn khỏi bản dùng train.
Đây không phải review thủ công hay dữ liệu hội thoại tự nhiên. Bộ test từ template không chứng minh
chất lượng thực tế. Toàn bộ dữ liệu nguồn và báo cáo lọc được giữ riêng, không sửa DB gốc.

**upload:** chọn `train.jsonl`, `val.jsonl`, `catalog_summary.json` đã rà (khớp các ID trong dataset).
Nếu dữ liệu đã có trên Drive, cell không yêu cầu upload lại. Muốn thay dữ liệu, dùng biến
`FORCE_UPLOAD=True` trong cell này. **drive:** tự đặt ba file vào DATA_DIR đã in phía trên.

**teacher:** có thể upload catalog mới trước, sau đó điền URL/model ở cell 1, thêm
`TEACHER_API_KEY` vào Colab Secrets và bật `GENERATE_DATASET=True`, `CATALOG_REVIEWED=True`.
Đây là lời gọi API có phí riêng; có thể chuẩn bị ở CPU + DRY_RUN rồi mới đổi sang GPU.
""")
    code('''
FORCE_UPLOAD = False
required_inputs = [DATA_DIR / "train.jsonl", DATA_DIR / "val.jsonl"]
MOCK_AUTO_CHECKS_PASSED = False
if DATA_SOURCE == "mock":
    import zipfile
    package = DATA_DIR / "mock_training_data.zip"
    if package.exists() and not all(path.exists() for path in required_inputs):
        allowed = {"train.jsonl", "val.jsonl", "catalog_summary.json", "mock_dataset_report.json"}
        with zipfile.ZipFile(package) as archive:
            if set(archive.namelist()) != allowed:
                raise ValueError("ZIP chỉ được chứa train.jsonl, val.jsonl, catalog_summary.json, mock_dataset_report.json ở thư mục gốc")
            if sum(item.file_size for item in archive.infolist()) > 100_000_000:
                raise ValueError("Gói dataset lớn hơn giới hạn 100 MB")
            for name in allowed:
                (DATA_DIR / name).write_bytes(archive.read(name))
    need_mock_regen = not all(path.exists() for path in required_inputs)
    report_path = DATA_DIR / "mock_dataset_report.json"
    if not need_mock_regen and report_path.exists():
        prev_report = json.loads(report_path.read_text(encoding="utf-8"))
        if prev_report.get("data_origin") == "synthetic_templates" and (
            prev_report.get("generator_version") != MOCK_GENERATOR_VERSION
            or prev_report.get("target_samples") != TARGET_SAMPLES
        ):
            print(f"Phát hiện bản gen_mock_dataset mới ({MOCK_GENERATOR_VERSION}, {TARGET_SAMPLES} mẫu) → tự động sinh lại bộ mock mới...")
            need_mock_regen = True
    if need_mock_regen:
        database = DATA_DIR / "mock_store.db"
        mock_report = generate_mock_dataset(CONFIG, database_path=database if database.exists() else None)
        print("Đã sinh hội thoại tổng hợp:", mock_report["train"], "train /", mock_report["validation"], "validation")
        print("Sản phẩm giữ lại:", mock_report["retained_products"], "/", mock_report["source_products"])
    if report_path.exists():
        mock_report = json.loads(report_path.read_text(encoding="utf-8"))
        MOCK_AUTO_CHECKS_PASSED = mock_report.get("auto_checks_passed") is True
        for name, expected_hash in mock_report.get("sha256", {}).items():
            if name not in {"train.jsonl", "val.jsonl", "catalog_summary.json"}:
                raise ValueError("Report chứa tên file không hợp lệ")
            if hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() != expected_hash:
                raise ValueError("File dữ liệu đã thay đổi sau bước sinh mock; cần tạo lại báo cáo")
if DATA_SOURCE == "upload" and (FORCE_UPLOAD or not all(path.exists() for path in required_inputs)):
    if IS_COLAB:
        allowed = {"train.jsonl", "val.jsonl", "catalog_summary.json"}
        print("Chọn các file dữ liệu. Không upload .env/API key.")
        for name, content in files.upload().items():
            if name not in allowed:
                raise ValueError(f"Chỉ nhận {sorted(allowed)}, không nhận {name}")
            (DATA_DIR / name).write_bytes(content)
    else:
        print("Chưa có dữ liệu; đặt train.jsonl và val.jsonl vào", DATA_DIR)
elif DATA_SOURCE == "teacher" and IS_COLAB and FORCE_UPLOAD:
    for name, content in files.upload().items():
        if name != "catalog_summary.json":
            raise ValueError("Bước này chỉ nhận catalog_summary.json đã rà")
        (DATA_DIR / name).write_bytes(content)
elif DATA_SOURCE not in ("mock", "upload", "drive", "teacher"):
    raise ValueError("DATA_SOURCE không hợp lệ")

CATALOG = CatalogSummary.model_validate_json(catalog_path.read_text(encoding="utf-8"))
suspicions = catalog_issues(CATALOG, CONFIG)
(REPORT_DIR / "catalog_review.json").write_text(json.dumps({"reviewed": CATALOG_REVIEWED,
    "suspicions": suspicions}, ensure_ascii=False, indent=2), encoding="utf-8")
print("Catalog:", len(CATALOG.sample_products), "mẫu;", len(suspicions), "điểm nghi vấn (heuristic).")
for item in suspicions[:5]:
    print(item["product_id"], item["field"], item["label"], "→", item["name"])
print("Báo cáo:", REPORT_DIR / "catalog_review.json")

def get_secret(name, required=False):
    value = os.getenv(name, "")
    if not value and IS_COLAB:
        try:
            value = userdata.get(name) or ""
        except Exception:
            pass
    if required and not value:
        from getpass import getpass
        value = getpass(f"Nhập {name} (không hiển thị): ")
    if required and not value:
        raise ValueError(f"Thiếu {name}")
    return value

if DATA_SOURCE == "teacher" and GENERATE_DATASET:
    if all(path.exists() for path in required_inputs):
        print("Đã có train/val, bỏ qua sinh lại để tránh tốn phí. Dùng RUN_NAME mới và bộ data riêng nếu muốn sinh bộ mới.")
    else:
        if not CATALOG_REVIEWED:
            raise ValueError("B chưa rà catalog; chưa được gọi Teacher để sinh dataset thật")
        if not TEACHER_BASE_URL or not TEACHER_MODEL:
            raise ValueError("Điền TEACHER_BASE_URL và TEACHER_MODEL ở cell 1")
        os.environ["TEACHER_BASE_URL"] = TEACHER_BASE_URL.rstrip("/")
        os.environ["TEACHER_MODEL"] = TEACHER_MODEL
        os.environ["TEACHER_API_KEY"] = get_secret("TEACHER_API_KEY", required=True)
        policies_path = WORKSPACE / "configs/policies.yaml"
        policies = yaml.safe_load(policies_path.read_text(encoding="utf-8"))
        policies["http"]["timeout_seconds"] = 180
        policies_path.write_text(yaml.safe_dump(policies, allow_unicode=True), encoding="utf-8")
        generated_report = await generate(CONFIG)
        print({key: value for key, value in generated_report.items() if key != "catalog_suspicions"})
''')
    md("""
## 5. Kiểm tra dữ liệu trước khi tiêu GPU
Kiểm tra schema, ID/biến thể, nhãn guardrail, nhóm hội thoại và mẫu gần trùng giữa hai tập.
DRY_RUN không tải tokenizer/model. Độ dài token sẽ được kiểm tra sau khi tải tokenizer.
Không có dữ liệu hoặc catalog chưa duyệt thì cell train sẽ dừng, không sinh dữ liệu giả thay thế.
""")
    code('''
DATA_READY = all(path.exists() for path in required_inputs)
rows = {}
if DATA_READY:
    for name in ("train", "val"):
        rows[name] = [validate_sample(row, CATALOG) for row in read_jsonl(DATA_DIR / f"{name}.jsonl")]
        if not rows[name]:
            raise ValueError(f"Tập {name} rỗng")
    for field in ("scenario_id", "id"):
        if {r[field] for r in rows["train"]} & {r[field] for r in rows["val"]}:
            raise ValueError(f"Rò rỉ dữ liệu giữa train/val: {field}")
    from data_pipeline.llm_data.gen_llm_dataset import near_duplicate, user_tokens
    train_tokens = [user_tokens(row) for row in rows["train"]]
    for row in rows["val"]:
        if near_duplicate(row, train_tokens, CONFIG["dataset"]["near_duplicate_threshold"]):
            raise ValueError(f"Mẫu validation gần trùng train: {row['id']}")
    if len(rows["val"]) < CONFIG["dataset"]["min_validation_samples"]:
        raise ValueError("Validation cần tối thiểu 100 mẫu chưa dùng để train")
    expected_tools = {(r["expected"].get("tool_call") or {}).get("name") for r in rows["val"]}
    if not set(TOOL_ARGS_SCHEMA_MAP).issubset(expected_tools):
        raise ValueError("Validation chưa phủ đủ sáu tool")
    print("Số mẫu hợp lệ:", {name: len(value) for name, value in rows.items()})
else:
    print("DATA_READY=False: chưa có train/val. Chưa được train.")
if not DRY_RUN:
    if not DATA_READY:
        missing_files = [str(path) for path in required_inputs if not path.exists()]
        raise FileNotFoundError("Thiếu dữ liệu hội thoại trên Drive: " + ", ".join(missing_files)
            + ". mock_store.db/catalog sản phẩm chưa phải dataset để fine-tune tool calling; cần sinh train/val trước.")
    if not CATALOG_REVIEWED and not MOCK_AUTO_CHECKS_PASSED:
        raise ValueError("Dữ liệu đã có, nhưng cần xác nhận catalog đã rà bằng CATALOG_REVIEWED=True ở cell 1")

dataset_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in [*required_inputs, catalog_path] if path.exists()}
TOOLS = load_tools()
manifest = {"dry_run": DRY_RUN, "debug": DEBUG, "data_ready": DATA_READY,
            "catalog_reviewed": CATALOG_REVIEWED, "config": CONFIG,
            "mock_auto_checks_passed": MOCK_AUTO_CHECKS_PASSED,
            "dataset_sha256": dataset_hashes, "bundle_sha256": BUNDLE_SHA256,
            "python": sys.version}
(RUN_DIR / "preflight.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print("DRY_RUN:", DRY_RUN, "— dữ liệu sẵn sàng:", DATA_READY, "— catalog đã duyệt:", CATALOG_REVIEWED)
''')
    md("""
## 6. Nạp Qwen và chọn batch theo GPU được cấp
T4/VRAM thấp bắt đầu batch 1; L4 có thể batch 2 cho 3B; A100/VRAM lớn có thể batch 4.
Đây là điểm khởi đầu, không bảo đảm không OOM với mọi context. Nếu OOM, restart rồi đặt
BATCH_SIZE=1, giữ kiểm tra context. Không tự đổi model hoặc cắt mất đáp án.
""")
    code('''
if not DRY_RUN:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "unsloth", "trl", "datasets", "accelerate", "bitsandbytes"])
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
    print("GPU thực tế:", gpu_name, "| VRAM:", round(vram_gb, 1), "GB | batch:", actual_batch, "| accumulation:", accumulation)
    signature_data = {"model": MODEL_NAME, "context": MAX_SEQ_LENGTH, "lora_rank": train_config["lora_rank"],
                      "epochs": 1 if DEBUG else EPOCHS, "batch": actual_batch, "accumulation": accumulation,
                      "datasets": dataset_hashes, "bundle": BUNDLE_SHA256}
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    old_manifest = RUN_DIR / "run_manifest.json"
    checkpoint_dir = RUN_DIR / "checkpoints"
    if RESUME_FROM_CHECKPOINT and old_manifest.exists():
        old = json.loads(old_manifest.read_text(encoding="utf-8"))
        if old.get("signature") != signature:
            raise ValueError("Resume khác dữ liệu/model/thông số. Giữ cấu hình cũ hoặc dùng RUN_NAME mới.")
    elif checkpoint_dir.exists() and any(checkpoint_dir.glob("checkpoint-*")):
        raise ValueError('Đã có checkpoint: chọn RESUME_FROM_CHECKPOINT="latest" hoặc đổi RUN_NAME, không ghi đè')

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH,
        dtype=None, load_in_4bit=True, token=get_secret("HF_TOKEN") or None,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=train_config["lora_rank"], lora_alpha=train_config["lora_alpha"],
        target_modules=train_config["target_modules"], lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=CONFIG["seed"],
    )
    manifest.update(signature=signature, gpu=gpu_name, vram_gb=vram_gb,
                    base_model_revision=getattr(model.config, "_commit_hash", None),
                    batch=actual_batch, accumulation=accumulation)
    old_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
else:
    print("DRY_RUN: bỏ qua tải model, chưa dùng GPU để train.")
''')
    md("""
## 7. Chuẩn bị prompt/completion — chỉ học đáp án cuối
Các tool call sai ở lịch sử self-correction không được tính loss. Dùng cùng prompt/schema
như ứng dụng. Nếu mẫu vượt context, báo ID và độ dài để sửa; không âm thầm truncate.
""")
    code('''
if not DRY_RUN:
    datasets = {}
    token_statistics = {}
    for name, source in rows.items():
        selected = source[:train_config["debug_samples"]] if DEBUG else source
        examples, lengths, overflow = [], [], []
        for row in selected:
            messages = training_messages(row, TOOLS)
            length = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
            lengths.append(length)
            if length > MAX_SEQ_LENGTH:
                overflow.append({"id": row["id"], "tokens": length})
            examples.append({"prompt": messages[:-1], "completion": [messages[-1]]})
        if overflow:
            (RUN_DIR / f"{name}_overflow.json").write_text(json.dumps(overflow, indent=2), encoding="utf-8")
            raise ValueError(f"{len(overflow)} mẫu {name} vượt context; xem {name}_overflow.json rồi rút prompt hoặc tăng context")
        token_statistics[name] = {"max": max(lengths), "mean": sum(lengths) / len(lengths)}
        datasets[name] = Dataset.from_list(examples)
    print("Độ dài token:", token_statistics)
    (RUN_DIR / "token_statistics.json").write_text(json.dumps(token_statistics, indent=2), encoding="utf-8")
''')
    md("""
## 8. Chạy debug/train, checkpoint và ETA
DEBUG dùng ba bước. Train thật dùng epochs đã chọn, batch hiệu dụng khoảng tám.
Checkpoint chứa trạng thái optimizer; không xóa checkpoint khi resume.
ETA/CU chỉ là ước lượng từ các bước đã chạy; không bao gồm đầy đủ idle/cài đặt/export.
""")
    code('''
if not DRY_RUN:
    class ProgressCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()
            self.first_step = state.global_step

        def on_log(self, args, state, control, logs=None, **kwargs):
            done = state.global_step - self.first_step
            elapsed = time.perf_counter() - self.started
            progress = {"step": state.global_step, "max_steps": state.max_steps,
                        "elapsed_minutes": elapsed / 60, "logs": logs or {}}
            if done:
                progress["eta_minutes"] = elapsed / done * (state.max_steps - state.global_step) / 60
            if CU_PER_HOUR > 0:
                progress["estimated_training_cu"] = elapsed / 3600 * CU_PER_HOUR
            (RUN_DIR / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
            print({key: round(value, 2) if isinstance(value, float) else value
                   for key, value in progress.items() if key != "logs"})

    args = SFTConfig(
        output_dir=str(RUN_DIR / "checkpoints"),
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
    trainer = SFTTrainer(model=model, processing_class=tokenizer, args=args,
                         train_dataset=datasets["train"], eval_dataset=datasets["val"],
                         callbacks=[ProgressCallback()])
    resume = RESUME_FROM_CHECKPOINT or None
    if resume == "latest":
        resume = get_last_checkpoint(str(RUN_DIR / "checkpoints")) if (RUN_DIR / "checkpoints").exists() else None
        if resume is None:
            raise FileNotFoundError("Không có checkpoint để resume; bỏ trống RESUME_FROM_CHECKPOINT cho lần đầu")
    if resume and not Path(resume).exists():
        raise FileNotFoundError(resume)
    started_training = time.perf_counter()
    try:
        train_result = trainer.train(resume_from_checkpoint=resume)
    except BaseException:
        # Log vẫn được giữ nếu người dùng dừng hoặc GPU hết bộ nhớ.
        (RUN_DIR / "training_log.json").write_text(json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    training_seconds = time.perf_counter() - started_training
    trainer.save_state()
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    model.save_pretrained(str(RUN_DIR / "final_adapter"))
    tokenizer.save_pretrained(str(RUN_DIR / "final_adapter"))
    (RUN_DIR / "training_log.json").write_text(json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2), encoding="utf-8")
    (RUN_DIR / "packages.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    print("Đã lưu adapter/tokenizer:", RUN_DIR / "final_adapter")
    print("Thời gian train thực tế:", round(training_seconds / 60, 2), "phút")
''')
    md("""
## 9. Đánh giá model ngay trong notebook
Không cần dựng API để xem chỉ số trên Colab. Debug chỉ chấm ít mẫu và luôn có `passed=false`.
Train thật chấm toàn bộ validation, gồm sửa lỗi và phát lại quyết định Guardrail.
Kết quả Colab không thay thế kiểm thử Harness hoặc độ trễ endpoint host demo; trước tích hợp
vẫn chạy eval_llm.py với endpoint thực tế. Không dùng eval loss để tuyên bố đã đạt quality gate.
Validation do template sinh được ghi `independent_validation=false`, không chứng nhận quality gate thực tế.
""")
    code('''
if not DRY_RUN:
    FastLanguageModel.for_inference(model)

    class NotebookModel:
        model = MODEL_NAME
        base_url = "colab-local"

        async def complete(self, messages):
            inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
            if inputs.shape[-1] + CONFIG["training"].get("eval_max_tokens", 256) > MAX_SEQ_LENGTH:
                raise ValueError("Prompt eval + chỗ cho đáp án vượt context; cần tăng context hoặc rút prompt")
            with torch.inference_mode():
                result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        max_new_tokens=CONFIG["training"].get("eval_max_tokens", 256),
                                        do_sample=False, pad_token_id=tokenizer.eos_token_id)
            return tokenizer.decode(result[0, inputs.shape[-1]:], skip_special_tokens=True)

    colab_report = await evaluate(CONFIG, DATA_DIR / "val.jsonl",
                                  limit=train_config["debug_samples"] if DEBUG else None,
                                  client=NotebookModel())
    colab_report["measurement_environment"] = "Colab GPU; not the deployed endpoint"
    (RUN_DIR / "colab_eval_report.json").write_text(json.dumps(colab_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in colab_report.items() if key != "details"}, ensure_ascii=False, indent=2))
''')
    md("""
## 10. Xuất model và tải kết quả
Adapter luôn được lưu trước eval/export. `EXPORT_MERGED=True` xuất bản 16-bit cho vLLM;
`EXPORT_GGUF=True` xuất q4_k_m cho Ollama (có thể cần tải/build llama.cpp và thêm RAM/disk).
ZIP nhẹ chứa adapter, tokenizer, log, báo cáo và cấu hình; không gom model lớn/checkpoint.
ZIP dataset riêng giúp đem train/val/catalog về máy. Checkpoint trên Drive dùng để resume.
""")
    code('''
if not DRY_RUN:
    import zipfile
    archive = RUN_DIR / "adapter_and_logs.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as packed:
        for path in (RUN_DIR / "final_adapter").rglob("*"):
            if path.is_file():
                packed.write(path, path.relative_to(RUN_DIR))
        for name in ("preflight.json", "run_manifest.json", "progress.json", "training_log.json", "packages.txt",
                     "token_statistics.json", "train_results.json", "eval_results.json", "colab_eval_report.json"):
            if (RUN_DIR / name).exists():
                packed.write(RUN_DIR / name, name)
    dataset_archive = RUN_DIR / "dataset_and_catalog.zip"
    with zipfile.ZipFile(dataset_archive, "w", compression=zipfile.ZIP_DEFLATED) as packed:
        for path in [*required_inputs, catalog_path]:
            packed.write(path, path.name)
    print("Adapter + log:", archive)
    print("Dataset + catalog:", dataset_archive)
    print("Checkpoint để resume:", RUN_DIR / "checkpoints")
    # Đóng ZIP trước để vẫn có adapter/log nếu bước chuyển định dạng lớn bị lỗi.
    if not DEBUG and EXPORT_MERGED:
        model.save_pretrained_merged(str(RUN_DIR / "merged_model"), tokenizer, save_method="merged_16bit")
    if not DEBUG and EXPORT_GGUF:
        model.save_pretrained_gguf(str(RUN_DIR / "gguf"), tokenizer, quantization_method="q4_k_m")
    if IS_COLAB and DOWNLOAD_ZIP:
        files.download(str(archive))
        files.download(str(dataset_archive))
else:
    print("DRY_RUN kết thúc; chưa train, chưa đạt quality gate. DATA_READY =", DATA_READY)
print("Khi đã lưu/tải đủ kết quả: Runtime → Disconnect and delete runtime để ngừng tiêu GPU.")
''')
    md("""
## Lấy model về ứng dụng
- `final_adapter/` cần base model tương ứng. `merged_model/` dùng vLLM; GGUF dùng Ollama.
- Giữ tokenizer/chat template, `run_manifest.json`, `packages.txt` và hash dataset cùng model.
- Chạy lại đánh giá trên endpoint host thật rồi mới tích hợp; báo cáo `colab-local` không được
  dùng để giả làm báo cáo endpoint. Duy trì PIN/hủy đơn bằng code Harness.
- Nếu chưa có dataset/corrected catalog, dùng chế độ chuẩn bị; tăng GPU/credit không sửa được nhãn dữ liệu.

Tài liệu: [Colab FAQ](https://research.google.com/colaboratory/faq.html),
[Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md),
[TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer).
""")
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "finetune_qwen.ipynb", "provenance": []},
        "voice_shopping": {"standalone": True, "bundle_sha256": hashes},
    }
    nbformat.validate(notebook)
    for index, cell in enumerate(cells):
        if cell.cell_type == "code":
            compile(cell.source, f"notebook-cell-{index}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    destination = ROOT / "data_pipeline/llm_data/finetune_qwen.ipynb"
    nbformat.write(notebook, destination)
    print(f"Created standalone notebook: {len(cells)} cells, {destination.stat().st_size} bytes")
    return destination


if __name__ == "__main__":
    build()

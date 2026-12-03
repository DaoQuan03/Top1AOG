"""
modal_app.py
Triển khai Voice Shopping Agent (Agent Harness) lên Modal.com GPU T4:
- LLM: Qwen2.5-3B-Instruct fine-tuned (GGUF Q4_K_M) qua Ollama (100% GPU T4, keep_alive=15m)
- ASR: vinai/PhoWhisper-small (CTranslate2 float16 GPU, ~120–250 ms)
- TTS: Edge-TTS vi-VN-HoaiMyNeural (có disk cache + timeout 4s)
- Store & UI: server.py (FastAPI + SQLite FTS5 + Frontend SPA)
- URL cố định: https://<modal-workspace>--voice-shopping.modal.run
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

import modal

app = modal.App("voice-shopping-agent")

PHOWHISPER_DIR = "/models/phowhisper-small-ct2-fp16"


def _wait_for_ollama(timeout_sec: int = 30) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2):
                return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Ollama server không phản hồi sau 30 giây.")


def bake_models() -> None:
    """Tải và đóng gói sẵn Qwen 3B (Ollama) + PhoWhisper-small CT2 (float16) vào Image."""
    import ctranslate2
    from huggingface_hub import hf_hub_download
    from transformers import AutoFeatureExtractor, AutoTokenizer

    # 1. Tải GGUF Qwen 3B fine-tuned & nạp sẵn vào kho Ollama (/root/.ollama)
    gguf_dir = "/models/gguf"
    os.makedirs(gguf_dir, exist_ok=True)
    gguf_path = hf_hub_download(
        repo_id="manhha2502/voice-shopping-qwen-3b-gguf",
        filename="voice-shopping-qwen-q4_k_m.gguf",
        local_dir=gguf_dir,
    )
    modelfile_path = os.path.join(gguf_dir, "Modelfile")
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(
            f"FROM {gguf_path}\n"
            "PARAMETER temperature 0\n"
            "PARAMETER num_ctx 4096\n"
        )

    proc = subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_ollama(30)
        subprocess.run(
            ["ollama", "create", "voice-shopping-qwen", "-f", modelfile_path],
            check=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    # Dọn bản GGUF tạm sau khi Ollama đã sao chép blob vào /root/.ollama (giảm ~2 GB image)
    shutil.rmtree(gguf_dir, ignore_errors=True)

    # 2. Convert vinai/PhoWhisper-small -> CTranslate2 float16 cho GPU T4
    os.makedirs(PHOWHISPER_DIR, exist_ok=True)
    ctranslate2.converters.TransformersConverter("vinai/PhoWhisper-small").convert(
        PHOWHISPER_DIR,
        quantization="float16",
        force=True,
    )
    AutoTokenizer.from_pretrained("vinai/PhoWhisper-small", use_fast=True).save_pretrained(PHOWHISPER_DIR)
    AutoFeatureExtractor.from_pretrained("vinai/PhoWhisper-small").save_pretrained(PHOWHISPER_DIR)

    # Dọn cache HuggingFace trung gian để giữ image gọn, giảm thời gian Cold Start
    shutil.rmtree("/root/.cache/huggingface", ignore_errors=True)


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ffmpeg", "git", "zstd", "ca-certificates")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .pip_install_from_requirements("requirements.txt")
    .pip_install(
        "huggingface_hub",
        "nvidia-cublas-cu12",
        "nvidia-cudnn-cu12",
        "transformers",
        "sentencepiece",
    )
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    # Đăng ký libcublas/libcudnn vào ldconfig ngay lúc build để ctranslate2 CUDA nạp được trong cùng tiến trình
    .run_commands(
        "python -c 'import nvidia.cublas.lib, nvidia.cudnn.lib; "
        "p = list(nvidia.cublas.lib.__path__) + list(nvidia.cudnn.lib.__path__); "
        'open("/etc/ld.so.conf.d/cuda_py.conf", "w").write(chr(10).join(p) + chr(10))\' '
        "&& ldconfig"
    )
    .run_function(bake_models, memory=8192, timeout=1200)
    .add_local_dir(
        ".",
        remote_path="/app",
        ignore=modal.FilePatternMatcher.from_file(".modalignore"),
    )
)


@app.cls(
    image=image,
    gpu="T4",
    cpu=2.0,
    memory=12288,            # 12 GB RAM
    min_containers=0,        # Tự ngủ khi rảnh để tiết kiệm $30 credit/tháng
    max_containers=1,        # Khóa 1 container để bảo vệ phiên SQLite
    scaledown_window=600,    # Giữ ấm 10 phút sau lượt tương tác cuối
    timeout=300,
)
@modal.concurrent(max_inputs=10)
class VoiceShoppingService:
    @modal.enter()
    def startup(self) -> None:
        os.chdir("/app")
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")

        # Cấu hình đúng biến môi trường mà ai_service/llm/client.py và vad_asr.py đọc
        os.environ["LLM_BASE_URL"] = "http://127.0.0.1:11434/v1"
        os.environ["LLM_MODEL"] = "voice-shopping-qwen"
        os.environ["LLM_API_KEY"] = "ollama"
        os.environ["AGENT_MODE"] = "harness"
        os.environ["ASR_DEVICE"] = "cuda"
        os.environ["ASR_MODEL_NAME"] = PHOWHISPER_DIR
        os.environ["ASR_COMPUTE_TYPE"] = "float16"
        # Dùng Google Vietnamese TTS (MP3 thật + disk cache 0 ms, không bị Microsoft chặn IP cloud như Edge-TTS)
        os.environ["TTS_ENABLED"] = "1"
        os.environ["TTS_PROVIDER"] = "gtts"
        os.environ["OLLAMA_KEEP_ALIVE"] = "15m"

        # 1. Khởi chạy Ollama server ngầm trên GPU T4
        self.ollama_proc = subprocess.Popen(
            ["ollama", "serve"],
            env=os.environ.copy(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _wait_for_ollama(30)

        # 2. Warm-up Qwen 3B vào VRAM T4 (num_predict=1 để chỉ nạp trọng số, không sinh dài gây timeout 60s)
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps(
                {
                    "model": "voice-shopping-qwen",
                    "prompt": "hi",
                    "stream": False,
                    "keep_alive": "15m",
                    "options": {"num_predict": 1},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            t_w = time.perf_counter()
            with urllib.request.urlopen(req, timeout=90):
                pass
            print(f"[OK] Ollama Qwen 3B warm-up done in {time.perf_counter() - t_w:.1f}s.", flush=True)
        except Exception as exc:
            print(f"[WARN] Ollama warm-up failed: {exc}", flush=True)

        # 3. Warm-up PhoWhisper-small CT2 float16 vào VRAM T4
        try:
            from ai_service.voice.vad_asr import get_asr_service

            get_asr_service()._get_model()
            print("[OK] PhoWhisper-small CT2 float16 loaded on CUDA T4.", flush=True)
        except Exception as exc:
            print(f"[WARN] ASR warm-up failed: {exc}", flush=True)

    @modal.exit()
    def shutdown(self) -> None:
        if hasattr(self, "ollama_proc") and self.ollama_proc:
            self.ollama_proc.terminate()
            try:
                self.ollama_proc.wait(timeout=10)
            except Exception:
                self.ollama_proc.kill()

    @modal.asgi_app(label="voice-shopping")
    def web(self):
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        from server import app as fastapi_app

        return fastapi_app

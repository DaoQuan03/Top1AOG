# ==============================================================================
# Dockerfile — Voice Shopping Agent (Single Container for Hugging Face Spaces)
# Hardware target: 2 vCPU, 16 GB RAM, Port 7860, Non-root User (uid 1000)
# ==============================================================================
FROM python:3.11-slim

# 1. Cài gói hệ thống cần thiết: ffmpeg (audio/webm), libgomp1 (OpenMP cho CTranslate2 & llama.cpp), libsndfile1
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgomp1 \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Tạo non-root user uid 1000 theo chuẩn bảo mật Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

# 3. Cài thư viện Python + prebuilt CPU wheel của llama-cpp-python (tránh compile C++ tốn thời gian)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt \
    && pip install --no-cache-dir llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# 4. Copy mã nguồn & cấp toàn quyền sở hữu cho user 1000 (SQLite DB + WAL + cache)
COPY --chown=user:user . /app
RUN mkdir -p /home/user/.cache/huggingface /tmp/tts_cache \
    && chown -R user:user /home/user /tmp/tts_cache /app

# 5. Chuyển sang user 1000 TRƯỚC khi pre-cache model để cache nằm đúng /home/user/.cache/huggingface
USER user

ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    TTS_CACHE_DIR=/tmp/tts_cache \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    ASR_DEVICE=cpu \
    ASR_MODEL_NAME=small \
    ASR_COMPUTE_TYPE=int8 \
    ASR_CPU_THREADS=2 \
    LLM_THREADS=2 \
    LLM_GPU_LAYERS=0 \
    AGENT_MODE=auto

# 6. Pre-cache faster-whisper small ngay lúc build image để tránh Startup Timeout trên HF Spaces
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860}"]

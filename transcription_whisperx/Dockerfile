# V1
# # --- Stage 1: Builder ---
# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS builder

# ENV DEBIAN_FRONTEND=noninteractive
# WORKDIR /app

# RUN apt-get update && apt-get install -y \
#     git \
#     ffmpeg \
#     libsndfile1 \
#     sox \
#     python3 \
#     python3-pip \
#     python3-distutils \
#     && apt-get clean && rm -rf /var/lib/apt/lists/*

# RUN python3 -m pip install --upgrade pip

# COPY requirements.txt .

# RUN pip wheel --wheel-dir=/wheels \
#     torch==2.2.0+cu121 torchaudio==2.2.0+cu121 \
#     --index-url https://download.pytorch.org/whl/cu121

# RUN pip wheel --wheel-dir=/wheels -r requirements.txt

# # --- Stage 2: Runtime Image ---
# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS runner

# ENV DEBIAN_FRONTEND=noninteractive
# WORKDIR /app

# RUN apt-get update && apt-get install -y --no-install-recommends \
#     python3 \
#     python3-pip \
#     ffmpeg \
#     libsndfile1 \
#     && apt-get clean && rm -rf /var/lib/apt/lists/*

# RUN python3 -m pip install --upgrade pip
# COPY --from=builder /wheels /wheels
# COPY requirements.txt .
# RUN pip install --no-cache-dir --find-links=/wheels -r requirements.txt && \
#     rm -rf /wheels
# COPY transcribe_whisperx/transcribe_whisperx.py /app/transcribe_whisperx.py

# EXPOSE 8000
# CMD ["uvicorn", "transcribe_whisperx:app", "--host", "0.0.0.0", "--port", "8000"]


# V2
# --- Stage 1: Builder for CUDA wheels only ---
# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS builder_cuda

# WORKDIR /app
# RUN apt-get update && apt-get install -y python3 python3-pip python3-distutils

# RUN python3 -m pip install --upgrade pip

# RUN pip wheel --wheel-dir=/wheels_cuda \
#     --index-url https://download.pytorch.org/whl/cu121 \
#     torch==2.2.0+cu121 torchaudio==2.2.0+cu121


# # --- Stage 2: Builder for other dependencies ---
# FROM builder_cuda AS builder_other

# COPY requirements.txt .

# RUN pip wheel --wheel-dir=/wheels_other \
#     --no-deps -r requirements.txt


# # --- Stage 3: Runtime ---
# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS runtime

# WORKDIR /app
# RUN apt-get update && apt-get install -y python3 python3-pip ffmpeg libsndfile1 && apt-get clean

# COPY --from=builder_cuda /wheels_cuda /wheels
# COPY --from=builder_other /wheels_other /wheels

# COPY requirements.txt .

# RUN python3 -m pip install --upgrade pip && \
#     pip install --no-cache-dir --find-links=/wheels -r requirements.txt && \
#     rm -rf /wheels

# COPY transcribe_whisperx/transcribe_whisperx.py /app/transcribe_whisperx.py

# EXPOSE 8000
# CMD ["uvicorn", "transcribe_whisperx:app", "--host", "0.0.0.0", "--port", "8000"]

# V3
# --- Stage 1: Build torch+torchaudio wheels ---
# FROM FROM python:3.10-slim AS builder

# RUN apt-get update && apt-get install -y python3 python3-pip python3-distutils
# RUN python3 -m pip install --upgrade pip

# RUN pip wheel --wheel-dir=/wheels \
#     --index-url https://download.pytorch.org/whl/cu121 \
#     torch==2.2.0+cu121 torchaudio==2.2.0+cu121

# # --- Stage 2: Runtime image ---
# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS runtime

# WORKDIR /app
# RUN apt-get update && apt-get install -y python3 python3-pip ffmpeg libsndfile1 && apt-get clean

# # Copy your app code
# COPY transcribe_whisperx/transcribe_whisperx.py .
# COPY requirements.txt .

# # Install torch + torchaudio only (from pre-built wheels)
# COPY --from=builder /wheels /wheels
# RUN python3 -m pip install --upgrade pip && \
#     pip install --no-cache-dir --find-links=/wheels torch torchaudio && \
#     rm -rf /wheels

# # Runtime startup: install rest of dependencies (e.g., faster-whisper etc.)
# CMD pip install -r requirements.txt && \
#     uvicorn transcribe_whisperx:app --host 0.0.0.0 --port 8000

# # V4
# # --- Stage 1: Builder ---
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 python3-pip ffmpeg libsndfile1 sox && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

COPY transcribe_whisperx/transcribe_whisperx.py .
COPY requirements.txt .

CMD pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    uvicorn transcribe_whisperx:app --host 0.0.0.0 --port 8000
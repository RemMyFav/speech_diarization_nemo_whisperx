# diarization_nemo/Dockerfile
# V5 pip install everything after to minimize image size, 1.09GB, drop numpy from requirements
FROM nvidia/cuda:12.4.0-base-ubuntu22.04

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies for building
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    g++ \
    gcc \
    ffmpeg \
    libsndfile1 \
    python3.10 \
    python3.10-dev \
    python3-pip \
    sox build-essential \
    && apt-get clean && rm -rf /var/lib/apt/lists/*
    
# Copy requirements and source code
COPY requirements.txt .
COPY diarize_nemo diarize_nemo

RUN pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir numpy==1.26.4 typing-extensions

EXPOSE 8000

CMD pip install --no-cache-dir -r requirements.txt && \
    uvicorn diarize_nemo.diarize_nemo:app --host 0.0.0.0 --port 8000


# # diarization_nemo/Dockerfile

# # --- Stage 1: Builder ---
# FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04 AS builder

# ENV DEBIAN_FRONTEND=noninteractive
# WORKDIR /app

# # Install dependencies for building
# RUN apt-get update && apt-get install -y \
#     git \
#     g++ \
#     gcc \
#     ffmpeg \
#     libsndfile1 \
#     python3.10 \
#     python3-pip \
#     sox \
#     && apt-get clean && rm -rf /var/lib/apt/lists/*

# # build wheels
# COPY pyproject.toml requirements.txt ./

# # apparently one of the packages require a few installed packages
# RUN pip install --no-cache-dir numpy==1.26.4
# RUN pip install --no-cache-dir typing-extensions

# RUN pip wheel --no-cache-dir --wheel-dir wheels -r requirements.txt

# COPY diarize_nemo diarize_nemo
# RUN pip wheel --no-cache-dir --wheel-dir wheels .


# # --- Stage 2: Runtime Image ---
# FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04 AS runner

# ENV DEBIAN_FRONTEND=noninteractive
# WORKDIR /app

# # Install runtime system dependencies
# RUN apt-get update && apt-get install -y \
#     python3 \
#     python3-pip \
#     ffmpeg \
#     libsndfile1 \
#     sox \
#     && apt-get clean && rm -rf /var/lib/apt/lists/*

# # Copy wheels and install them using pip with proper resolution
# COPY --from=builder /app/wheels /wheels
# COPY --from=builder /app/requirements.txt /app/requirements.txt

# RUN pip install --no-cache-dir --no-index --find-links=/wheels -r /app/requirements.txt && \
#     rm -rf /wheels
    
# # Copy the actual source code
# COPY --from=builder /app/diarize_nemo /app/diarize_nemo

# EXPOSE 8000

# CMD ["uvicorn", "diarize_nemo.diarize_nemo:app", "--host", "0.0.0.0", "--port", "8000"]




# # diarization_nemo/Dockerfile  current

# # --- Stage 1: Builder ---
# FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04 AS builder

# ENV DEBIAN_FRONTEND=noninteractive
# WORKDIR /app

# # Install dependencies for building
# RUN apt-get update && apt-get install -y \
#     git \
#     g++ \
#     gcc \
#     ffmpeg \
#     libsndfile1 \
#     python3.10 \
#     python3-pip \
#     python3.10-venv \
#     && apt-get clean && rm -rf /var/lib/apt/lists/*

# # Set up virtual environment
# RUN python3.10 -m venv /app/venv
# ENV PATH="/app/venv/bin:$PATH"

# # Copy requirements
# COPY requirements.txt .
# COPY diarize_nemo diarize_nemo

# # Install Python dependencies
# RUN pip install --no-cache-dir --upgrade pip \
#  && pip install --no-cache-dir -r requirements.txt

# # --- Stage 2: Runtime Image ---
# FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04 AS runner

# ENV DEBIAN_FRONTEND=noninteractive
# ENV PATH="/app/venv/bin:$PATH"

# WORKDIR /app

# # Install runtime system dependencies
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     python3 \
#     ffmpeg \
#     libsndfile1 \
#     && apt-get clean && rm -rf /var/lib/apt/lists/*

# # Copy virtual environment and code
# COPY --from=builder /app/venv /app/venv
# COPY --from=builder /app/diarize_nemo /app/diarize_nemo

# EXPOSE 8000

# CMD ["uvicorn", "diarize_nemo.diarize_nemo:app", "--host", "0.0.0.0", "--port", "8000"]



# FROM python:3.10-slim

# WORKDIR /app

# # Install system dependencies
# RUN apt-get update && apt-get install -y \
#     git \
#     g++ \
#     gcc \
#     ffmpeg \
#     libsndfile1 \
#     && rm -rf /var/lib/apt/lists/*
    
    

# # Set up virtual environment
# RUN python3 -m venv /app/venv
# ENV PATH="/app/venv/bin:$PATH"
    
# # installing required package after moving into venv

# # Copy diarization code
# COPY diarize_nemo.py .
# COPY helpers.py .

# # Copy Python requirements
# COPY requirements.txt requirements.txt

# # Install Python packages
# RUN pip install --no-cache-dir --upgrade pip \
#  && pip install --no-cache-dir -r requirements.txt


# # Expose if you're running an API (adjust/remove if not)
# EXPOSE 8000

# # If you're serving with uvicorn (adjust module name as needed)
# CMD ["uvicorn", "diarize_nemo:app", "--host", "0.0.0.0", "--port", "8000"]

# V3 working version without .sh file in image to export env variables

# api_gateway/Dockerfile

# Builder
FROM python:3.10-slim as builder

# Install OS dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# build wheels
COPY pyproject.toml requirements.txt ./
RUN pip wheel --no-cache-dir --wheel-dir wheels -r requirements.txt

COPY api_gateway api_gateway
RUN pip wheel --no-cache-dir --wheel-dir wheels .

# Runner
FROM python:3.10-slim as runner

WORKDIR /app

# Copy wheels and install them using pip with proper resolution
COPY --from=builder /app/wheels /wheels
COPY --from=builder /app/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --no-index --find-links=/wheels -r /app/requirements.txt && \
    rm -rf /wheels

# Copy the actual source code
COPY --from=builder /app/api_gateway /app/api_gateway


EXPOSE 8080

CMD ["uvicorn", "api_gateway.main:app", "--host", "0.0.0.0", "--port", "8080"]



# # api_gateway/Dockerfile

# FROM python:3.10-slim

# WORKDIR /app

# # Install OS dependencies
# RUN apt-get update && apt-get install -y \
#     gcc \
#     libsndfile1 \
#     && rm -rf /var/lib/apt/lists/*

# # Copy only requirements to leverage Docker cache
# COPY requirements.txt requirements.txt
# COPY helpers.py .
# COPY main.py .

# RUN pip install --no-cache-dir --upgrade pip \
#  && pip install --no-cache-dir -r requirements.txt

# EXPOSE 8000

# CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]



# # api_gateway/Dockerfile

# # Builder
# FROM python:3.10-slim as builder

# # Install OS dependencies
# RUN apt-get update && apt-get install -y \
#     gcc \
#     libsndfile1 \
#     && rm -rf /var/lib/apt/lists/*

# WORKDIR /app

# # build wheels
# COPY pyproject.toml requirements.txt ./
# RUN pip wheel --no-cache-dir --wheel-dir wheels -r requirements.txt

# COPY api_gateway api_gateway
# RUN pip wheel --no-cache-dir --wheel-dir wheels .

# COPY config config
# COPY export_env.sh export_env.sh

# # Runner
# FROM python:3.10-slim as runner

# WORKDIR /app

# # Copy wheels and install them using pip with proper resolution
# COPY --from=builder /app/wheels /wheels
# COPY --from=builder /app/requirements.txt /app/requirements.txt

# RUN pip install --no-cache-dir --no-index --find-links=/wheels -r /app/requirements.txt && \
#     rm -rf /wheels

# # Copy the actual source code
# COPY --from=builder /app/api_gateway /app/api_gateway

# COPY --from=builder /app/config /app/config
# COPY --from=builder /app/export_env.sh /app/export_env.sh
# RUN chmod +x /app/export_env.sh


# EXPOSE 8080

# # run the export env script
# ENTRYPOINT ["/app/export_env.sh"]
# CMD ["uvicorn", "api_gateway.main:app", "--host", "0.0.0.0", "--port", "8080"]

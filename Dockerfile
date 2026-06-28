# ── BEFORE: FROM python:3.10-slim  (no CUDA — GPU invisible to container)
# ── AFTER:  PyTorch official image with CUDA 11.8 pre-installed
#
# This single line change is why CUDA showed "not available" every run.
# pytorch/pytorch:2.2.2-cuda11.8-cudnn8-runtime already contains:
#   - Python 3.10
#   - torch 2.2.2 (CUDA build)
#   - CUDA 11.8 runtime + cuDNN 8
# So the container can actually see and use the Azure GPU.

FROM pytorch/pytorch:2.2.2-cuda11.8-cudnn8-runtime

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
# Note: torch and torchaudio are already in the base image — requirements.txt
# no longer installs them to avoid overwriting the CUDA build with a CPU build.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir uvicorn[standard] fastapi python-multipart aiofiles

# Copy project files
COPY src/ ./src/
COPY frontend/ ./frontend/

# Copy and configure the entrypoint script
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Create runtime directories
RUN mkdir -p input outputs

# Expose FastAPI port
EXPOSE 8000

ENTRYPOINT ["/entrypoint.sh"]
CMD ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8000"]
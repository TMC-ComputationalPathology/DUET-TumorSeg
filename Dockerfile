# Squamous OSCC segmentation - evaluation pipeline (ResNet34-UNet + UNI2-h ViT-Adapter)
#
# CUDA 12.6 toolkit (with nvcc) to match torch==2.13.0+cu126 and to compile
# the MultiScaleDeformableAttention op. Runs on host drivers >= 525.
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Python 3.12 (Ubuntu 24.04 default) + headers/compiler for the CUDA op,
# ninja for faster op builds, libgl1/libglib2.0-0 needed by opencv-python.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev \
        build-essential ninja-build \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04 blocks system-wide pip installs, so use a virtual environment.
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# 1. Python packages (cached layer: only rebuilt when requirements.txt changes)
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel \
    && pip install -r requirements.txt

# 2. Compile the deformable-attention op.
#    docker build has no GPU, so FORCE_CUDA=1 tells setup.py to compile anyway,
#    and TORCH_CUDA_ARCH_LIST names the GPU generations to compile for
#    (V100 7.0, T4 7.5, A100 8.0, RTX30/A40 8.6, RTX40/L40S 8.9, H100 9.0, +PTX fallback).
ARG BUILD_UNI2=1
ENV FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX"
COPY uni_utils/ops /app/uni_utils/ops
RUN if [ "$BUILD_UNI2" = "1" ]; then \
        cd /app/uni_utils/ops && pip install --no-build-isolation . ; \
    else \
        echo "Skipping UNI2 deformable-attention op (BUILD_UNI2=$BUILD_UNI2)"; \
    fi

# 3. Pipeline code, configs and parity reference
COPY . /app

# Model weights, UNI2-h weights, slide CSVs and outputs are mounted at run time.
CMD ["python", "run.py", "--help"]

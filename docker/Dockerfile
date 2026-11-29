# Multi-arch training image (linux/arm64 for DGX Spark, linux/amd64 for cloud GPUs).
#   docker buildx build --platform linux/arm64,linux/amd64 -f docker/Dockerfile -t <registry>/tcelm:0.1 --push .
# Base: NGC PyTorch 26.11 (multi-arch index digest below; PyTorch 2.15.0a0, CUDA 13.5, sm_121 support).
# NOTE (DECISIONS.md D-003): the Spark validation in this repo ran in a venv with pip torch 2.14.0+cu130
# (requirements.lock) because the agent could not access the Docker daemon. Build this image and run
# `scripts/cloud_preflight.sh` (tests T1-T4 + throughput) inside it before using it for main runs.
ARG BASE=nvcr.io/nvidia/pytorch:26.11-py3@sha256:0d31ce7e80cda1b1f07357004530a2f41d6754a6ddae28af508134c63c59fe0b
FROM ${BASE}

ENV PIP_NO_CACHE_DIR=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Pinned project dependencies (same versions as requirements.lock; torch comes from the base image).
RUN pip install \
      flash-linear-attention==0.6.0 fla-core==0.6.0 \
      transformers==5.23.0 tokenizers==0.23.3 huggingface_hub==2.5.0 safetensors==0.8.0 \
      datasets==5.2.0 pyarrow==26.0.1 lm-eval==0.4.13 accelerate==1.16.0 \
      xxhash==4.1.0 pyyaml==6.0.4 einops==0.8.2 matplotlib==3.11.2 pytest==9.2.0 \
 && apt-get update && apt-get install -y --no-install-recommends rclone fio && rm -rf /var/lib/apt/lists/*
# nccl-tests for scripts/cloud_preflight.sh (all_reduce_perf)
RUN git clone --depth 1 https://github.com/NVIDIA/nccl-tests /opt/nccl-tests \
 && make -C /opt/nccl-tests -j"$(nproc)" MPI=0 CUDA_HOME=/usr/local/cuda \
 && ln -s /opt/nccl-tests/build/all_reduce_perf /usr/local/bin/all_reduce_perf

WORKDIR /workspace/tcelm
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests
RUN pip install -e . && python -c "import tcelm, fla, transformers; print('ok')"
# The launch script records this (set at build time: --build-arg IMAGE_TAG=...)
ARG IMAGE_TAG=unset
RUN echo "${IMAGE_TAG}" > /etc/tcelm_image_tag
ENV IN_CONTAINER=1

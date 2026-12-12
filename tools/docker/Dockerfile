# Critic image: training, evaluation and analysis of the value critics (open-badger:dev).

FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

ARG LEROBOT_COMMIT=a4f15bf347dee7eb8a8c5f4a70a37f476b091113
ENV LEROBOT_ROOT=/opt/lerobot

WORKDIR /workspace/open-badger

# Install operating-system tools needed for Python development and pulling
# upstream model/data artifacts. GPU drivers remain provided by the host.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        build-essential \
        git \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Keep project packages out of Ubuntu's externally managed system Python.
RUN python3 -m venv "$VIRTUAL_ENV"

# LeRobot at a pinned commit supplies the dataset reader (LeRobotDataset); Open Badger does not use its policies.
RUN git clone https://github.com/allenai/lerobot.git "$LEROBOT_ROOT" \
    && git -C "$LEROBOT_ROOT" checkout "$LEROBOT_COMMIT"

# Keep the upstream dependency layer independent from Open Badger source edits.
RUN python3 -m pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -e "$LEROBOT_ROOT[dataset]"

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/

# Install Open Badger and all current development/training extras. The extra
# PyTorch index supplies the CUDA-compatible wheels declared in pyproject.toml.
RUN python3 -m pip install --upgrade pip setuptools \
    && python3 -m pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -e ".[dev,training,model,data,logging,analysis]"

# TorchCodec's FFmpeg 6 decoder needs the FFmpeg and shared Python libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

CMD ["bash"]

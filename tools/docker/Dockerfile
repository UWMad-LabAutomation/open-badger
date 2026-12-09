# Development image for Open Badger's initial model/PyTorch workflow.

FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

ARG LEROBOT_COMMIT=a4f15bf347dee7eb8a8c5f4a70a37f476b091113
ENV LEROBOT_ROOT=/opt/lerobot
ENV YAM_ABC_ROOT=/opt/yam-abc-reproduce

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

# Keep the YAM GUI/runtime source available at the same commit used by the
# collection launcher. Its Python environment remains separate from training.
COPY third_party/yam-abc-reproduce.lock.json /tmp/yam-abc-reproduce.lock.json
RUN YAM_REPOSITORY="$(python3 -c 'import json; print(json.load(open("/tmp/yam-abc-reproduce.lock.json"))["repository"])')" \
    && YAM_COMMIT="$(python3 -c 'import json; print(json.load(open("/tmp/yam-abc-reproduce.lock.json"))["commit"])')" \
    && YAM_I2RT_COMMIT="$(python3 -c 'import json; print(json.load(open("/tmp/yam-abc-reproduce.lock.json"))["i2rt_commit"])')" \
    && git clone --no-checkout "$YAM_REPOSITORY" "$YAM_ABC_ROOT" \
    && git -C "$YAM_ABC_ROOT" checkout --detach "$YAM_COMMIT" \
    && git -C "$YAM_ABC_ROOT" -c submodule.third_party/i2rt.url=https://github.com/i2rt-robotics/i2rt.git \
        submodule update --init third_party/i2rt \
    && test "$(git -C "$YAM_ABC_ROOT" rev-parse HEAD)" = "$YAM_COMMIT" \
    && test "$(git -C "$YAM_ABC_ROOT/third_party/i2rt" rev-parse HEAD)" = "$YAM_I2RT_COMMIT" \
    && python3 -m pip install uv \
    && uv sync --project "$YAM_ABC_ROOT" --frozen --python 3.12 --no-default-groups \
        --extra camera --extra gui --extra lerobot --extra deploy

# Install the upstream LeRobot MolmoAct2 policy at a pinned commit. Open
# Badger adapts to this policy; it does not duplicate its model implementation.
RUN git clone https://github.com/allenai/lerobot.git "$LEROBOT_ROOT" \
    && git -C "$LEROBOT_ROOT" checkout "$LEROBOT_COMMIT"

# Keep the upstream dependency layer independent from Open Badger source edits.
RUN python3 -m pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -e "$LEROBOT_ROOT[molmoact2,dataset]"

# Fast Triton kernels for Qwen3.5's Gated DeltaNet (linear-attention) layers. Only the
# kernel package `fla-core` is installed: `flash-linear-attention` itself would require
# transformers>=5.6.2 and upgrade the pinned transformers. `causal-conv1d` is omitted
# because it needs the CUDA toolkit (nvcc) to build; transformers falls back to PyTorch for
# that small op, so its "fast path" warning still prints.
RUN python3 -m pip install fla-core==0.6.1

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

# Install Open Badger and all current development/training extras. The extra
# PyTorch index supplies the CUDA-compatible wheels declared in pyproject.toml.
RUN python3 -m pip install --upgrade pip setuptools \
    && python3 -m pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -e ".[dev,training,model,data,lora,logging,analysis]"

# TorchCodec's FFmpeg 6 decoder needs the FFmpeg and shared Python libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

CMD ["bash"]

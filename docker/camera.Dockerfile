FROM python:3.11-slim

# OpenCV system libs 
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set uv env
ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Skip dependency validation by copying uv.lock
COPY pyproject.toml uv.lock ./
# Cache dependencies
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-default-groups --group perception

# Copy code 
COPY src ./src
COPY scripts ./scripts

# Install threemt package
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-default-groups --group perception

# Set up cache and config dirs manually so the container works as any user
ENV HOME=/tmp \
    USER=camera \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    YOLO_CONFIG_DIR=/tmp/ultralytics


CMD ["python", "scripts/run_camera.py"]

# Export group dependencies
FROM python:3.11-slim AS requirements
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-default-groups --group perception --no-emit-project --format pylock.toml -o pylock.toml

FROM python:3.11-slim

# OpenCV system libs
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set uv env
ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install dependencies
COPY --from=requirements /app/pylock.toml ./
RUN --mount=type=cache,target=/root/.cache/uv uv venv /opt/venv && uv pip sync pylock.toml

# Copy code
COPY pyproject.toml uv.lock ./
COPY src ./src

# Install threemt package
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-default-groups --group perception

# Set up cache and config dirs manually so the container works as any user
ENV HOME=/tmp \
    USER=camera \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
    YOLO_CONFIG_DIR=/tmp/ultralytics


CMD ["python", "-m", "threemt.camera.camera"]

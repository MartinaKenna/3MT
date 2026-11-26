# Export group dependencies
FROM python:3.11-slim AS requirements
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-default-groups --group center --no-emit-project --format pylock.toml -o pylock.toml

FROM python:3.11-slim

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

# Install the threemt package
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-default-groups --group center

# Start server
CMD ["uvicorn", "threemt.tuple_center.server:app", "--host", "0.0.0.0", "--port", "8000"]

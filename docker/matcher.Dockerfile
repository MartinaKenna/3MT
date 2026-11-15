FROM python:3.11-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set uv env
ENV UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Install dependencies
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-default-groups --group matcher --no-install-project

# Copy code
COPY src ./src
COPY scripts ./scripts

# Install the threemt package
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-default-groups --group matcher

CMD ["python", "scripts/run_matcher.py"]

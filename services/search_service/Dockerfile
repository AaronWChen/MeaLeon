
# use modified image with uv installed
# using Python 3.11
FROM ghcr.io/astral-sh/uv:python3.11-trixie-slim

# Set and install project into `/app`
WORKDIR /app

# Copy from the cache instead of linking since it's a mounted volume
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1

# 1) Manifests for EVERY workspace member. 
#    Keep this list in sync with [tool.uv.workspace] (adjust paths to your layout).
COPY pyproject.toml uv.lock ./
COPY shared/mealeon_common/pyproject.toml shared/mealeon_common/
COPY services/backend/pyproject.toml services/backend/
COPY services/search_service/pyproject.toml services/search_service/
COPY services/recommend_service/pyproject.toml services/recommend_service/
COPY services/embedding_generation/pyproject.toml services/embedding_generation/
COPY services/mlflow/pyproject.toml services/mlflow/

# Third-party dependencies only (skips the project and all workspace members),
# so this layer is cached until a dependency changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --package mealeon-search-service --no-install-workspace

# 2) Source, then install the workspace members this service depends on (mealeon-common).
COPY shared/ shared/
COPY services/search_service/ services/search_service/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --package mealeon-search-service    

# Install project's dependencies using `lockfile` and settings
# RUN --mount=type=cache,target=/root/.cache/uv \
#     --mount=type=bind,source=uv.lock,target=uv.lock \
#     --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
#     uv sync --locked --no-install-project --no-dev

# Place executables in the env at the front of the PATH
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app/services/search_service

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]

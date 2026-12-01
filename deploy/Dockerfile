# syntax=docker/dockerfile:1
# One image for the deployed system: the API (default command) and the order worker
# (command `python -m app.worker`). Built from the repo root:
#   docker compose --profile app build        (from deploy/)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH

WORKDIR /app
COPY pyproject.toml uv.lock ./
# The deploy dependencies exactly as locked, except torch from PyTorch's CPU index: the deployed
# model only runs inference (a few small matmuls per order), and the CUDA build would add several
# GB of NVIDIA libraries. Same torch version as the lock.
# The uv cache is a build cache mount: reused across builds, never part of the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
 && uv export --frozen --no-dev --extra deploy --no-emit-project --no-hashes --no-annotate \
      --no-header -o /tmp/locked.txt \
 && grep -vE '^(torch|triton|nvidia-|cuda-)' /tmp/locked.txt > /tmp/cpu.txt \
 && uv pip install --no-deps -r /tmp/cpu.txt \
 && uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
      "torch==$(sed -n 's/^torch==\([^ ;]*\).*/\1/p' /tmp/locked.txt)" \
 && uv pip check \
 && rm /tmp/locked.txt /tmp/cpu.txt

# Code: the depot core package (imported from /app via PYTHONPATH, so depot.paths resolves
# under /app), the API and the web UI. The model is mounted at runtime (deploy/model).
COPY depot ./depot
COPY deploy/api ./deploy/api
COPY deploy/web ./deploy/web

ENV PYTHONPATH=/app DEPOT_DEPLOY_MODEL_DIR=/app/deploy/model
RUN useradd --system --create-home --uid 10001 depot
USER depot
WORKDIR /app/deploy/api
EXPOSE 8077
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8077"]

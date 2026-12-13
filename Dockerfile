# Образ сервиса DD Verifier: один образ для API и воркера (разная команда запуска).
# Сборка:  docker build -t dd-verifier:0.4 .
# Запуск:  docker compose up -d --scale worker=2   (см. docker-compose.yml)
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:0.11.2 /uv /usr/local/bin/uv
WORKDIR /app

# Зависимости отдельным слоем: пересобираются только при смене uv.lock
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY configs ./configs
COPY experiments/llm_cache ./experiments/llm_cache
RUN uv sync --frozen --no-dev \
    # few-shot примеры MVP: только dev-компании синтетики (holdout в образ не попадает)
    && python -m dd_verifier.synth --config configs/synth.yaml --out /tmp/synth \
       --only pantrio brewbase clinicore routelane tallybird \
    && mkdir -p data/synthetic && mv /tmp/synth/dev data/synthetic/dev && rm -rf /tmp/synth \
    && useradd --create-home --uid 10001 ddv \
    && mkdir -p /data && chown -R ddv /data /app/experiments/llm_cache

USER ddv
ENV DDV_WORKDIR=/data DDV_HOST=0.0.0.0 DDV_PORT=8000
VOLUME ["/data"]
EXPOSE 8000 9101

HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

ENTRYPOINT ["python", "-m", "dd_verifier.service"]
CMD ["api", "--workers", "2"]

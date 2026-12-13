#!/usr/bin/env bash
# Нагрузочное тестирование сервиса (дизайн-документ, 4.3). Запуск из корня репозитория:
#   bash loadtest/run_bench.sh api        # A: API, 1 и 4 процесса uvicorn, ступени до 800 польз.
#   bash loadtest/run_bench.sh api-high   # A: предел 4 процессов, ступени 800–3200 польз.
#   bash loadtest/run_bench.sh pipeline   # B: 24 тяжёлые сделки (×30 Tallybird), 1/2/4 воркера
#   bash loadtest/run_bench.sh llm        # C: 5 dev-компаний на локальной GLM (Ollama), 1 и 2 сделки параллельно
#   MODEL=deepseek-flash CONC="1 5" bash loadtest/run_bench.sh llm   # C: то же на DeepSeek API
#   uv run python loadtest/scale_dataroom.py --out reports/load/d_scale.json   # D: до 2·10⁶ строк
# Каждый прогон поднимает свои процессы на чистом рабочем каталоге и останавливает их в конце.
set -euo pipefail
OUT=reports/load
PORT=${PORT:-8800}
HOST=http://127.0.0.1:$PORT
PY=${PY:-.venv/bin/python}  # без обёртки uv run: сигнал остановки доходит до процесса
WORK=$(mktemp -d -t ddv_bench)
PIDS=()
mkdir -p "$OUT"

cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

wait_up() { for _ in $(seq 1 100); do curl -sf "$HOST/health" >/dev/null && return 0; sleep 0.2; done; return 1; }

start_api() {  # $1 — процессов uvicorn
  DDV_WORKDIR=$1 "$PY" -m dd_verifier.service api --port "$PORT" --workers "$2" >"$1/api.log" 2>&1 &
  PIDS+=($!); wait_up
}
start_workers() {  # $1 — workdir, $2 — число процессов, $3 — concurrency
  for i in $(seq 1 "$2"); do
    DDV_WORKDIR=$1 DDV_POLL_INTERVAL=0.2 "$PY" -m dd_verifier.service worker \
      --metrics-port 0 --concurrency "${3:-1}" >"$1/worker$i.log" 2>&1 &
    PIDS+=($!)
  done
}
stop_all() { cleanup; PIDS=(); }

case "${1:-}" in
  api)
    for W in 1 4; do
      D="$WORK/api_w$W"; mkdir -p "$D"
      start_api "$D" "$W"; start_workers "$D" 1
      uv run python loadtest/pipeline_load.py prepare --host "$HOST"
      uv run python -m dd_verifier.service pack data/synthetic/dev/tallybird "$D/tallybird.zip" >/dev/null
      DDV_ZIP="$D/tallybird.zip" uv run locust -f loadtest/locustfile.py --host "$HOST" --headless \
        --csv "$OUT/a_api_w$W" --csv-full-history --only-summary --loglevel WARNING \
        --processes 4 || true
      curl -s "$HOST/metrics" > "$OUT/a_api_w$W.metrics.txt"
      stop_all
    done
    ;;
  api-high)
    # предел 4 процессов: на 800 пользователях они не насыщаются
    D="$WORK/api_w4_high"; mkdir -p "$D"
    start_api "$D" 4; start_workers "$D" 1
    uv run python loadtest/pipeline_load.py prepare --host "$HOST"
    DDV_STEPS="800:30,1600:40,2400:40,3200:40" DDV_SPAWN_RATE=200 uv run locust \
      -f loadtest/locustfile.py --host "$HOST" --headless --csv "$OUT/a_api_w4_high" \
      --csv-full-history --only-summary --loglevel WARNING --processes 6 || true
    stop_all
    ;;
  pipeline)
    for N in 1 2 4; do
      D="$WORK/pipe_w$N"; mkdir -p "$D"
      start_api "$D" 1; start_workers "$D" "$N"
      uv run python loadtest/pipeline_load.py burst --host "$HOST" --deals 24 --scale 30 \
        --tag "w$N" --out "$OUT/b_pipeline_w$N.json"
      stop_all
    done
    ;;
  llm)
    # MODEL — модель из configs/service.yaml, CONC — сколько сделок воркер ведёт параллельно.
    # Своя пустая копия кэша: все ответы модели считаются заново (иначе замер был бы по кэшу).
    MODEL=${MODEL:-glm-4.7-flash}
    CONC=${CONC:-"1 2"}
    if [[ "$MODEL" == glm-* ]]; then
      # модель прогревается заранее, чтобы загрузка весов в память не попала в замер
      curl -s http://127.0.0.1:11434/api/generate -d \
        '{"model": "glm-4.7-flash-latest-bench-65536:latest", "prompt": "ok", "stream": false, "think": false, "keep_alive": "30m"}' >/dev/null
    fi
    for C in $CONC; do
      D="$WORK/llm_${MODEL}_c$C"; mkdir -p "$D/cache"
      export DDV_LLM_CACHE_DIR="$D/cache"
      start_api "$D" 1; start_workers "$D" 1 "$C"
      uv run python loadtest/pipeline_load.py burst --host "$HOST" --deals 5 \
        --model "$MODEL" --tag "llm-$MODEL-c$C" --out "$OUT/c_llm_${MODEL}_c$C.json"
      stop_all
    done
    ;;
  *) echo "usage: $0 api|pipeline|llm"; exit 2 ;;
esac
echo "results in $OUT"

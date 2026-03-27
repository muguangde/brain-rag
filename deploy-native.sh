#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_DIR="$ROOT_DIR/.venv"
STATE_DIR="$ROOT_DIR/.deploy-native"
LOG_DIR="$ROOT_DIR/logs"

BACKEND_HOST="${BACKEND_HOST:-0.0.0.0}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-0.0.0.0}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

BACKEND_PID_FILE="$STATE_DIR/backend.pid"
FRONTEND_PID_FILE="$STATE_DIR/frontend.pid"
BACKEND_LOG="$LOG_DIR/backend.native.log"
FRONTEND_LOG="$LOG_DIR/frontend.native.log"

log() {
  printf '[deploy] %s\n' "$*"
}

fail() {
  printf '[deploy] ERROR: %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "missing required command: $1"
}

stop_pid_file() {
  local pid_file="$1"
  local service_name="$2"

  if [[ ! -f "$pid_file" ]]; then
    return 0
  fi

  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && kill -0 "$pid" 2>/dev/null; then
    log "stopping existing ${service_name} process (${pid})"
    kill "$pid" 2>/dev/null || true
    for _ in {1..20}; do
      if kill -0 "$pid" 2>/dev/null; then
        sleep 1
      else
        break
      fi
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  fi

  rm -f "$pid_file"
}

check_port_free() {
  local port="$1"
  local name="$2"

  if command -v ss >/dev/null 2>&1; then
    if ss -ltn "( sport = :${port} )" | tail -n +2 | grep -q .; then
      fail "${name} port ${port} is already in use"
    fi
  fi
}

wait_for_http() {
  local url="$1"
  local name="$2"

  if ! command -v curl >/dev/null 2>&1; then
    return 0
  fi

  for _ in {1..30}; do
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done

  fail "${name} did not become ready: ${url}"
}

print_access_info() {
  local public_ip=""
  local private_ip=""

  if command -v hostname >/dev/null 2>&1; then
    private_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  fi
  if command -v curl >/dev/null 2>&1; then
    public_ip="$(curl --silent --max-time 3 https://api.ipify.org || true)"
  fi

  log "backend log: ${BACKEND_LOG}"
  log "frontend log: ${FRONTEND_LOG}"
  log "backend health: http://127.0.0.1:${BACKEND_PORT}/health"
  log "frontend local: http://127.0.0.1:${FRONTEND_PORT}"
  if [[ -n "$private_ip" ]]; then
    log "frontend LAN: http://${private_ip}:${FRONTEND_PORT}"
    log "backend LAN: http://${private_ip}:${BACKEND_PORT}/health"
  fi
  if [[ -n "$public_ip" ]]; then
    log "frontend public: http://${public_ip}:${FRONTEND_PORT}"
    log "backend public: http://${public_ip}:${BACKEND_PORT}/health"
  fi
  log "make sure your cloud security group and firewall allow TCP ports ${FRONTEND_PORT} and ${BACKEND_PORT}"
}

main() {
  require_cmd npm

  mkdir -p "$STATE_DIR" "$LOG_DIR"

  if [[ ! -f "$ROOT_DIR/.env" ]]; then
    if [[ -f "$ROOT_DIR/.env.example" ]]; then
      cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
      fail "created .env from .env.example, please fill real config values and rerun"
    fi
    fail ".env is missing"
  fi

  stop_pid_file "$BACKEND_PID_FILE" "backend"
  stop_pid_file "$FRONTEND_PID_FILE" "frontend"

  check_port_free "$BACKEND_PORT" "backend"
  check_port_free "$FRONTEND_PORT" "frontend"

  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    fail ".venv is missing or invalid, please prepare dependencies first"
  fi

  if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
    fail "frontend/node_modules is missing, please install frontend dependencies first"
  fi

  log "starting backend on ${BACKEND_HOST}:${BACKEND_PORT}"
  nohup "$VENV_DIR/bin/python" -m uvicorn api.main:app \
    --host "$BACKEND_HOST" \
    --port "$BACKEND_PORT" \
    >"$BACKEND_LOG" 2>&1 &
  echo "$!" > "$BACKEND_PID_FILE"

  wait_for_http "http://127.0.0.1:${BACKEND_PORT}/health" "backend"

  log "starting frontend on ${FRONTEND_HOST}:${FRONTEND_PORT}"
  (
    cd "$FRONTEND_DIR"
    nohup npm run dev -- --host "$FRONTEND_HOST" --port "$FRONTEND_PORT" --strictPort \
      >"$FRONTEND_LOG" 2>&1 &
    echo "$!" > "$FRONTEND_PID_FILE"
  )

  wait_for_http "http://127.0.0.1:${FRONTEND_PORT}" "frontend"
  print_access_info
}

main "$@"

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"
STATE_DIR="$ROOT_DIR/.deploy-native"
LOG_DIR="$ROOT_DIR/logs"

BACKEND_PID_FILE="$STATE_DIR/backend.pid"
FRONTEND_PID_FILE="$STATE_DIR/frontend.pid"
PURGE=0

if [[ "${1:-}" == "--purge" ]]; then
  PURGE=1
fi

log() {
  printf '[uninstall] %s\n' "$*"
}

stop_pid_file() {
  local pid_file="$1"
  local service_name="$2"

  if [[ ! -f "$pid_file" ]]; then
    log "no pid file for ${service_name}, skip"
    return 0
  fi

  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && kill -0 "$pid" 2>/dev/null; then
    log "stopping ${service_name} process (${pid})"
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
  else
    log "stale pid file for ${service_name}, removing"
  fi

  rm -f "$pid_file"
}

main() {
  stop_pid_file "$BACKEND_PID_FILE" "backend"
  stop_pid_file "$FRONTEND_PID_FILE" "frontend"

  rm -rf "$STATE_DIR"
  rm -f "$LOG_DIR/backend.native.log" "$LOG_DIR/frontend.native.log"

  if [[ "$PURGE" == "1" ]]; then
    log "purging runtime dependencies"
    rm -rf "$ROOT_DIR/.venv" "$FRONTEND_DIR/node_modules"
  fi

  log "done"
}

main "$@"

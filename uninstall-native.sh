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

stop_port_processes() {
  local port="$1"
  local service_name="$2"
  local pids=()
  local line pid

  # ss 输出示例:
  # users:(("node",pid=578335,fd=29),("node",pid=578336,fd=30))
  while IFS= read -r line; do
    while [[ "$line" =~ pid=([0-9]+) ]]; do
      pid="${BASH_REMATCH[1]}"
      pids+=("$pid")
      line="${line#*pid=${pid}}"
    done
  done < <(ss -ltnp "sport = :${port}" 2>/dev/null || true)

  if [[ "${#pids[@]}" -eq 0 ]]; then
    return 0
  fi

  # 去重
  local uniq_pids=()
  local seen=" "
  for pid in "${pids[@]}"; do
    if [[ "$seen" != *" $pid "* ]]; then
      uniq_pids+=("$pid")
      seen+="$pid "
    fi
  done

  for pid in "${uniq_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      log "stopping ${service_name} residual process on :${port} (${pid})"
      kill "$pid" 2>/dev/null || true
      for _ in {1..5}; do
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
  done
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
  # 兜底清理：即使 pid 文件缺失/过期，也清理占用端口的残留进程
  stop_port_processes 8000 "backend"
  stop_port_processes 3000 "frontend"

  rm -rf "$STATE_DIR"
  rm -f "$LOG_DIR/backend.native.log" "$LOG_DIR/frontend.native.log"

  if [[ "$PURGE" == "1" ]]; then
    log "purging runtime dependencies"
    rm -rf "$ROOT_DIR/.venv" "$FRONTEND_DIR/node_modules"
  fi

  log "done"
}

main "$@"

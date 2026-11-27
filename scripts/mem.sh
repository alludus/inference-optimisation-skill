#!/usr/bin/env bash
# Print the real memory footprint of a model server for bench.py's memory watchdog.
#
# Usage:
#   mem.sh <target> [auto|nvidia|wddm|unified]   # prints total footprint in bytes (integer)
#   mem.sh --json [<target>]                     # prints per-GPU VRAM, WDDM status, anon RSS & MemAvailable JSON
#
# <target> formats:
#   <container_name>   Docker container name/ID (legacy default)
#   pid:<PID> | <PID>  Bare host/WSL2 process PID (+ descendants)
#   port:<PORT>        Process listening on TCP <PORT> (+ descendants)
#   proc:<PATTERN>     Processes matching pgrep -f <PATTERN>
#   gpus | host        Device-wide GPU VRAM + host RAM (no specific process required)
#
# WSL2 / WDDM note:
#   Under Windows WDDM drivers, `nvidia-smi --query-compute-apps=pid,used_memory` prints
#   `[Not Supported]` / `Not available in WDDM driver model`. `mem.sh` detects this automatically
#   and falls back to device-total `nvidia-smi --query-gpu=memory.used` + process anonymous RSS.
#   Never embed credentials in this script.
set -euo pipefail

json_mode=0
if [ "${1:-}" = "--json" ]; then
  json_mode=1
  shift
fi

target=${1:-gpus}
mode=${2:-auto}

collect_descendants() {
  local p=$1
  echo "$p"
  for child in $(pgrep -P "$p" 2>/dev/null || true); do
    collect_descendants "$child"
  done
}

pids=""
anon_bytes=0

case "$target" in
  gpus|host|"")
    pids=""
    ;;
  pid:*)
    root_pid=${target#pid:}
    if [ -d "/proc/$root_pid" ]; then
      pids=$(collect_descendants "$root_pid" | sort -u | tr '\n' ' ')
    fi
    ;;
  *[!0-9]*)
    if [[ "$target" == port:* ]]; then
      port=${target#port:}
      root_pids=$(ss -ltnp "sport = :$port" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
      for rp in $root_pids; do
        pids="$pids $(collect_descendants "$rp")"
      done
      pids=$(echo "$pids" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -u | tr '\n' ' ' || true)
    elif [[ "$target" == proc:* ]]; then
      pat=${target#proc:}
      self=$$
      pids=$(pgrep -f "$pat" 2>/dev/null | awk -v s="$self" -v p="$PPID" '$1!=s && $1!=p {print $1}' | tr '\n' ' ' || true)
    elif command -v docker >/dev/null 2>&1 && docker inspect "$target" >/dev/null 2>&1; then
      pids=$(docker top "$target" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ' || true)
      cid=$(docker inspect -f '{{.Id}}' "$target" 2>/dev/null || true)
      if [ -n "$cid" ]; then
        cg=$(ls -d /sys/fs/cgroup/system.slice/docker-"$cid".scope /sys/fs/cgroup/docker/"$cid" 2>/dev/null | head -1 || true)
        if [ -n "$cg" ] && [ -f "$cg/memory.stat" ]; then
          anon_bytes=$(awk '/^anon /{print $2}' "$cg/memory.stat" 2>/dev/null || echo 0)
        fi
      fi
    fi
    ;;
  *)
    if [ -d "/proc/$target" ]; then
      pids=$(collect_descendants "$target" | sort -u | tr '\n' ' ')
    fi
    ;;
esac

if [ "${anon_bytes:-0}" -eq 0 ] && [ -n "$pids" ]; then
  rss_kb=0
  for p in $pids; do
    if [ -r "/proc/$p/status" ]; then
      kb=$(awk '/^RssAnon:/{print $2}' "/proc/$p/status" 2>/dev/null || echo 0)
      if [ "${kb:-0}" -eq 0 ]; then
        kb=$(awk '/^VmRSS:/{print $2}' "/proc/$p/status" 2>/dev/null || echo 0)
      fi
      rss_kb=$((rss_kb + ${kb:-0}))
    fi
  done
  anon_bytes=$((rss_kb * 1024))
fi

wddm=false
gpu_bytes=0
gpus_used_json="[]"
gpus_total_json="[]"

if [ "$mode" != "unified" ] && command -v nvidia-smi >/dev/null 2>&1; then
  dev_lines=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || true)
  used_list=""
  total_list=""
  dev_sum_mib=0
  while IFS=',' read -r u t; do
    u=$(echo "${u:-0}" | tr -d ' \r')
    t=$(echo "${t:-0}" | tr -d ' \r')
    [[ "$u" =~ ^[0-9]+$ ]] || continue
    [[ "$t" =~ ^[0-9]+$ ]] || t=0
    dev_sum_mib=$((dev_sum_mib + u))
    used_list="${used_list:+$used_list, }$u"
    total_list="${total_list:+$total_list, }$t"
  done <<< "$dev_lines"
  gpus_used_json="[${used_list}]"
  gpus_total_json="[${total_list}]"

  apps_out=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>&1 || true)
  if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null || echo "$apps_out" | grep -qiE "not available|not supported|n/a"; then
    wddm=true
  fi

  if [ "$mode" = "wddm" ] || [ "$wddm" = "true" ] || [ "$target" = "gpus" ] || [ "$target" = "host" ]; then
    if [ -n "$pids" ] || [ "$target" = "gpus" ] || [ "$target" = "host" ]; then
      gpu_bytes=$((dev_sum_mib * 1048576))
    fi
  elif [ -n "$pids" ]; then
    for p in $pids; do
      m=$(echo "$apps_out" | awk -F', ' -v p="$p" '$1==p && $2 ~ /^[0-9]+$/ {s+=$2} END{print s+0}')
      gpu_bytes=$((gpu_bytes + ${m:-0} * 1048576))
    done
  fi
else
  if [ -n "$pids" ]; then
    declare -A seen
    for p in $pids; do
      for f in /proc/"$p"/fdinfo/*; do
        [ -r "$f" ] || continue
        id=$(awk '/drm-client-id/{print $2}' "$f" 2>/dev/null || true)
        [ -z "$id" ] && continue
        [ -n "${seen[$id]:-}" ] && continue
        seen[$id]=1
        kb=$(awk '/drm-resident-/{s+=$2} END{print s+0}' "$f" 2>/dev/null || echo 0)
        gpu_bytes=$((gpu_bytes + ${kb:-0} * 1024))
      done
    done
  fi
fi

total_bytes=$((gpu_bytes + ${anon_bytes:-0}))

if [ "$json_mode" -eq 1 ]; then
  mem_avail_mib=$(awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)
  swap_free_kb=$(awk '/^SwapFree:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
  swap_total_kb=$(awk '/^SwapTotal:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
  swap_used_mib=$(( (${swap_total_kb:-0} - ${swap_free_kb:-0}) / 1024 ))
  anon_mib=$(( ${anon_bytes:-0} / 1048576 ))
  printf '{"total_bytes":%d,"gpus_used_mib":%s,"gpus_total_mib":%s,"wddm":%s,"proc_anon_mib":%d,"host_mem_available_mib":%d,"swap_used_mib":%d}\n' \
    "$total_bytes" "$gpus_used_json" "$gpus_total_json" "$wddm" "$anon_mib" "$mem_avail_mib" "$swap_used_mib"
else
  if [ "$target" != "gpus" ] && [ "$target" != "host" ] && [ -z "$pids" ]; then
    echo 0
  else
    echo "$total_bytes"
  fi
fi

#!/usr/bin/env bash
# Append one status line per minute to logs/status.csv while a MUTE queue runs on this host.
#   setsid -f bash scripts/status_logger.sh > /dev/null 2>&1 < /dev/null
cd "$(dirname "$0")/.."
[ -s logs/status.csv ] || bash scripts/sample_status.sh --header > logs/status.csv
while pgrep -f "[p]ipeline_th1kh|[h]ost_render_queue|[r]ender_hallo" > /dev/null; do
  s=$(date +%s); bash scripts/sample_status.sh >> logs/status.csv 2>/dev/null
  d=$(( 60 - ($(date +%s) - s) )); [ $d -gt 0 ] && sleep $d
done
echo "$(date +%T),QUEUE_ENDED" >> logs/status.csv

#!/usr/bin/env bash
# One CSV status line for the GPU host (use --header for the column names).
# time,gpu_util%,gpu_mem_MiB,gpu_W,gpu_C,cpu_us%,cpu_sy%,cpu_id%,cpu_wa%,load1,mem_used_MiB,mem_avail_MiB,
# render_cpu%,render_rss_MiB,videos_done,last_video,last_sec,disk_free
if [ "${1:-}" = --header ]; then
  echo "time,gpu_util,gpu_mem_MiB,gpu_W,gpu_C,cpu_us,cpu_sy,cpu_id,cpu_wa,load1,mem_used_MiB,mem_avail_MiB,render_cpu,render_rss_MiB,videos_done,last_video,last_sec,disk_free"
  exit 0
fi
ROOT="${ROOT:-$HOME/mute-repro}"
LOG="$ROOT/videos/${DS:-th1kh}/render_log.jsonl"
t=$(date +%T)
g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits | tr -d ' ')
c=$(vmstat 1 2 | tail -1 | awk '{print $13","$14","$15","$16}')
l=$(cut -d' ' -f1 /proc/loadavg)
m=$(free -m | awk '/^Mem/{print $3","$7}')
p=$(pgrep -f "[r]ender_hallo.py" | head -1)
if [ -n "$p" ]; then
  pc=$(top -b -n2 -d1 -p "$p" | awk 'END{print $9}')
  rss=$(ps -o rss= -p "$p" | awk '{print int($1/1024)}')
else
  pc=NA; rss=NA
fi
n=$(wc -l < "$LOG" 2>/dev/null || echo 0)
last=$(tail -1 "$LOG" 2>/dev/null | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); p=r['output'].split('/'); print(p[-2]+'/'+p[-1]+','+str(r['sec']))" 2>/dev/null || echo "NA,NA")
d=$(df -h "$ROOT" | awk 'END{print $4}')
echo "$t,$g,$c,$l,$m,$pc,$rss,$n,$last,$d"

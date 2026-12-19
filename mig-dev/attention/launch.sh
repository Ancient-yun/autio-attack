source environment.sh
exec 9>capture.lock
flock -n 9 || exit 77
test ! -f done.json
exec >>capture.log 2>&1
trap 'echo "RESULT=$? $(date -Is)"' EXIT
date -Is
for sample in first second; do
  nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader,nounits > "$sample.csv"
  if [ "$sample" = "first" ]; then sleep 2; fi
done
nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader > busy.csv
gpu=$(python3 - <<'PY'
import csv
def available(file):
    return {uuid:int(mem) for idx,uuid,util,mem in csv.reader(open(file),skipinitialspace=True) if int(util)==0 and int(mem)<140}
a,b=available('first.csv'),available('second.csv')
idle=set(a)&set(b)-set(open('busy.csv').read().splitlines())
if idle: print(min(idle,key=lambda u:max(a[u],b[u])))
PY
)
if [ -z "$gpu" ]; then echo No_idle_GPU; exit 15; fi
nvidia-smi -i "$gpu" --query-gpu=index,name,memory.used,utilization.gpu --format=csv
timeout 540s "${container[@]}" --env "CUDA_VISIBLE_DEVICES=$gpu" "$image" python -u capture.py

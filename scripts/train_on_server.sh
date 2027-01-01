#!/bin/bash
# Phase 3 on a Linux server with NVIDIA GPUs. One command does everything:
# install, download, check, train all runs, compare.
#
#   tmux new -s skydots
#   bash scripts/train_on_server.sh
#
# Stopped or disconnected? Start it again: finished runs are skipped, a half run continues.
#
# Settings (put them in front of the command):
#   GPUS="1"       use only this GPU        (default: free GPUs, at most 2)
#   MODEL=s        train the big model      (default: nano)
#   SEEDS="0"      only one seed            (default: 0 1 2)
#   EPOCHS=10      shorter training         (default: 30)
#   ONLY_CHECK=1   stop after the checks
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-nano}"
SEEDS="${SEEDS:-0 1 2}"
EPOCHS="${EPOCHS:-30}"
MAX_GPUS=2
FREE_BELOW_MB=1000
YOLOX_COMMIT=6ddff4824372906469a7fae2dc3206c7aa4bbaee
MIRROR=https://github.com/ultralytics/assets/releases/download/v0.0.0
WEIGHTS=https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0
LOGS=results/raw/phase3/logs

say() { echo; echo "== $* =="; }
stop() { echo "STOP: $*" >&2; exit 1; }

# ---------- 1. the computer ----------

say "1 of 6: the computer"
if [ -z "${TMUX:-}${STY:-}" ] && [ -z "${ONLY_CHECK:-}" ]; then
  stop "please start this inside tmux (tmux new -s skydots), or a lost connection ends the training"
fi
command -v nvidia-smi > /dev/null || stop "no NVIDIA GPU here (nvidia-smi is missing)"
command -v unzip > /dev/null || stop "unzip is missing"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

is_free() {
  local used
  used=$(nvidia-smi --id="$1" --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$used" -lt "$FREE_BELOW_MB" ]
}

if [ -z "${GPUS:-}" ]; then
  GPUS=""
  for gpu in $(nvidia-smi --query-gpu=index --format=csv,noheader); do
    if is_free "$gpu" && [ "$(echo $GPUS | wc -w)" -lt "$MAX_GPUS" ]; then
      GPUS="$GPUS $gpu"
    fi
  done
fi
[ -n "${GPUS// /}" ] || stop "no free GPU. Somebody is working. Try later, or choose one with GPUS=\"1\""
echo "I use GPU:$GPUS (the server is shared, so never more than $MAX_GPUS without asking you)"

free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1024 / 1024)}')
[ "$free_gb" -ge 20 ] || stop "only $free_gb GB free on the disk, 20 GB are needed"

# ---------- 2. Python ----------

say "2 of 6: Python"
if [ ! -f .venv-train/ready ]; then
  PYTHON=""
  for name in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$name" > /dev/null && "$name" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))'; then
      PYTHON="$name"
      break
    fi
  done
  [ -n "$PYTHON" ] || stop "Python 3.10 to 3.13 is needed"
  "$PYTHON" -m venv .venv-train
  .venv-train/bin/pip install -q --upgrade pip
  .venv-train/bin/pip install -q torch==2.7.1 torchvision==0.22.1
  .venv-train/bin/pip install -q -r requirements.txt pytest pycocotools pillow loguru thop tabulate psutil onnx
  touch .venv-train/ready
fi
PYTHON="$PWD/.venv-train/bin/python"
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print("PyTorch", torch.__version__, "sees", torch.cuda.device_count(), "GPU")' \
  || stop "PyTorch cannot use the GPU. Send Claude the output of nvidia-smi"

# ---------- 3. files ----------

say "3 of 6: photos, weights and the YOLOX code"
mkdir -p data models third_party "$LOGS"

fetch() {  # fetch ADDRESS FILE: download, and continue a half file
  [ -f "$2" ] || { curl -fL --progress-bar --retry 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }
}
check_sum() {  # check_sum FILE SUM: is the file complete?
  echo "$2  $1" | sha256sum -c --quiet || stop "$1 is damaged. Delete it and start again"
}

for part in train val; do
  if [ ! -f "data/$part.ready" ]; then
    fetch "$MIRROR/VisDrone2019-DET-$part.zip" "data/$part.zip"
    if [ "$part" = train ]; then
      check_sum data/train.zip 86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84
    fi
    unzip -q -o "data/$part.zip" -d data
    touch "data/$part.ready"
  fi
done
echo "$(find data/VisDrone2019-DET-train/images -name '*.jpg' | wc -l) training photos (6471 expected)"
echo "$(find data/VisDrone2019-DET-val/images -name '*.jpg' | wc -l) validation photos (548 expected)"

fetch "$WEIGHTS/yolox_nano.pth" models/yolox_nano.pth
check_sum models/yolox_nano.pth cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b
fetch "$WEIGHTS/yolox_s.pth" models/yolox_s.pth
check_sum models/yolox_s.pth f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30
fetch "$WEIGHTS/yolox_nano.onnx" models/yolox_nano.onnx
if [ ! -d third_party/YOLOX ]; then
  git clone -q https://github.com/Megvii-BaseDetection/YOLOX.git third_party/YOLOX
fi
git -C third_party/YOLOX checkout -q "$YOLOX_COMMIT"

# ---------- 4. checks ----------

say "4 of 6: checks before the long work"
export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # the same GPU numbers as nvidia-smi
first_gpu=$(echo $GPUS | awk '{print $1}')
"$PYTHON" -m pytest -q
CUDA_VISIBLE_DEVICES="$first_gpu" "$PYTHON" scripts/09_train.py --check --model "$MODEL"
if [ ! -f "results/phase3/${MODEL}_before_seed0.json" ]; then
  CUDA_VISIBLE_DEVICES="$first_gpu" "$PYTHON" scripts/09_train.py --run before --model "$MODEL"
fi
if [ -n "${ONLY_CHECK:-}" ]; then
  echo "All checks are fine. Nothing was trained."
  exit 0
fi

# ---------- 5. training ----------

say "5 of 6: training"
jobs_list=()
for seed in $SEEDS; do
  for run in A_tiles B_zoom C_rare; do
    jobs_list+=("$run:$seed")
  done
done
read -r -a gpu_list <<< "$GPUS"
gpu_count=${#gpu_list[@]}

ending=""
[ "$EPOCHS" = 30 ] || ending="_${EPOCHS}epochs"  # short tests get their own name

work_on() {  # work_on PLACE: one GPU does every gpu_count-th run, one after the other
  local place=$1 gpu=${gpu_list[$1]} number run seed name
  for ((number = place; number < ${#jobs_list[@]}; number += gpu_count)); do
    run=${jobs_list[$number]%%:*}
    seed=${jobs_list[$number]##*:}
    name="${MODEL}_${run}_seed${seed}${ending}"
    if [ -f "results/phase3/$name.json" ]; then
      echo "$name is already finished"
      continue
    fi
    echo "$(date +%H:%M) GPU $gpu starts $name, log: $LOGS/$name.log"
    if CUDA_VISIBLE_DEVICES="$gpu" nice -n 10 "$PYTHON" scripts/09_train.py \
        --run "$run" --seed "$seed" --model "$MODEL" --epochs "$EPOCHS" >> "$LOGS/$name.log" 2>&1; then
      echo "$(date +%H:%M) GPU $gpu finished $name: $(grep RESULT "$LOGS/$name.log" | tail -1)"
    else
      echo "$name" >> "$LOGS/failed.txt"
      echo "$(date +%H:%M) GPU $gpu FAILED $name. Last lines:"
      tail -5 "$LOGS/$name.log"
    fi
  done
}

rm -f "$LOGS/failed.txt"
trap 'kill $(jobs -p) 2> /dev/null || true' EXIT
for ((place = 0; place < gpu_count; place++)); do
  work_on "$place" &
done
echo "To watch it: open a second window (Ctrl+b, then c) and type: tail -f $LOGS/*.log"
wait

# ---------- 6. compare ----------

say "6 of 6: compare"
"$PYTHON" scripts/10_compare.py --photos data/VisDrone2019-DET-val
if [ -f "$LOGS/failed.txt" ]; then
  stop "these runs failed: $(tr '\n' ' ' < "$LOGS/failed.txt"). Start the script again, or send Claude the log in $LOGS"
fi
say "Done. Copy results/phase3, results/phase3.md, results/phase3_gains.json and models/skydots_*.onnx to your Mac"

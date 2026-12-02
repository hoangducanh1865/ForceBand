#!/usr/bin/env bash
# README experiments of ForceBand / EMG2Force with Colab paths; results go to Drive.
#
# Usage: bash colab/run_forceband.sh <group>
#   eval      Tutorial 1: released checkpoint on the 7 val sessions, teacher-forced (README) + rollout.
#             Runs on CPU too (slow) — evaluate.py falls back to CPU.
#   demo0     Tutorial 2 step 1: zero-shot on demo_val (demos 36–93).
#   calib     Tutorial 2 steps 2–3: fine-tune on calib (demos 0–35, needs a GPU), then evaluate on demo_val.
#   all       eval + demo0 + calib
# Expected (README, sensor units ÷18 ≈ N):
#   eval teacher-forced, mean over fingers: MAE 17.63 | RMSE 39.85 | R² 0.453 | Pearson r 0.698
#   demo_val, driven fingers (thumb/index/middle): zero-shot MAE 46.0 RMSE 59.3 -> calibrated MAE 9.5 RMSE 16.3
# Paths default to the Colab/Drive layout; override with env vars elsewhere (e.g. Kaggle):
#   CODE (repo checkout), DATA (root holding datasets/ and forceband/), SPLITS, CKPT, OUT
set -euo pipefail
D=${DATA:-/content/drive/MyDrive/it/fpt/work/data}
CODE=${CODE:-/content/drive/MyDrive/it/fpt/work/code/ForceBand}
SPLITS=${SPLITS:-$D/datasets/forceband_release/splits}
CKPT=${CKPT:-$D/forceband/checkpoints/emg2force_prevforce_dinov2.ckpt}
OUT=${OUT:-$D/forceband/results}
case "$D $CODE $OUT" in
  */content/drive/*) findmnt /content/drive >/dev/null || { echo "Google Drive is not mounted at /content/drive" >&2; exit 1; } ;;
esac
cd "$CODE"
mkdir -p "$OUT"
NW=${NUM_WORKERS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}
group=${1:?group}

ev() { python scripts/evaluate.py --checkpoint "$CKPT" --num-workers "$NW" "$@"; }

case $group in
  eval)
    ev --split "$SPLITS/val.txt" --out "$OUT/eval" --mode teacher_forced
    ev --split "$SPLITS/val.txt" --out "$OUT/eval" --mode rollout ;;
  demo0)
    ev --split "$SPLITS/demo_val.txt" --out "$OUT/demo_zeroshot" --mode teacher_forced ;;
  calib)
    python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 'calibration (finetune.py) needs a GPU')"
    python scripts/finetune.py --pretrained "$CKPT" --train-split "$SPLITS/calib.txt" --val-split "$SPLITS/demo_val.txt" \
        --num-workers "$NW" --out "$OUT/finetune_logs" --name calib_dinov2 2>&1 | tee "$OUT/finetune_calib.log"
    ft=$(ls -t "$OUT"/finetune_logs/calib_dinov2/*/checkpoints/emg2force_finetuned.ckpt | head -1)
    echo "calibrated checkpoint: $ft"
    python scripts/evaluate.py --checkpoint "$ft" --split "$SPLITS/demo_val.txt" --num-workers "$NW" \
        --out "$OUT/demo_calibrated" --mode teacher_forced ;;
  all)
    bash "$0" eval; bash "$0" demo0; bash "$0" calib ;;
  *) echo "unknown group $group" >&2; exit 2 ;;
esac

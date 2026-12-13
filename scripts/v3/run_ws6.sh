#!/usr/bin/env bash
# WS6 final job (EC2, 1 GPU): ranker_v2_s{seed} for seeds 2025 2026 2027, each trained on WS5 pool_v2_s{seed}
# with WS4 user_model_ws3_v2_s{seed} (signals and ID initialisation), plus the cross-fitted teacher scores
# WS5 distils prerank_v2 from. Per seed:
#   1. training groups + validation pool                      (CPU, $WS6_WORKERS processes)
#   2. main ranker, early stopping on the fixed validation pool (GPU)
#   3. five cross-fitted rankers, fold k left out, same epochs  (GPU)
#   4. teacher scores: validation (main ranker) + training fold k (fold-k ranker)  (CPU, folds in parallel)
#   5. validation scoring vs V2, 200-candidate CPU latency, run record
# Optional (WS6_ABLATIONS=1): full-data ablations of design doc 8.5 on seed 2025's groups.
#
# Idempotent and restartable: finished steps are skipped, training resumes from last.pt.
# At the end everything (without groups/ and last.pt) is packed into one tar, its sha256 printed, and the
# instance shuts down 20 minutes later.
#
# Usage, from the repository root on the instance (branch v3):
#   export MMRR_SHARED_ROOT=/data/v3     # copy of the shared bundle incl. artifacts/ws3, ws4, ws5
#   bash scripts/v3/run_ws6.sh
# Environment:
#   WS6_SEEDS="2025 2026 2027"   WS6_POOL_PREFIX=pool_v2_s   WS6_USER_MODEL_PREFIX=user_model_ws3_v2_s
#   WS6_PRERANK_PREFIX=          (e.g. prerank_v2_s: report the prerank top-200 view; empty: seq top-200 view)
#   WS6_WORKERS=$(nproc)  WS6_EPOCHS=3  WS6_DEVICE=cuda  WS6_ABLATIONS=0  WS6_NO_SHUTDOWN=0
# Inputs: data/microlens, seed_outputs (V2 frozen val ranks), seed_outputs/emb/clip-vit-b32,
#   artifacts/ws3/aligned_v1 (+ semantic ids), artifacts/ws4/${WS6_USER_MODEL_PREFIX}{seed} (full + fold0..4),
#   artifacts/ws5/${WS6_POOL_PREFIX}{seed} (train/fold{k}.npz, val/candidates.jsonl).
# Output: $MMRR_OUTPUT_ROOT/ws6_results.tar -> copy to /mnt/project-files/v3/aws_results/ws6/.
set -euo pipefail
: "${MMRR_SHARED_ROOT:?set MMRR_SHARED_ROOT to the copy of the shared bundle}"
SEEDS="${WS6_SEEDS:-2025 2026 2027}"
POOL_PREFIX="${WS6_POOL_PREFIX:-pool_v2_s}"
UM_PREFIX="${WS6_USER_MODEL_PREFIX:-user_model_ws3_v2_s}"
PRERANK_PREFIX="${WS6_PRERANK_PREFIX:-}"
WORKERS="${WS6_WORKERS:-$(nproc)}"
EPOCHS="${WS6_EPOCHS:-3}"
DEVICE="${WS6_DEVICE:-cuda}"
ABLATIONS="${WS6_ABLATIONS:-0}"
LOG_DIR="${WS6_LOG_DIR:-$HOME/ws6_logs}"
mkdir -p "$LOG_DIR"

source scripts/v3/setup_env.sh
RANKER="$MMRR_OUTPUT_ROOT/v3/ranker"
[ -f "$MMRR_OUTPUT_ROOT/v3/data/queries/meta.json" ] || python scripts/pipeline.py v3-prepare-queries
[ "$DEVICE" != cuda ] || python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.cuda.get_device_name(0))"
for seed in $SEEDS; do   # fail early if an input is missing
  for dir in "artifacts/ws5/${POOL_PREFIX}${seed}" "artifacts/ws4/${UM_PREFIX}${seed}"; do
    [ -f "$MMRR_SHARED_ROOT/$dir/MANIFEST.json" ] || { echo "missing $MMRR_SHARED_ROOT/$dir"; exit 1; }
  done
done

finished() {  # run dir -> 0 when its training finished
  python - "$1" <<'EOF'
import json, sys
from pathlib import Path
log = Path(sys.argv[1]) / "train_log.json"
sys.exit(0 if log.is_file() and json.loads(log.read_text())["finished"] else 1)
EOF
}

best_epoch() {
  python -c "import json,sys; print(json.load(open(sys.argv[1]))['best_epoch'])" "$1/train_log.json"
}

for seed in $SEEDS; do
  POOL="${POOL_PREFIX}${seed}"
  UM="${UM_PREFIX}${seed}"
  G="ws6-groups-${POOL}"
  MAIN="ws6-final-s${seed}"
  BASE=(--set 'pool="ws5"' --set "pool_artifact=\"$POOL\"" --set 'coarse="seq"'
        --set 'user_model="ws4"' --set "user_model_artifact=\"$UM\"" --set "seed=$seed")
  COARSE=(--coarse seq)
  if [ -n "$PRERANK_PREFIX" ]; then
    BASE+=(--set "prerank_artifact=\"${PRERANK_PREFIX}${seed}\"")
    COARSE=(--coarse prerank,seq)
  fi
  echo "=== seed $seed: $POOL, $UM ($(date -u +%H:%M))"

  # 1. groups (CPU); restartable per fold
  if [ ! -f "$RANKER/$G/groups/meta.json" ]; then
    python scripts/pipeline.py v3-prepare-ranker --run "$G" --workers "$WORKERS" "${BASE[@]}" 2>&1 | tee -a "$LOG_DIR/$G.log"
  fi

  # 2. main ranker (GPU)
  TRAIN=(--set 'model.item_id="user_model"' --set training.threads=4)
  if ! finished "$RANKER/$MAIN"; then
    python scripts/pipeline.py v3-fit-ranker --groups "$G" --run "$MAIN" --device "$DEVICE" "${BASE[@]}" "${TRAIN[@]}" \
      --set "training.epochs=$EPOCHS" --set training.patience=1 2>&1 | tee -a "$LOG_DIR/$MAIN.log"
  fi
  E=$(best_epoch "$RANKER/$MAIN")

  # 3. cross-fitted rankers: fold k left out, ID table from the fold-k user model, the main run's best epoch count
  for k in 0 1 2 3 4; do
    if ! finished "$RANKER/$MAIN-xfit-fold$k"; then
      python scripts/pipeline.py v3-fit-ranker --groups "$G" --run "$MAIN-xfit-fold$k" --device "$DEVICE" "${BASE[@]}" "${TRAIN[@]}" \
        --set "training.epochs=$E" --set "training.patience=$E" --set "training.exclude_folds=[$k]" \
        2>&1 | tee -a "$LOG_DIR/$MAIN-xfit.log"
    fi
  done

  # 4. teacher scores (CPU; training folds in parallel, at most $WORKERS at once)
  T="$RANKER/$MAIN/teacher"
  [ -f "$T/val/scores.npz" ] || python scripts/pipeline.py v3-ranker-teacher --run "$MAIN" --groups "$G" --folds '' \
    2>&1 | tee -a "$LOG_DIR/$MAIN-teacher.log"
  running=0
  for k in 0 1 2 3 4; do
    [ -f "$T/train/fold${k}_scores.npz" ] && continue
    python scripts/pipeline.py v3-ranker-teacher --run "$MAIN" --fold-runs "$MAIN-xfit" --folds "$k" --threads 1 \
      >> "$LOG_DIR/$MAIN-teacher.log" 2>&1 &
    running=$((running + 1))
    if [ "$running" -ge "$WORKERS" ]; then wait -n; running=$((running - 1)); fi
  done
  wait
  for k in 0 1 2 3 4; do [ -f "$T/train/fold${k}_scores.npz" ] || { echo "teacher fold $k failed"; exit 1; }; done
  python scripts/pipeline.py v3-ranker-teacher --run "$MAIN" --fold-runs "$MAIN-xfit" --folds '' >> "$LOG_DIR/$MAIN-teacher.log" 2>&1

  # 5. validation scoring, latency, run record
  if [ ! -f "$RANKER/$MAIN/metrics.json" ]; then
    python scripts/pipeline.py v3-score-ranker --run "$MAIN" --groups "$G" --benchmark 200 "${COARSE[@]}" \
      --record "$MAIN" --seed "$seed" 2>&1 | tee -a "$LOG_DIR/$MAIN.log"
  fi
done

# Optional full-data ablations (design doc 8.5), seed 2025's groups
if [ "$ABLATIONS" = "1" ]; then
  seed=2025
  POOL="${POOL_PREFIX}${seed}"; UM="${UM_PREFIX}${seed}"; G="ws6-groups-${POOL}"
  BASE=(--set 'pool="ws5"' --set "pool_artifact=\"$POOL\"" --set 'coarse="seq"'
        --set 'user_model="ws4"' --set "user_model_artifact=\"$UM\"" --set "seed=$seed" --set training.threads=4
        --set "training.epochs=$EPOCHS" --set training.patience=1)
  run_variant() {  # name, extra overrides...
    local name="$1"; shift
    [ -f "$RANKER/$name/metrics.json" ] && { echo "skip $name"; return; }
    python scripts/pipeline.py v3-fit-ranker --groups "$G" --run "$name" --device "$DEVICE" "${BASE[@]}" "$@" \
      2>&1 | tee -a "$LOG_DIR/$name.log"
    python scripts/pipeline.py v3-score-ranker --run "$name" --groups "$G" --benchmark 0 --coarse seq \
      2>&1 | tee -a "$LOG_DIR/$name.log"
  }
  U=(--set 'model.item_id="user_model"')
  run_variant ws6-abl-concat-s2025   "${U[@]}" --set 'model.arch="concat"'
  run_variant ws6-abl-noid-s2025     --set 'model.item_id="none"'
  run_variant ws6-abl-randid-s2025   --set 'model.item_id="random"'
  run_variant ws6-abl-alpha0-s2025   "${U[@]}" --set hardness_alpha=0.0
  run_variant ws6-abl-alpha2-s2025   "${U[@]}" --set hardness_alpha=2.0
  run_variant ws6-abl-noroute-s2025  "${U[@]}" --set 'model.drop_groups=["route"]'
  run_variant ws6-abl-nopop-s2025    "${U[@]}" --set 'model.drop_groups=["pop"]'
  run_variant ws6-abl-h5-s2025       "${U[@]}" --set model.history_cap=5
  run_variant ws6-abl-h20-s2025      "${U[@]}" --set model.history_cap=20
  run_variant ws6-abl-last-s2025     "${U[@]}" --set 'training.data="last_prefix"'
  run_variant ws6-abl-last18k-s2025  "${U[@]}" --set 'training.data="last_prefix_18k"'
  run_variant ws6-abl-lr25-s2025     "${U[@]}" --set training.lr=0.00025
fi

# Pack (no groups, no resume checkpoints), print the checksum, stop the instance
OUT="$MMRR_OUTPUT_ROOT/ws6_results.tar"
cd "$RANKER"
tar --exclude='groups' --exclude='last.pt' -cf "$OUT" ws6-final-* $(ls -d ws6-abl-* 2>/dev/null || true)
cd - > /dev/null
tar -rf "$OUT" reports/v3/runs/ws6-final-*.json
cp -r "$LOG_DIR" "$MMRR_OUTPUT_ROOT/ws6_logs" && tar -rf "$OUT" -C "$MMRR_OUTPUT_ROOT" ws6_logs
sha256sum "$OUT"
echo "Copy $OUT to /mnt/project-files/v3/aws_results/ws6/ (WS6 publishes ranker_v2_s{seed} from it)."
if [ "${WS6_NO_SHUTDOWN:-0}" != "1" ]; then
  echo "Shutting down in 20 minutes."
  sudo shutdown -h +20
fi

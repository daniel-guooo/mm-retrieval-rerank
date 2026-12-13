#!/usr/bin/env bash
# WS6 final job: ranker_v2_s{seed}, each trained on WS5 pool_v2_s{seed} with WS4 user_model_ws3_v2_s{seed}
# (signals and ID initialisation), plus the cross-fitted teacher scores WS5 distils prerank_v2 from.
# Runs on CPU (WS6_DEVICE=cpu, 4 cores / 15 GB is enough) or on one GPU (default cuda). Per seed:
#   1. training groups + validation pool                      (CPU, $WS6_WORKERS processes)
#   2. main ranker, early stopping on the fixed validation pool
#   3. five cross-fitted rankers, fold k left out, the main run's best epoch count
#   4. teacher scores: validation (main ranker) + training fold k (fold-k ranker), $WS6_TEACHER_JOBS folds at once
#   5. validation scoring vs V2, 200-candidate single-thread CPU latency, run record
# Optional (WS6_ABLATIONS=1): ablations of design doc 8.5 on the first seed's groups.
#
# Idempotent and restartable: finished steps are skipped, training resumes from last.pt. Everything a seed
# writes is named after the seed (groups ws6-groups-pool_v2_s{seed}, runs ws6-final-s{seed}[-xfit-fold{k}]),
# so one container per seed never collides. At the end the runs (without groups/ and last.pt), run records
# and logs are packed into one tar, its sha256 printed (and both copied to $WS6_RESULTS_DIR when set, the
# tar in 400 MB parts: the shared project folder refuses single files above ~500 MB);
# on EC2 the instance then shuts down after 20 minutes (WS6_NO_SHUTDOWN=1 skips that).
#
# Usage, from the repository root (branch v3):
#   export MMRR_SHARED_ROOT=/mnt/project-files/v3        # or a copy of the shared bundle
#   WS6_DEVICE=cpu WS6_NO_SHUTDOWN=1 WS6_SEEDS=2026 \
#     WS6_RESULTS_DIR=/mnt/project-files/v3/aws_results/ws6/s2026 bash scripts/v3/run_ws6.sh
# Environment (defaults in brackets):
#   WS6_SEEDS ["2025 2026 2027"]  WS6_DEVICE [cuda]  WS6_NO_SHUTDOWN [0]  WS6_RESULTS_DIR [unset]
#   WS6_POOL_PREFIX [pool_v2_s]  WS6_USER_MODEL_PREFIX [user_model_ws3_v2_s]
#   WS6_PRERANK_PREFIX [unset; e.g. prerank_ce_v2_s: when artifacts/ws5/<prefix>{seed} is published by the
#                       scoring step, also report its top-200 view (headline); else the seq top-200 view]
#   WS6_WORKERS [2] (group building, ~3 GB each)  WS6_TEACHER_JOBS [2] (~3 GB each)  WS6_EPOCHS [3]
#   WS6_ABLATIONS [0]  WS6_ABLATION_FRACTION [1.0; 0.2 on CPU]
# Inputs under $MMRR_SHARED_ROOT: data/microlens, SHA256SUMS, seed_outputs (V2 frozen validation ranks,
#   emb/clip-vit-b32), artifacts/ws3/aligned_v1 (vectors + semantic ids, full and fold0..4),
#   artifacts/ws4/${WS6_USER_MODEL_PREFIX}{seed} (full + fold0..4), artifacts/ws5/${WS6_POOL_PREFIX}{seed}
#   (train/fold{k}.npz, val/candidates.jsonl).
# Output: $MMRR_OUTPUT_ROOT/ws6_results_s{seeds}.tar (+ .sha256). WS6 publishes ranker_v2_s{seed} from it.
#   In $WS6_RESULTS_DIR: ws6_results_s{seeds}.tar.part00, .part01, ... + .tar.sha256 + .parts.sha256;
#   cat ws6_results_s{seeds}.tar.part* > ws6_results_s{seeds}.tar && sha256sum -c ws6_results_s{seeds}.tar.sha256
# Time on 4 CPU cores, per seed: groups ~15 min, main ranker ~35 min, fold rankers ~75 min, teacher ~40 min,
# scoring ~10 min (about 3 h); on a GPU the training steps take minutes.
set -euo pipefail
: "${MMRR_SHARED_ROOT:?set MMRR_SHARED_ROOT to the copy of the shared bundle}"
SEEDS="${WS6_SEEDS:-2025 2026 2027}"
POOL_PREFIX="${WS6_POOL_PREFIX:-pool_v2_s}"
UM_PREFIX="${WS6_USER_MODEL_PREFIX:-user_model_ws3_v2_s}"
PRERANK_PREFIX="${WS6_PRERANK_PREFIX:-}"
WORKERS="${WS6_WORKERS:-2}"
TEACHER_JOBS="${WS6_TEACHER_JOBS:-2}"
ABLATION_FRACTION="${WS6_ABLATION_FRACTION:-1.0}"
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

  # 4. teacher scores (CPU; training folds in parallel, at most $TEACHER_JOBS at once)
  T="$RANKER/$MAIN/teacher"
  [ -f "$T/val/scores.npz" ] || python scripts/pipeline.py v3-ranker-teacher --run "$MAIN" --groups "$G" --folds '' \
    2>&1 | tee -a "$LOG_DIR/$MAIN-teacher.log"
  running=0
  for k in 0 1 2 3 4; do
    [ -f "$T/train/fold${k}_scores.npz" ] && continue
    python scripts/pipeline.py v3-ranker-teacher --run "$MAIN" --fold-runs "$MAIN-xfit" --folds "$k" --threads 1 \
      >> "$LOG_DIR/$MAIN-teacher.log" 2>&1 &
    running=$((running + 1))
    if [ "$running" -ge "$TEACHER_JOBS" ]; then wait -n; running=$((running - 1)); fi
  done
  wait
  for k in 0 1 2 3 4; do [ -f "$T/train/fold${k}_scores.npz" ] || { echo "teacher fold $k failed"; exit 1; }; done
  python scripts/pipeline.py v3-ranker-teacher --run "$MAIN" --fold-runs "$MAIN-xfit" --folds '' >> "$LOG_DIR/$MAIN-teacher.log" 2>&1

  # 5. validation scoring, latency, run record (prerank top-200 view when that prerank is published by now)
  if [ -n "$PRERANK_PREFIX" ] && [ -f "$MMRR_SHARED_ROOT/artifacts/ws5/${PRERANK_PREFIX}${seed}/MANIFEST.json" ]; then
    COARSE=(--coarse prerank,seq)
  elif [ -n "$PRERANK_PREFIX" ]; then
    echo "note: ${PRERANK_PREFIX}${seed} not published; reporting the seq top-200 view"
  fi
  if [ ! -f "$RANKER/$MAIN/metrics.json" ]; then
    python scripts/pipeline.py v3-score-ranker --run "$MAIN" --groups "$G" --benchmark 200 "${COARSE[@]}" \
      --record "$MAIN" --seed "$seed" 2>&1 | tee -a "$LOG_DIR/$MAIN.log"
  fi
done

# Optional ablations (design doc 8.5) on the first seed's groups; WS6_ABLATION_FRACTION of the training groups
if [ "$ABLATIONS" = "1" ]; then
  seed=$(echo "$SEEDS" | awk '{print $1}')
  POOL="${POOL_PREFIX}${seed}"; UM="${UM_PREFIX}${seed}"; G="ws6-groups-${POOL}"
  BASE=(--set 'pool="ws5"' --set "pool_artifact=\"$POOL\"" --set 'coarse="seq"'
        --set 'user_model="ws4"' --set "user_model_artifact=\"$UM\"" --set "seed=$seed" --set training.threads=4
        --set "training.epochs=$EPOCHS" --set training.patience=1 --set "training.data_fraction=$ABLATION_FRACTION")
  run_variant() {  # name, extra overrides...
    local name="$1"; shift
    [ -f "$RANKER/$name/metrics.json" ] && { echo "skip $name"; return; }
    python scripts/pipeline.py v3-fit-ranker --groups "$G" --run "$name" --device "$DEVICE" "${BASE[@]}" "$@" \
      2>&1 | tee -a "$LOG_DIR/$name.log"
    python scripts/pipeline.py v3-score-ranker --run "$name" --groups "$G" --benchmark 0 --coarse seq \
      2>&1 | tee -a "$LOG_DIR/$name.log"
  }
  U=(--set 'model.item_id="user_model"')
  run_variant "ws6-abl-base-s$seed"   "${U[@]}"   # same settings as the final run, at this data fraction
  run_variant ws6-abl-concat-s$seed   "${U[@]}" --set 'model.arch="concat"'
  run_variant ws6-abl-noid-s$seed     --set 'model.item_id="none"'
  run_variant ws6-abl-randid-s$seed   --set 'model.item_id="random"'
  run_variant ws6-abl-alpha0-s$seed   "${U[@]}" --set hardness_alpha=0.0
  run_variant ws6-abl-alpha2-s$seed   "${U[@]}" --set hardness_alpha=2.0
  run_variant ws6-abl-noroute-s$seed  "${U[@]}" --set 'model.drop_groups=["route"]'
  run_variant ws6-abl-nopop-s$seed    "${U[@]}" --set 'model.drop_groups=["pop"]'
  run_variant ws6-abl-h5-s$seed       "${U[@]}" --set model.history_cap=5
  run_variant ws6-abl-h20-s$seed      "${U[@]}" --set model.history_cap=20
  run_variant ws6-abl-last-s$seed     "${U[@]}" --set 'training.data="last_prefix"' --set training.data_fraction=1.0
  run_variant ws6-abl-last18k-s$seed  "${U[@]}" --set 'training.data="last_prefix_18k"' --set training.data_fraction=1.0
  run_variant ws6-abl-lr25-s$seed     "${U[@]}" --set training.lr=0.00025
fi

# Pack (no groups, no resume checkpoints), print the checksum, stop the instance
TAG="s$(echo $SEEDS | tr ' ' '_')"
OUT="$MMRR_OUTPUT_ROOT/ws6_results_${TAG}.tar"
rm -f "$OUT"
cd "$RANKER"
tar --exclude='groups' --exclude='last.pt' -cf "$OUT" $(for seed in $SEEDS; do ls -d ws6-final-s$seed ws6-final-s$seed-xfit-fold* ws6-abl-*-s$seed 2>/dev/null; done)
cd - > /dev/null
for seed in $SEEDS; do
  record="reports/v3/runs/ws6-final-s$seed.json"
  if [ -f "$record" ]; then tar -rf "$OUT" "$record"; else echo "warning: no $record"; fi
done
rm -rf "$MMRR_OUTPUT_ROOT/ws6_logs" && cp -r "$LOG_DIR" "$MMRR_OUTPUT_ROOT/ws6_logs" && tar -rf "$OUT" -C "$MMRR_OUTPUT_ROOT" ws6_logs
(cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" | tee "$(basename "$OUT").sha256")
if [ -n "${WS6_RESULTS_DIR:-}" ]; then
  # The shared project folder refuses single files above ~500 MB (a seed's tar is ~550 MB): copy the tar in
  # 400 MB parts plus the parts' checksums, check them there, and check the reassembled stream against .sha256.
  NAME="$(basename "$OUT")"
  (cd "$(dirname "$OUT")" && rm -f "$NAME".part* && split -b 400M -d -a 2 "$NAME" "$NAME.part" \
    && sha256sum "$NAME".part* > "${NAME%.tar}.parts.sha256")
  mkdir -p "$WS6_RESULTS_DIR" && rm -f "$WS6_RESULTS_DIR/$NAME" "$WS6_RESULTS_DIR/$NAME".part*
  cp "$OUT".part* "$OUT.sha256" "${OUT%.tar}.parts.sha256" "$WS6_RESULTS_DIR/"
  (cd "$WS6_RESULTS_DIR" && sha256sum -c "${NAME%.tar}.parts.sha256" \
    && [ "$(cat "$NAME".part* | sha256sum | cut -d' ' -f1)" = "$(cut -d' ' -f1 "$NAME.sha256")" ] \
    && echo "$NAME (reassembled): OK")
  echo "Copied to $WS6_RESULTS_DIR; reassemble with: cat $NAME.part* > $NAME && sha256sum -c $NAME.sha256"
else
  echo "Copy $OUT and $OUT.sha256 to /mnt/project-files/v3/aws_results/ws6/ (WS6 publishes ranker_v2_s{seed} from it)."
fi
if [ "${WS6_NO_SHUTDOWN:-0}" != "1" ]; then
  echo "Shutting down in 20 minutes."
  sudo shutdown -h +20
fi

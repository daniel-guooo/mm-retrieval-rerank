#!/usr/bin/env bash
# WS6 GPU job (EC2 g6e.xlarge, 1 x L40S): final ranker training on the V3 pool, 3 seeds, plus the
# full-data ablations of design doc 8.5. Idempotent and restartable: finished steps are skipped,
# training resumes from last.pt. At the end the results are packed into one tar (sha256 printed) and
# the instance shuts down 20 minutes later.
#
# Usage, from the repository root on the instance (branch v3 or the WS6 branch):
#   export MMRR_SHARED_ROOT=/data/v3          # copy of the shared bundle incl. artifacts/ws3, ws4, ws5
#   bash scripts/v3/run_ws6.sh                # WS6_ABLATIONS=0 to train only the 3 final seeds
#
# Inputs (from the shared bundle): data/microlens, seed_outputs/emb/clip-vit-b32, artifacts/ws3/*,
# artifacts/ws4/$WS6_USER_MODEL (full + fold0..4), artifacts/ws5/$WS6_POOL and $WS6_PRERANK.
# Output: $MMRR_OUTPUT_ROOT/ws6_results.tar (runs without groups/ and last.pt) -> copy to
# /mnt/project-files/v3/aws_results/ws6/.
set -euo pipefail
: "${MMRR_SHARED_ROOT:?set MMRR_SHARED_ROOT to the copy of the shared bundle}"
POOL="${WS6_POOL:-pool_v1}"
PRERANK="${WS6_PRERANK:-prerank_v1}"
USER_MODEL="${WS6_USER_MODEL:-user_model_idclip_v1_s2025}"
ABLATIONS="${WS6_ABLATIONS:-1}"
GROUPS="ws6-groups-${POOL}"
LOG_DIR="${WS6_LOG_DIR:-$HOME/ws6_logs}"
mkdir -p "$LOG_DIR"

source scripts/v3/setup_env.sh
[ -f "$MMRR_OUTPUT_ROOT/v3/data/queries/meta.json" ] || python scripts/pipeline.py v3-prepare-queries
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.cuda.get_device_name(0))"

BASE=(--set 'pool="ws5"' --set "pool_artifact=\"$POOL\"" --set 'coarse="prerank"' --set "prerank_artifact=\"$PRERANK\""
      --set 'user_model="ws4"' --set "user_model_artifact=\"$USER_MODEL\"")

# 1. groups (CPU, 4 processes, ~20 min); restartable per fold
if [ ! -f "$MMRR_OUTPUT_ROOT/v3/ranker/$GROUPS/groups/meta.json" ]; then
  python scripts/pipeline.py v3-prepare-ranker --run "$GROUPS" --workers 4 "${BASE[@]}" 2>&1 | tee "$LOG_DIR/prepare.log"
fi

run_variant() {  # name, extra overrides...
  local name="$1"; shift
  local dir="$MMRR_OUTPUT_ROOT/v3/ranker/$name"
  if [ -f "$dir/metrics.json" ]; then echo "skip $name (done)"; return; fi
  python scripts/pipeline.py v3-fit-ranker --groups "$GROUPS" --run "$name" --device cuda "${BASE[@]}" "$@" \
    2>&1 | tee -a "$LOG_DIR/$name.log"
  python scripts/pipeline.py v3-score-ranker --run "$name" --groups "$GROUPS" --benchmark 0 --keep 200 \
    2>&1 | tee -a "$LOG_DIR/$name.log"
}

# 2. final configuration, 3 seeds
for seed in 2025 2026 2027; do
  run_variant "ws6-final-s$seed" --set "seed=$seed" --set 'model.item_id="user_model"' --set training.threads=4
done

# 3. ablations (design doc 8.5), seed 2025, full data
if [ "$ABLATIONS" = "1" ]; then
  A=(--set seed=2025 --set training.threads=4)
  run_variant ws6-abl-concat-s2025      "${A[@]}" --set 'model.item_id="user_model"' --set 'model.arch="concat"'
  run_variant ws6-abl-noid-s2025        "${A[@]}" --set 'model.item_id="none"'
  run_variant ws6-abl-randid-s2025      "${A[@]}" --set 'model.item_id="random"'
  run_variant ws6-abl-alpha0-s2025      "${A[@]}" --set 'model.item_id="user_model"' --set hardness_alpha=0.0
  run_variant ws6-abl-alpha2-s2025      "${A[@]}" --set 'model.item_id="user_model"' --set hardness_alpha=2.0
  run_variant ws6-abl-noroute-s2025     "${A[@]}" --set 'model.item_id="user_model"' --set 'model.drop_groups=["route"]'
  run_variant ws6-abl-noattn-s2025      "${A[@]}" --set 'model.item_id="user_model"' --set model.target_attention=false
  run_variant ws6-abl-h5-s2025          "${A[@]}" --set 'model.item_id="user_model"' --set model.history_cap=5
  run_variant ws6-abl-h20-s2025         "${A[@]}" --set 'model.item_id="user_model"' --set model.history_cap=20
  run_variant ws6-abl-last40k-s2025     "${A[@]}" --set 'model.item_id="user_model"' --set 'training.data="last_prefix"'
  run_variant ws6-abl-last18k-s2025     "${A[@]}" --set 'model.item_id="user_model"' --set 'training.data="last_prefix_18k"'
  run_variant ws6-abl-w128-s2025        "${A[@]}" --set 'model.item_id="user_model"' --set model.width=128
fi

# 4. pack results (no groups, no resume checkpoints) and stop the instance
cd "$MMRR_OUTPUT_ROOT/v3/ranker"
tar --exclude='groups' --exclude='last.pt' -cf "$MMRR_OUTPUT_ROOT/ws6_results.tar" ws6-final-* ws6-abl-* 2>/dev/null \
  || tar --exclude='groups' --exclude='last.pt' -cf "$MMRR_OUTPUT_ROOT/ws6_results.tar" ws6-final-*
cp -r "$LOG_DIR" "$MMRR_OUTPUT_ROOT/ws6_logs" && tar -rf "$MMRR_OUTPUT_ROOT/ws6_results.tar" -C "$MMRR_OUTPUT_ROOT" ws6_logs
sha256sum "$MMRR_OUTPUT_ROOT/ws6_results.tar"
echo "Copy $MMRR_OUTPUT_ROOT/ws6_results.tar to /mnt/project-files/v3/aws_results/ws6/. Shutting down in 20 minutes."
sudo shutdown -h +20

#!/usr/bin/env bash
set -euo pipefail

mode=${1:-smoke}
case "$mode" in
  smoke|train|evaluate|all) ;;
  *) echo "Usage: bash scripts/run_shortlist_qwen.sh [smoke|train|evaluate|all]" >&2; exit 2 ;;
esac

repo=$(cd "$(dirname "$0")/.." && pwd)
work=${MMRR_WORK:-"$HOME/mmrr-work"}
python_bin=${MMRR_PYTHON:-"$work/mm-retrieval-rerank/.venv/bin/python"}
run=${MMRR_RUN:-"$work/outputs/shortlist_qwen_v1"}
parent=${MMRR_SFT:-"$work/outputs/final/sft_random_2025/adapter"}
existing_scores=${MMRR_ORIGINAL_SCORES:-"$work/outputs/qwen_lightgbm_top20_sft_2025/qwen_scores/scores.jsonl"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export MMRR_DATA_ROOT=${MMRR_DATA_ROOT:-"$work/data"}
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$repo"
manifest="$repo/outputs/behavior_ranker/top20.jsonl"
examples="$repo/outputs/stage4/training/pairs.jsonl"
reference="$repo/manifests/microlens/val_interest_max_last_025_a0p5_top100.jsonl"
model=${MMRR_QWEN_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
revision=66285546d2b821cf421d4f5eb2576359d3770cd3

test -x "$python_bin"
test -f "$MMRR_DATA_ROOT/microlens/Microlens_titles.csv"
test -d "$MMRR_DATA_ROOT/microlens/images"
test -f "$parent/adapter_model.safetensors"
test -f "$manifest"
test -f "$examples"
mkdir -p "$run"

pipeline() {
  "$python_bin" -u scripts/pipeline.py "$@"
}

train_one() {
  local stage=$1 dest=$2
  shift 2
  local resume=()
  if [[ -f "$dest/adapter/adapter_model.safetensors" && -f "$dest/adapter/mmrr.json" ]]; then
    return
  fi
  if [[ -f "$dest/run.json" ]]; then
    resume=(--resume)
  fi
  pipeline train --stage "$stage" --examples "$examples" --model "$model" --revision "$revision" \
    --sft-adapter "$parent" --precision bf16 --seed 2025 --lr 2e-5 --output "$dest" \
    --batch-size 1 "$@" "${resume[@]}"
}

score_one() {
  local dest=$1
  shift
  pipeline score --manifest "$manifest" --model "$model" --revision "$revision" \
    --precision bf16 --sft-adapter "$parent" --hits-only --shard-users 8 --output "$dest" "$@"
}

evaluate_one() {
  local dest=$1
  shift
  if [[ ! -f "$dest/metrics.json" ]]; then
    pipeline evaluate --manifest "$manifest" --popularity --reference-content "$reference" \
      --output "$dest" "$@"
  fi
}

compare_one() {
  local baseline=$1 variant=$2 result=$3
  if [[ ! -f "$result" ]]; then
    pipeline compare --baseline "$baseline/ranks.jsonl" --variant "$variant/ranks.jsonl" --output "$result"
  fi
}

if [[ "$mode" == smoke ]]; then
  pipeline preflight --gpu
  for stage in shortlist-sft pairwise; do
    train_one "$stage" "$run/smoke/$stage" --accumulation 1 --max-steps 2 --save-steps 1
    score_one "$run/smoke/score-$stage" --adapter "$run/smoke/$stage/adapter" --max-users 8
    test "$(wc -l < "$run/smoke/score-$stage/scores.jsonl")" -eq 8
  done
fi

if [[ "$mode" == train || "$mode" == all ]]; then
  for stage in shortlist-sft pairwise; do
    train_one "$stage" "$run/$stage" --accumulation 8 --epochs 1 --save-steps 100
  done
fi

if [[ "$mode" == evaluate || "$mode" == all ]]; then
  baseline="$run/val/lightgbm"
  evaluate_one "$baseline"
  for stage in original shortlist-sft pairwise; do
    scores="$run/score-$stage/scores.jsonl"
    if [[ "$stage" == original ]]; then
      if [[ -f "$existing_scores" ]]; then
        scores="$existing_scores"
      else
        score_one "$run/score-$stage"
      fi
    else
      score_one "$run/score-$stage" --adapter "$run/$stage/adapter"
    fi
    wrapped="$run/val/$stage"
    evaluate_one "$wrapped" --scores "$scores"
    compare_one "$baseline" "$wrapped" "$wrapped/paired-vs-lightgbm.json"
    if [[ "$stage" != original ]]; then
      compare_one "$run/val/original" "$wrapped" "$wrapped/paired-vs-original.json"
    fi
    fused="$run/val/$stage-fused"
    if [[ ! -f "$run/fused-$stage.jsonl" ]]; then
      pipeline fuse --manifest "$manifest" --scores "$scores" --weight 0.2 --output "$run/fused-$stage.jsonl"
    fi
    evaluate_one "$fused" --scores "$run/fused-$stage.jsonl"
    compare_one "$baseline" "$fused" "$fused/paired-vs-lightgbm.json"
  done
  compare_one "$run/val/shortlist-sft" "$run/val/pairwise" "$run/val/paired-objective.json"
fi

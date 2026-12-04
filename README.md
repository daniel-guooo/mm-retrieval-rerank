# Retrieval-Augmented Multimodal Reranking

**English** | [中文](README_ZH.md)

A CMU 18-794 course project. On the MicroLens subset released with HaNoRec, a frozen CLIP model retrieves candidates from the full catalog, and Qwen2.5-VL-3B-Instruct then scores each candidate individually to predict the next short video a user will watch. The project compares random full-catalog negatives with retrieved negatives, and evaluates SFT, DPO, and a HaNoRec-style variant on the same candidate sets.

<p align="center">
  <img src="reports/figures/pipeline_overview.jpg" alt="Pipeline: frozen CLIP retrieval, pointwise Qwen2.5-VL reranking, and reranker adaptation" width="100%">
</p>
<p align="center"><b>Figure 1.</b> System overview. (a) Frozen CLIP encoders fuse title and image embeddings and retrieve the Top-100 candidates by 0.75 × best history match + 0.25 × latest match, excluding history items. (b) Qwen2.5-VL-3B reads the ordered history titles plus one candidate's title and image, and ranks candidates by <code>log P(Yes) − log P(No)</code>. (c) Training only: LoRA SFT on random or retrieved negatives, followed by DPO or HaNoRec-style training.</p>

## Method

1. **Full-catalog retrieval.** CLIP ViT-B/32 title and image embeddings are cached for all 19,220 items. Each candidate is scored by a 0.75 / 0.25 weighting of its maximum similarity to any history item and its similarity to the most recent interaction. The main experiments use a fixed natural Top-100 candidate set.
2. **Pointwise reranking.** Qwen receives up to five of the most recent history titles together with one candidate's title and image, and candidates are ranked by `log P(Yes) − log P(No)`. Formal training uses a fixed set of 18,000 training users, each with 1 positive and 4 negatives. Both negative groups exclude every item observed in the user's training sequence. The retrieved group samples from the original Top-50.
3. **Training comparisons.** Both SFT groups start from the Qwen base model. For each seed, the two DPO groups and the two HaNoRec groups share that seed's SFT random adapter as both initialization and frozen reference. HaNoRec adds HaRS, based on the full-catalog nearest-neighbor distribution, and NoDO, a LoRA noise regularizer.

## Verified Validation Results

The results below come from **5,000 validation users**; the fixed candidate sets recall **499 targets**. All metrics are end-to-end, with the 4,501 retrieval misses counted as zero. CLIP Recall@10 / 20 / 50 / 100 is **3.02% / 4.50% / 7.14% / 9.98%**.

| Method | Training seed | HR@3 | HR@10 | NDCG@3 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| CLIP original order | — | 1.28% | 3.02% | 0.01008 | 0.01607 |
| Zero-shot Qwen | — | 0.82% | 2.44% | 0.00631 | 0.01202 |
| CLIP / zero-shot rank fusion | — | 1.28% | 3.02% | 0.01008 | 0.01607 |
| SFT · random | 2025 | 2.60% | 4.96% | 0.01971 | 0.02817 |
| SFT · retrieved | 2025 | 1.20% | 2.74% | 0.00895 | 0.01409 |
| DPO · random | 2025 | 2.58% | 5.24% | 0.01992 | 0.02952 |
| DPO · retrieved | 2025 | 1.44% | 3.70% | 0.01075 | 0.01857 |
| SFT · random | 2026 | 2.72% | 5.02% | 0.02080 | 0.02884 |
| SFT · retrieved | 2026 | 1.28% | 2.74% | 0.01059 | 0.01581 |

- **Random negatives perform better.** SFT random achieves higher NDCG@10 than SFT retrieved for both seeds 2025 and 2026, by **+0.01408** and **+0.01303** respectively, and both paired-bootstrap 95% intervals lie above zero. The same comparison between the two 2025 DPO groups also favors random (**+0.01095**). The 2026 SFT random and SFT retrieved runs were trained in different GPU environments, so reproductions should note this condition.
- **The current best point estimate is DPO random 2025.** It reaches **5.24%** HR@10 and **0.02952** NDCG@10. Relative to its SFT random starting point, the NDCG@10 gain is **+0.00135** with a 95% interval of **[−0.00030, +0.00311]**, which is not yet enough to confirm an additional benefit from DPO.
- **Retrieval and reranking each have a bottleneck.** 90.02% of targets never enter the candidate set. Among the 499 users whose target was retrieved, DPO random 2025 raises conditional HR@10 from CLIP's **30.26%** to **52.51%**. In a single-query Top-100 trial on an L40S with candidate batch size 1, CPU retrieval P50 is about **6.15 ms** and Qwen reranking P50 is about **12.83 s**.

This snapshot verifies **6 trained and validated experiment groups**. Formal HaNoRec validation, the remaining training seeds, and frozen test-set results are still pending. Full retrieval stratification, conditional metrics, paired analyses, timing, and reproduction records are in the [MicroLens validation report](reports/microlens_validation_report.md).

## Running and Reproducing

- The [MicroLens runbook](docs/final_pipeline.md) covers the single-GPU environment, training, resuming from checkpoints, scoring, and testing.
- The [data and output interfaces](docs/interfaces.md) describe the directory conventions for `MMRR_DATA_ROOT` and `MMRR_OUTPUT_ROOT`.
- The [Qwen reranking handoff guide](docs/qwen_lab_handoff.md) preserves the archived candidate settings. Reproduction can start from the [zero-shot scores on natural candidates](reports/rerank/interest100_hits/val.jsonl).
- The [final results template](reports/final_results_template.md) is to be filled in once all seed and test results are available.

The archived baseline can be recomputed on CPU from the repository root. Choose an output directory that has not been used before.

```bash
python -m pip install -e . numpy pillow
python scripts/pipeline.py evaluate --manifest manifests/microlens/val_interest_max_last_025_a0p5_top100.jsonl --scores reports/rerank/interest100_hits/val.jsonl --catalog-size 19220 --output outputs/archive_check
```

When running `pipeline.py report` on an unpacked experiment snapshot, point `--results` at its `outputs/final/val`. The locations of report directories, weights, and training logs are listed in the [artifact index](reports/microlens_validation_report.md#artifact-index).

## Repository Guide

| Path | Contents |
|---|---|
| `src/mmrr/data/`, `src/mmrr/models/` | Data loading, candidate prompts, CLIP encoding, Qwen scoring |
| `src/mmrr/train.py`, `src/mmrr/hars.py` | LoRA training, DPO and HaNoRec, HaRS nearest-neighbor preprocessing |
| `scripts/pipeline.py`, `src/mmrr/eval/` | Entry points for training, scoring, comparison, aggregation, and the recommendation demo |
| `manifests/microlens/`, `configs/` | Fixed candidate manifests and the experiment matrix |
| `reports/` | Validation analysis, historical retrieval and reranking experiments, results template |

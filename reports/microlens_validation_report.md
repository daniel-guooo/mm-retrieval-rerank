# Retrieval-Augmented Multimodal Reranking on MicroLens

CMU 18-794 Course Project · Validation report

EC2 export `mmrr-aws-20261204_045227` and the two lab HaNoRec validation handoffs

## Abstract

We use frozen CLIP to retrieve items from a 19,220-item catalog and fine-tune Qwen2.5-VL-3B to rerank the retrieved candidates. On 5,000 MicroLens validation users, Top-50 retrieval recovers 357 next items and Top-100 recovers 499. Zero-shot Qwen lowers end-to-end NDCG@10 from 0.01607 to 0.01202. DPO with random negatives reaches the highest observed NDCG@10 of 0.02952 and HR@10 of 5.24%. Its incremental gain over its SFT parent is small and the paired confidence interval includes zero. Random negatives lead in both observed SFT seeds and in the seed-2025 DPO pair. In seed 2025, HaNoRec raises NDCG@10 by 0.00977 over retrieved DPO and lowers it by 0.00221 relative to random DPO. Those contrasts span different GPU and software environments. The combined artifacts verify all six seed-2025 validation runs and the two seed-2026 SFT runs. Frozen test results are pending.

## 1. Task, data, and methods

The project proposal formulates three questions about retrieval coverage and model evaluations (RQ1), random versus retrieved negatives (RQ2), and the added value of HaNoRec (RQ3). This report follows the proposal's validation protocol and continues the midterm's retrieval, natural-candidate reranking, and target-injection analyses.

We use the HaNoRec-processed MicroLens release. Its user-disjoint splits contain 40,000 train, 5,000 validation, and 5,000 test sequences. The last item is the next-interaction target. Up to five preceding items in release order form the history. The formal training runs use a fixed manifest of 18,000 train users. Both sampling strategies retain all 18,000 users and produce 90,000 pointwise rows per seed, comprising 18,000 positives and 72,000 negatives.

**Retrieval.** Frozen CLIP ViT-B/32 encodes titles and images as unit 512-dimensional vectors. The cache uses the Hugging Face checkpoint openai/clip-vit-base-patch32 at commit 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268. We normalize the equal-weighted combination of title and image features. For a candidate, the retrieval score is 0.75 times its maximum similarity to a history item plus 0.25 times its similarity to the most recent item. Exact CPU search excludes history items and produces the fixed Top-100 manifest used for the main reranking comparisons. The midterm selected this retriever on validation recall.

**Pointwise scoring.** Qwen receives the history titles plus one candidate title and image. The prompt is `onerec@v1` and bounds candidate pixels to 50,176–200,704. The reranker computes the deterministic single-token margin $\log P(\mathrm{Yes})-\log P(\mathrm{No})$ using an FP32 final projection with the BF16 backbone. All methods reorder the same candidates.

| Training method | Objective and starting point |
|---|---|
| SFT | LoRA on base Qwen with cross-entropy at the answer position. The interacted target is labeled Yes and each sampled alternative is labeled No. |
| DPO | For the same candidate prompt, the correct Yes/No is chosen and the opposite answer is rejected. The pointwise logistic preference loss compares the policy margin with the frozen reference margin. Both negative strategies start from the same seed's SFT random adapter merged into base Qwen. |
| HaNoRec adaptation | Uses the same SFT reference and adds HaRS and NoDO. HaRS derives a hardness factor from the distance between the positive and negative items' sorted top-10 neighbor-score distributions and modulates the preference scale with microbatch statistics. NoDO applies Gaussian perturbations to the policy's active LoRA branches during training. |

Random negatives come from the unobserved catalog. Retrieved negatives come from eligible items in original CLIP ranks 1–50. Both samplers exclude every item observed in the user's entire training sequence and draw four distinct negatives. Their constructed No labels encode missing observation. The snapshots contain 356 of 72,000 random negatives in the retriever's Top-100 for seed 2025 and 393 of 72,000 for seed 2026 (0.49% and 0.55%). Every retrieved negative is drawn from the Top-50 by design.

Formal runs use Qwen2.5-VL-3B-Instruct at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`, BF16, one epoch, learning rate $10^{-4}$, LoRA rank 8, alpha 32, and dropout 0.05. LoRA targets language attention and MLP projections while the vision encoder is frozen. The SFT microbatch and accumulation are 2 × 8 (5,625 optimizer steps). DPO and HaNoRec use 3 × 8 (3,750 steps), DPO $\beta=0.1$, and HaNoRec uses NoDO $\sigma=0.05$.

## 2. Evaluation protocol

HR@k records whether the next item is in the first $k$ ranks. With one relevant item, its NDCG@k contribution is $1/\log_2(r+1)$ for rank $r\le k$ and zero otherwise. Primary end-to-end metrics average over all 5,000 validation users. Conditional metrics average over the 499 targets that enter the Top-100. A missing target contributes zero for any reordering of its original candidates, so the hit-only scoring job produces the same primary metrics as scoring all validation users with the same candidates. It scores 49,900 candidate prompts. A serving request scores its $K$ candidates without knowing the target.

The project selects rerankers by validation NDCG@10. Confidence intervals below are 95% percentile intervals from 2,000 paired user bootstrap resamples. Each resample uses the same validation users for both methods. These intervals measure evaluation-user variation for fixed trained models. The retriever was already selected on validation. Model retraining and hardware variation require separate evidence.

## 3. RQ1 — Retrieval coverage and work

The baseline retrieval comparisons below are from the midterm. Stage 2 uses the final row.

| Retriever | Recall@50 | Recall@100 |
|---|---:|---:|
| Training-set popularity | 1.50% | 3.64% |
| Title only | 3.74% | 5.20% |
| Image only | 4.46% | 6.94% |
| CLIP equal fusion, mean history | 6.16% | 8.52% |
| CLIP equal fusion, recency-weighted mean | 6.48% | 8.84% |
| CLIP equal fusion, 0.75 maximum + 0.25 recent | 7.14% | 9.98% |

The chosen retriever yields Recall@10/20/50/100 of **3.02% / 4.50% / 7.14% / 9.98%**. Expanding from 50 to 100 candidates recovers 142 more targets and doubles scoring work. The Top-100 lists collectively contain 15,573 of the 19,220 catalog items (81.02% catalog coverage). Target recall is substantially lower because coverage counts any item retrieved for any user. The 0.50 maximum + 0.50 recent ablation has lower Recall@100 (9.18%) and higher pre-reranking HR@10 (3.10% versus 3.02%), making the choice of retrieval objective consequential.

| Target occurrences in the full training TSV | Validation users | Hits at 100 | Recall@100 |
|---|---:|---:|---:|
| 0 | 23 | 1 | 4.35% |
| 1–10 | 880 | 93 | 10.57% |
| 11–100 | 3,903 | 369 | 9.45% |
| 101 or more | 194 | 36 | 18.56% |

The most frequent bucket has the highest observed recall, while the coldest bucket contains only 23 users. The reranker can recover placement only for items already in the shortlist. At this candidate budget a perfect reranker would have HR@10 and NDCG@10 of at most 9.98%.

A full-catalog Qwen pass would evaluate 19,220 candidates for each query. Top-50 and Top-100 require 50 and 100 candidate evaluations, respectively. Those are roughly **384× and 192× reductions in candidate evaluation count**. The latency measurements below describe the measured shortlist pipeline.

## 4. RQ2 — Natural-candidate ranking and negative sampling

### End-to-end metrics across all 5,000 users

| Method | Seed | HR@3 | HR@10 | NDCG@3 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| CLIP order | — | 1.28% | 3.02% | 0.01008 | 0.01607 |
| Zero-shot Qwen | — | 0.82% | 2.44% | 0.00631 | 0.01202 |
| CLIP / zero-shot rank fusion | — | 1.28% | 3.02% | 0.01008 | 0.01607 |
| SFT random | 2025 | 2.60% | 4.96% | 0.01971 | 0.02817 |
| SFT retrieved | 2025 | 1.20% | 2.74% | 0.00895 | 0.01409 |
| DPO random | 2025 | 2.58% | 5.24% | 0.01992 | 0.02952 |
| DPO retrieved | 2025 | 1.44% | 3.70% | 0.01075 | 0.01857 |
| HaNoRec random | 2025 | 2.50% | 4.88% | 0.01880 | 0.02731 |
| HaNoRec retrieved | 2025 | 2.60% | 4.98% | 0.01982 | 0.02834 |
| SFT random | 2026 | 2.72% | 5.02% | 0.02080 | 0.02884 |
| SFT retrieved | 2026 | 1.28% | 2.74% | 0.01059 | 0.01581 |

The CLIP and zero-shot rank fusion tested Qwen weights of 0, 0.25, 0.50, 0.75, and 1. On validation, the best weight is 0.0, which reproduces CLIP's order. This baseline uses zero-shot Qwen and leaves fusion with trained adapters as an open experiment.

### Conditional metrics across the 499 retrieval hits

| Method | Seed | HR@3 | HR@10 | NDCG@3 | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| CLIP order | — | 12.83% | 30.26% | 0.10096 | 0.16103 |
| Zero-shot Qwen | — | 8.22% | 24.45% | 0.06327 | 0.12042 |
| CLIP / zero-shot rank fusion | — | 12.83% | 30.26% | 0.10096 | 0.16103 |
| SFT random | 2025 | 26.05% | 49.70% | 0.19751 | 0.28226 |
| SFT retrieved | 2025 | 12.02% | 27.45% | 0.08963 | 0.14118 |
| DPO random | 2025 | 25.85% | 52.51% | 0.19956 | 0.29579 |
| DPO retrieved | 2025 | 14.43% | 37.07% | 0.10771 | 0.18607 |
| HaNoRec random | 2025 | 25.05% | 48.90% | 0.18833 | 0.27364 |
| HaNoRec retrieved | 2025 | 26.05% | 49.90% | 0.19856 | 0.28398 |
| SFT random | 2026 | 27.25% | 50.30% | 0.20841 | 0.28898 |
| SFT retrieved | 2026 | 12.83% | 27.45% | 0.10614 | 0.15838 |

DPO random 2025 improves the median target rank on the hit subset from 26 to 9. Relative to CLIP, 158 targets enter the top ten and 47 leave it, for a net gain of 111 across the 5,000-user validation set. This explains the HR@10 change from 3.02% to 5.24% without a change in candidate recall. Zero-shot Qwen moves the median rank from 26 to 30, with 69 targets entering and 98 leaving the top ten.

![Measured NDCG at 10 and paired confidence intervals on fixed natural MicroLens candidates](figures/microlens_validation_snapshot.png)

### Paired differences

Each row reports the first model minus the second. HR differences are percentage points. The intervals compare the same natural candidates and the same 5,000 users.

| Contrast | Δ HR@10 and 95% CI (pp) | Δ NDCG@10 and 95% CI |
|---|---:|---:|
| Zero-shot Qwen − CLIP | −0.58 [−1.10, −0.08] | −0.00405 [−0.00728, −0.00108] |
| SFT random − CLIP (2025) | +1.94 [+1.38, +2.48] | +0.01210 [+0.00846, +0.01562] |
| DPO random − CLIP (2025) | +2.22 [+1.66, +2.80] | +0.01345 [+0.00982, +0.01710] |
| SFT random − SFT retrieved (2025) | +2.22 [+1.64, +2.82] | +0.01408 [+0.01035, +0.01789] |
| SFT random − SFT retrieved (2026) | +2.28 [+1.76, +2.86] | +0.01303 [+0.00944, +0.01680] |
| DPO random − DPO retrieved (2025) | +1.54 [+1.02, +2.08] | +0.01095 [+0.00736, +0.01454] |
| DPO random − its SFT random parent (2025) | +0.28 [−0.02, +0.58] | +0.00135 [−0.00030, +0.00311] |
| DPO retrieved − its SFT random parent (2025) | −1.26 [−1.80, −0.74] | −0.00960 [−0.01315, −0.00604] |
| DPO retrieved − SFT retrieved (2025) | +0.96 [+0.56, +1.38] | +0.00448 [+0.00247, +0.00661] |
| HaNoRec random − DPO random (2025) | −0.36 [−0.66, −0.06] | −0.00221 [−0.00384, −0.00057] |
| HaNoRec retrieved − DPO retrieved (2025) | +1.28 [+0.78, +1.80] | +0.00977 [+0.00633, +0.01319] |
| HaNoRec retrieved − HaNoRec random (2025) | +0.10 [−0.10, +0.30] | +0.00103 [+0.00005, +0.00204] |

**Sampling.** Random negatives give higher HR@10 and NDCG@10 in both observed SFT seeds. The 2025 DPO pair supports the same direction while holding the reference model fixed. Retrieved negatives are drawn from a much narrower, high-content-similarity pool. Some unobserved items may be plausible next interactions, making the No labels noisier. This remains a hypothesis and the current runs lack an exposure or dislike label that could test it directly. SFT retrieved has a lower training loss in the 2025 pair (0.31657 versus 0.38526) while ranking worse on validation. Losses average over different labeled examples and measure fit to their respective sampling distributions.

**Training objective.** DPO random reaches the highest observed end-to-end NDCG@10, 83.7% above CLIP. The isolated comparison with its SFT random parent gives a 4.8% relative point-estimate increase, with an interval that includes zero. DPO retrieved exceeds SFT retrieved on this validation set, and the two runs use different initialization paths. Its actual parent is SFT random, which remains stronger than DPO retrieved under the same validation protocol.

### Descriptive SFT results across available seeds

| Method | Seeds | HR@3 mean ± SD | HR@10 mean ± SD | NDCG@3 mean ± SD | NDCG@10 mean ± SD |
|---|---:|---:|---:|---:|---:|
| SFT random | 2 | 2.66% ± 0.08 pp | 4.99% ± 0.04 pp | 0.02026 ± 0.00077 | 0.02850 ± 0.00047 |
| SFT retrieved | 2 | 1.24% ± 0.06 pp | 2.74% ± 0.00 pp | 0.00977 ± 0.00117 | 0.01495 ± 0.00121 |

The SD uses the two available seeds. Both 2025 SFT runs and SFT retrieved 2026 ran on AWS L40S with PyTorch 2.5.1+cu124. The verified SFT random 2026 handoff used a lab RTX PRO 5000 Blackwell with PyTorch 2.7.1+cu128. The 2026 contrast and two-seed summary therefore include platform variation.

## 5. RQ3 — HaNoRec and diagnostic scope

Both formal seed-2025 HaNoRec runs are complete. Their handoffs include final adapters, training settings and metrics, raw scores, and verified ranks for all 5,000 validation users. The runs share the SFT random parent fingerprint and validation manifest with the DPO comparisons. Training configurations match the corresponding DPO runs apart from the objective stage and the hashes of the input artifacts, which for HaNoRec include HaRS. HaNoRec ran on a lab RTX 3080 with PyTorch 2.7.1+cu128, while DPO ran on an AWS L40S with PyTorch 2.5.1+cu124. The paired intervals quantify differences between these trained runs on the same users. Attributing the differences to HaRS and NoDO alone would require training under a common environment, and assigning gains to either component would require separate ablations.

**Matched negative samplers.** HaNoRec retrieved moves 117 targets into the top ten and 53 out relative to DPO retrieved, for a net gain of 64 users. The median target rank among retrieval hits improves from 17 to 11. HaNoRec random moves 20 targets into the top ten and 38 out relative to DPO random, for a net loss of 18 users. The median target rank goes from 9 to 11. The paired HR@10 and NDCG@10 intervals support opposite directions for the two comparisons.

**Retrieved versus random within HaNoRec.** With the same lab platform and training seed, the retrieved run leads slightly on NDCG@10. Its paired interval stays just above zero, while the HR@10 interval includes zero. This gives limited, metric-specific support for the proposal's retrieval-aware HaNoRec hypothesis in seed 2025. DPO random remains the leading validation point estimate on both HR@10 and NDCG@10.

The midterm's earlier zero-shot target-injection diagnostic uses 500 sampled retrieval misses and replaces one of 100 candidates with the hidden target. On this constructed set, HR@10 changes from 8.20% at insertion to 9.40% after reranking, with a 95% interval of 6.8%–12.0%. A uniform ranking gives a 10% reference expectation. This diagnostic concerns selected retrieval failures with the target made available. The natural-candidate validation tables use unmodified candidate sets. Reproduction of the original HaNoRec AUC and ten-candidate protocol, image masking, history-image and prompt variants, difficulty bands 1–10 vs 41–50, and a matched Top-50 adapter benchmark are open.

## 6. Efficiency

On the L40S, CLIP's offline catalog encoding takes **153.30 s** (173.80 s including the full cache job) and writes **75.24 MiB** of cache files. Offline full-catalog Qwen HaRS preprocessing takes **98.36 min**, producing a **0.60 MiB** neighbor artifact. Both costs are offline.

The online pilot measures 20 validation queries after 3 warmup queries, with exact CPU retrieval and the base Qwen scoring path on one L40S. Batch size counts candidate prompts within a query.

| Budget / candidate batch | Retrieval P50 / P95 | Rerank P50 / P95 | Throughput | Peak allocated GPU memory |
|---|---:|---:|---:|---:|
| Top-100 / 1 | 6.15 / 6.34 ms | 12.83 / 12.90 s | 0.0780 queries/s | 7.37 GiB |
| Top-100 / 4 | 6.13 / 6.34 ms | 22.89 / 23.36 s | 0.0436 queries/s | 10.51 GiB |

In this pilot, Qwen dominates latency and batching four candidates is slower. These measurements cover the base Qwen path on this hardware and prompt. The midterm recorded a separate Top-50 measurement on RTX 4090 and ran two Top-100 jobs concurrently. A matched, same-device Top-50 versus Top-100 comparison at serving settings remains open, as do isolated measurements with the chosen adapters or FAISS.

The AWS SFT runs with complete final metrics take **8.64–8.76 h** of reported training time. DPO retrieved 2025 takes **12.53 h**. The DPO random 2025 log records a resume, so the final Trainer runtime describes the resumed segment. Its validation metrics describe the finished adapter.

On the lab RTX 3080, the reported Trainer runtimes for HaNoRec random and retrieved are **19.36 h** and **7.10 h**, with peak allocated memory of **10.41 GiB** and **10.47 GiB**, respectively. These measurements describe the recorded training runs. The handoff metrics alone leave the cause of the runtime gap unresolved.

## 7. Experiment status and limitations

| Method | 2025 | 2026 | 2027 |
|---|---|---|---|
| SFT random | Verified | Verified (lab handoff) | Pending |
| SFT retrieved | Verified | Verified | Pending |
| DPO random | Verified | Checkpoint 3400/3750 in export | Pending |
| DPO retrieved | Verified | Pending in export | Pending |
| HaNoRec random | Verified (lab handoff) | Pending | Pending |
| HaNoRec retrieved | Verified (lab handoff) | Pending | Pending |

Eight of 18 planned trained-run validation entries are verified in the combined artifacts, including every seed-2025 variant. Once the validation selection is fixed, the proposal calls for evaluation on the held-out 5,000-user test split with natural candidates. The test result and three-seed ranking summary remain open. The fixed validation design answers questions about this processed MicroLens release, fixed retriever, prompt, and training budget.

## Artifact index

The EC2 export and two lab HaNoRec handoffs supply the metrics and matching ranks. All eleven rows, including three baselines, share the same candidate manifest and 5,000 validation users. We verified the archive and rank digests, recomputed the displayed end-to-end and conditional metrics, and replayed the saved scores where available. For both HaNoRec runs, the replay reproduced all 5,000 per-user ranks exactly and the scoring metadata matched the delivered adapter and SFT parent fingerprints.

| Source | Path |
|---|---|
| Merged validation metrics and ranks | `outputs/final/val/<run>/{metrics.json,ranks.jsonl}` and aggregate `outputs/final/validation.csv` |
| Lab HaNoRec originals and SHA-256 files | `outputs/handoffs/hanorec_2025/` |
| Lab HaNoRec scoring and weights | `outputs/final/scoring/hanorec_*_2025/` and `outputs/final/hanorec_*_2025/` with final adapters, run settings, and training metrics |
| HaNoRec paired comparisons | `outputs/final/paired_hanorec_gain_random_2025.json`, `paired_hanorec_gain_retrieved_2025.json`, and `paired_hanorec_sampling_2025.json` in the same directory |
| Original EC2 logs, weights, scores, and measurements | Under `mmrr-aws-20261204_045227/outputs/`, including the shared `final/sft_random_2025/adapter/`, `final/scoring/`, `pilot/timing_k100_b{1,4}.json`, `emb/clip-vit-b32/microlens/meta.json`, and `final/neighbors.meta.json` |
| Exact code revision and experiment settings | `33a0bb6ba053b71447eabf76eca2b261e9cb1222`, [experiment matrix](../configs/final_experiments.json), and [runbook](../docs/final_pipeline.md) |
| Frozen validation list | [Natural Top-100 manifest](../manifests/microlens/val_interest_max_last_025_a0p5_top100.jsonl) with SHA-256 `3e656de7a6c7620ca3c4a42201f1f0c55ef532b8cbe6dab0e66761b2ae516b12` |
| Shared training list | `outputs/final/train.jsonl` with SHA-256 `71567b48d9a0eaeddd71586a58e75743addc10f1a9d0613fdfd3323d5fd202cc` |
| Processed data archive | `data-mllmrec.zip` with SHA-256 `ed91b97921e548a34630a119ba3d3352af2b5cb1fdf8c8b9a659094daa2df55a` |
| Midterm retrieval and diagnostic results | [Retrieval comparisons](retrieval/history-interest-top100-comparison.csv) and [zero-shot reranking report](rerank/interest100-rerank-report.md) |

The proposal's §3.3 defines the intended evaluation and efficiency endpoints. The midterm report's §§4–6 document the pre-training baseline and diagnostic settings. Use `pipeline.py compare` with two rank files to reproduce paired differences and `pipeline.py report` with the merged `outputs/final/val/` directory to aggregate the available seeds. The tables above use individual evaluation files.

# MicroLens validation artifacts

Built with Qwen. These artifacts cover 11 validation runs and eight trained adapters. No held-out test results are claimed. `validation.csv` is the original aggregate table; planned runs are not completed runs.

- `val/<run>/`: metrics and 5,000 per-user ranks.
- `scoring/<run>/`: seven sets of 499 scored retrieval-hit users, metadata and settings.
- `training/<run>/`: training settings and seven available final training metric files.
- `comparisons/`: original paired comparison statistics; hash references identify original source rank files.
- `logs/`: numeric training-progress extracts only, not full console transcripts. Shared logs can contain multiple runs; no new run attribution is inferred.
- `release_manifest.json`: eight archive checksums, sizes and original adapter fingerprints.
- `verification.json`: performed checks and missing files.

## Publication format

Original user IDs are replaced by randomly assigned tokens shared across all runs; records are sorted by token. Original item IDs are omitted. Each score row has `target_position` (one-based position in the original retrieval candidate order) and the score array in that same order. Sort scores descending, breaking ties by original candidate position, to reproduce the target rank. Retrieval misses remain in the 5,000-user denominator with null rank.

This format preserves paired metric analysis but cannot be passed directly to the original pipeline evaluator with its original-ID manifest. Use the original local files for full pipeline replay. Pseudonymization reduces direct identifiers but does not guarantee unlinkability to public manifests.

Rewritten file hashes are updated. `source_*sha256` fields identify the original bytes. Candidate, code and adapter fingerprints refer to unchanged originals. Host fields and absolute local paths are removed from publication metadata. Original downloads remain separate.

## Models

Eight `.tar.gz` archives and `SHA256SUMS` are available in the [GitHub Release](https://github.com/daniel-guooo/mm-retrieval-rerank/releases/tag/microlens-artifacts-20261204). Verify downloaded archives with `shasum -a 256 -c SHA256SUMS`. Each archive contains `<run>/adapter/{adapter_model.safetensors,adapter_config.json,mmrr.json}`, the exact base revision license, and a modification/attribution notice. Weights and adapter configuration are byte-identical to originals. Optimizer checkpoints and pickled training arguments are excluded.

Base: `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. See the bundled Qwen RESEARCH LICENSE AGREEMENT (research/evaluation, non-commercial terms). SFT adapters load on the base model; DPO/HaNoRec adapters require the seed-2025 SFT random parent before loading the preference adapter. Use the repository pipeline and its documented environment.

## Known limitations

SFT random 2026 has its final adapter, run configuration and validation ranks/metrics, but its training metrics and raw score files are absent from this supplied backup. Other training runtimes may describe resumed segments, not total wall time. No new GPU inference or training was performed for this packaging. Original paired intervals are retained, not recomputed.

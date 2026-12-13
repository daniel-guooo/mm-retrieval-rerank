# 笔记本延迟实测结果（v3-benchmark --v2-baseline）

- 时间：2026-12-13 约 17:40 UTC；机器：Lenovo 21TK，Intel Core Ultra 5 225H（14 核 / 14 线程），32 GB；接电源（AC Online，99%），电源计划「高性能」
- 环境：Python 3.11.18（venv 基于用户的 anaconda Python），torch 2.15.0+cpu，lightgbm 4.7.0，numpy 2.4.6，pandas 3.1.2，scikit-learn 1.9.1；另补装 pillow（pyproject 的 v3 extra 漏了它）
- 代码：dd005672713730c99b43c3af13898456493155d6（未改动）；数据：v3_bench_bundle（sha256 deaa46e5…4435）
- 口径：单线程（torch_threads=1，OMP/MKL/OPENBLAS_NUM_THREADS=1），200 名验证用户，预热 15 条，seed 2025，V3 与 V2 冻结版逐请求交替
- 检查：v3_fallbacks = {}（200 条全部 0 级），ranker = ranker_v2_s2025，prerank = prerank_v2_s2025，user_model = user_model_ws3_v2_s2025/full@5a61fed3a5ad；within_budget = true

| 端到端 (ms) | P50 | P95 | P99 | 均值 |
|---|---|---|---|---|
| V3 | 31.96 | 41.67 | 45.02 | 31.08 |
| V2 冻结版 | 33.55 | 44.20 | 48.30 | 32.80 |

逐请求差值 V3 − V2：均值 −1.72 ms，中位数 −1.30 ms。

V3 各阶段 P50 / P95 (ms)：user_model 3.08 / 5.08；retrieval 10.80 / 14.68；prerank 2.65 / 3.95；ranker 14.56 / 18.76；slate 1.48 / 2.35。
V2 各阶段 P50 / P95 (ms)：retrieval 25.07 / 33.46；ranking 8.88 / 12.10；slate 0.11 / 0.16（V2 ranker 4eaf92db96ea）。

对照设计 9.2 预算：端到端 P95 41.7 ms，低于 50 ms 上限，但高于 35 ms 目标；精排 P95 18.8 ms 超过单阶段 15 ms 预算（云端容器上是 14.6 ms），召回 14.7 ms 超过 8 ms 预算。原始 JSON 在用户电脑 v3_bench\benchmark_laptop.json，随后补到本目录。

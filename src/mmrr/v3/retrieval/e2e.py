"""End-to-end check of quota settings (brief task 6): retrieve -> merge -> pre-rank top ``keep`` -> WS6 ranker.

Route outputs are computed once at each route's deepest level on validation, every setting is an exact
re-merge, the pre-ranker cuts each pool to ``keep`` and the ranker (any ``factory(spec, context)`` Scorer,
e.g. ``mmrr.v3.ranker.scoring:factory``) scores the whole pool; HR@10 is reported after the cut and on the
whole pool. ``rrf_weights`` should match the pools the ranker was trained on (its pool-score and
pool-position features depend on the merge order).
"""
from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace
from typing import Mapping, Sequence

import numpy as np


def end_to_end(cfg: dict, settings_list: Sequence[Mapping[str, int]], model_path, prerank_path, ranker_spec: dict,
               rrf_weights: Mapping[str, float] | None = None, max_queries: int | None = None, keep: int = 200,
               k: int = 10, log=print) -> list[dict]:
    from mmrr.v3.prerank.data import encode_short
    from mmrr.v3.prerank.run import load_model
    from mmrr.v3.prerank.train import score_arrays
    from mmrr.v3.retrieval import settings
    from mmrr.v3.retrieval.base import merge
    from mmrr.v3.retrieval.retriever import Retriever
    from mmrr.v3.retrieval.run import load_assets, read_queries, route_names
    from mmrr.v3.retrieval.tune import pools_to_arrays
    from mmrr.v3.serve import load_factory

    deep = {**cfg, "quotas": {r: max(int(s.get(r, 0)) for s in settings_list) for r in cfg["quotas"]}}
    deep["quotas"]["seq"] = max(deep["quotas"]["seq"], cfg["budget"])
    deep["multi_per_interest"] = max(cfg["multi_per_interest"],
                                     -(-deep["quotas"]["multi"] // cfg["multi_interests"]))
    deep = settings.check(deep)
    assets = load_assets(deep, None, model_path)
    queries = read_queries("val")
    if max_queries:
        queries = queries.iloc[:max_queries]
    histories, targets = queries["history"].tolist(), queries["target"].tolist()
    retriever = Retriever(assets, deep)
    outputs: dict = {}
    for lo in range(0, len(histories), 256):
        for name, values in retriever.outputs(histories[lo:lo + 256]).items():
            outputs.setdefault(name, []).extend(values)
    short = encode_short(assets.backend, histories)
    prerank, _ = load_model(prerank_path)
    scorer = load_factory(ranker_spec["factory"])(ranker_spec, SimpleNamespace(user_model=assets.backend, extra={}))
    routes = route_names(cfg)
    weights = dict(cfg.get("rrf_weights") or {}) if rrf_weights is None else dict(rrf_weights)
    results = []
    for quotas in settings_list:
        start = perf_counter()
        quotas = {r: int(quotas.get(r, 0)) for r in cfg["quotas"]}
        pools = merge({r: v for r, v in outputs.items() if quotas.get(r, 0) > 0}, quotas, cfg["budget"], "seq",
                      cfg["rrf_constant"], weights)
        data = pools_to_arrays(pools, targets, routes, short, assets.backend, assets.items.train_freq)
        cut = np.argsort(-score_arrays(prerank, data), axis=1, kind="stable")[:, :keep]
        rows = [{"query_id": str(i), "history": histories[i], "candidates": [int(x) for x in p.items],
                 "scores": [float(x) for x in p.scores], "route_ranks": p.route_ranks,
                 "route_scores": p.route_scores} for i, p in enumerate(pools)]
        ranker = []
        for lo in range(0, len(rows), 250):
            state = assets.backend.encode(histories[lo:lo + 250])
            ranker.extend(scorer.score_rows(rows[lo:lo + 250], state) if hasattr(scorer, "score_rows")
                          else scorer.score(state, pools[lo:lo + 250]))
        hit_cut = np.zeros(len(rows), bool)
        hit_full = np.zeros(len(rows), bool)
        for i, scores in enumerate(ranker):
            target = data.target_index[i]
            if target < 0:
                continue
            scores = np.asarray(scores, dtype=np.float64)
            hit_full[i] = target in np.argsort(-scores, kind="stable")[:k]
            kept = cut[i][cut[i] < len(scores)]
            hit_cut[i] = target in kept[np.argsort(-scores[kept], kind="stable")[:k]]
        result = {"quotas": quotas, "mean_pool_size": float(np.mean([len(p) for p in pools])),
                  "pool_recall": float(np.mean(data.target_index >= 0)),
                  f"prerank_recall@{keep}": float(np.mean([t >= 0 and t in c for t, c in zip(data.target_index, cut)])),
                  f"HR@{k}_after_prerank": float(hit_cut.mean()), f"HR@{k}_whole_pool": float(hit_full.mean()),
                  "seconds": perf_counter() - start, "_hits": hit_cut}
        log({key: v for key, v in result.items() if not key.startswith("_")})
        results.append(result)
    base = results[0]["_hits"]
    for result in results:                      # paired comparison with the first setting
        from scipy.stats import binomtest

        hits = result.pop("_hits")
        gain, loss = int((hits & ~base).sum()), int((base & ~hits).sum())
        result["vs_first"] = {"gained": gain, "lost": loss,
                              "mcnemar_p": float(binomtest(gain, gain + loss, 0.5).pvalue) if gain + loss else 1.0}
    return results

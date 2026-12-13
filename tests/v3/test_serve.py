"""WS7 serving chain: every fallback of design doc 9.3 on fake components, plus a real-bundle check."""
import json
from pathlib import Path

import numpy as np
import pytest

from mmrr.v3 import paths
from mmrr.v3.config import load_config
from mmrr.v3.serve import (
    SCHEMA, Components, Recommender, _proportional, artifact_version, fallback_level, fuse, model_version,
    quota_merge, resolve,
    rrf_scores, zscore,
)
from mmrr.v3.slate.policy import SCHEMA as SLATE_SCHEMA, SlatePolicy, with_rules
from mmrr.v3.slate.types import Pool

from test_slate import toy_items

CATALOG = list(range(1, 121))


class State:
    def __init__(self, histories):
        self.histories = histories


class FakeUserModel:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def encode(self, histories):
        self.calls += 1
        if self.fail:
            raise RuntimeError("user model down")
        return State(histories)


class ScoringUserModel(FakeUserModel):
    """Also scores items (design 4.3 ``score_all``): item % 13, so the order differs from every fake scorer."""

    def __init__(self, fail_scores=False):
        super().__init__()
        self.fail_scores = fail_scores
        self.item_ids = np.asarray(CATALOG, dtype=np.int64)

    def score_all(self, state):
        if self.fail_scores:
            raise RuntimeError("scoring down")
        scores = (self.item_ids % 13).astype(np.float32)
        scores[np.isin(self.item_ids, state.histories[0])] = -np.inf
        return scores[None, :]


class FakeRoute:
    def __init__(self, items, fail=False):
        self.items, self.fail, self.asked = items, fail, []

    def retrieve(self, state, k):
        self.asked.append(k)
        if self.fail:
            raise RuntimeError("route down")
        seen = set(state.histories[0])
        out = [(i, 1.0 - n / 1000) for n, i in enumerate(self.items) if i not in seen][:k]
        return [out]


class FakeScorer:
    """Scores = item id (higher id ranks first) unless told to fail or misbehave."""

    def __init__(self, fail=False, bad=False):
        self.fail, self.bad, self.calls = fail, bad, 0

    def score(self, state, pools):
        self.calls += 1
        if self.fail:
            raise RuntimeError("scorer down")
        if self.bad:
            return [np.full(len(pools[0].items) + 1, 1.0)]
        return [np.asarray(pools[0].items, dtype=float)]


class FakeV2:
    def __init__(self, retrieve_fail=False, din=True, din_fail=False, lightgbm=True, lightgbm_fail=False):
        self.retrieve_fail, self.din_fail, self.lightgbm_fail = retrieve_fail, din_fail, lightgbm_fail
        self.din = object() if din else None
        self.lightgbm = object() if lightgbm else None
        self.catalog = frozenset(CATALOG)
        self.popularity = CATALOG[::-1]
        self.used = []

    def retrieve(self, history):
        self.used.append("retrieve")
        if self.retrieve_fail:
            raise RuntimeError("v2 retrieval down")
        items = [i for i in range(40, 100) if i not in set(history)]
        n = len(items)
        return Pool(items, {"clip": [0.5] * n, "covisit": [None] * n, "transition": [0.1] * n},
                    {"clip": list(range(1, n + 1)), "covisit": [None] * n, "transition": list(range(1, n + 1))},
                    [1.0 / (60 + r) for r in range(1, n + 1)], version="v2-hybrid-400")

    def score_din(self, history, pool):
        self.used.append("din")
        if self.din_fail:
            raise RuntimeError("din down")
        return -np.asarray(pool.items, dtype=float)          # lowest id first

    def score_lightgbm(self, history, pool):
        self.used.append("lightgbm")
        if self.lightgbm_fail:
            raise RuntimeError("lightgbm down")
        return np.asarray(pool.items, dtype=float) % 7


def serve_cfg(**overrides):
    cfg = load_config(paths.CONFIG_DIR / "serve.json", SCHEMA)
    return {**cfg, **overrides}


def build(*, user_model="ok", routes="ok", prerank="ok", ranker="ok", v2=None, slate="ok", merge=None,
          clock=None, cfg=None, quotas=None):
    items = toy_items()
    slate_cfg = with_rules(load_config(paths.CONFIG_DIR / "slate.json", SLATE_SCHEMA), dispersal=False)
    policy = SlatePolicy(items, slate_cfg) if slate == "ok" else None
    if slate == "fail":
        policy = SlatePolicy(items, slate_cfg)
        policy.arrange = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("slate down"))
    route_map = None
    if routes == "ok":
        route_map = {"seq": FakeRoute(list(range(1, 121))), "cf": FakeRoute(list(range(120, 0, -1))),
                     "cold": FakeRoute([3, 6, 9, 12, 15])}
    elif routes == "one_fails":
        route_map = {"seq": FakeRoute(list(range(1, 121))), "cf": FakeRoute([], fail=True),
                     "cold": FakeRoute([3, 6, 9, 12, 15])}
    elif routes == "all_fail":
        route_map = {"seq": FakeRoute([], fail=True), "cf": FakeRoute([], fail=True)}
    scorer = {"ok": FakeScorer(), "fail": FakeScorer(fail=True), "bad": FakeScorer(bad=True), None: None}
    components = Components(
        catalog=frozenset(CATALOG), popularity=items.popularity(), slate=policy,
        user_model={"ok": FakeUserModel(), "fail": FakeUserModel(fail=True), "scoring": ScoringUserModel(),
                    "scores_fail": ScoringUserModel(fail_scores=True), None: None}[user_model],
        routes=route_map, quotas=quotas or {"seq": 40, "cf": 30, "cold": 5}, budget=75, merge=merge,
        prerank=scorer[prerank], ranker={"ok": FakeScorer(), "fail": FakeScorer(fail=True), None: None}[ranker],
        v2=v2 if v2 is not None else FakeV2(), items=items,
        versions={"slate": policy.version if policy else None, "ranker": "ws6-test", "prerank": "ws5-test",
                  "retrieval": "v3-test", "v2_din": "v2-din:test", "lightgbm": "lightgbm:test"})
    kwargs = {"clock": clock} if clock else {}
    return Recommender(components, cfg or serve_cfg(prerank_keep=30), **kwargs)


HISTORY = [5, 17, 33, 2]


def test_full_v3_path_has_no_fallbacks():
    rec = build()
    slate = rec.recommend(HISTORY, 10)
    assert len(slate.items) == 10 and not set(slate.items) & set(HISTORY)
    assert slate.fallbacks == [] and slate.fallback_level == 0
    assert slate.model_versions["ranker"] == "ws6-test" and slate.model_versions["prerank"] == "ws5-test"
    assert rec.c.user_model.calls == 1                          # encoded once per request
    assert set(slate.timing_ms) >= {"user_model", "retrieval", "prerank", "ranker", "slate", "end_to_end"}


def test_user_model_unavailable_goes_to_v2_retrieval_and_din():
    v2 = FakeV2()
    slate = build(user_model=None, v2=v2).recommend(HISTORY, 10)
    assert slate.fallbacks[:3] == ["user_model_unavailable", "v2_retrieval", "ranker_unavailable"]
    assert slate.fallback_level == 2 and v2.used == ["retrieve", "din"]
    assert slate.items == list(range(40, 50))                  # DIN stand-in ranks lowest id first
    assert slate.model_versions["ranker"] == "v2-din:test"


def test_user_model_failure_is_recorded():
    slate = build(user_model="fail").recommend(HISTORY, 10)
    assert "user_model_failed" in slate.fallbacks and "v2_retrieval" in slate.fallbacks
    assert slate.fallback_level == 2


def test_single_route_failure_refills_quota_proportionally():
    rec = build(routes="one_fails")
    slate = rec.recommend(HISTORY, 10)
    assert "route_failed:cf" in slate.fallbacks and slate.fallback_level == 1
    seq = rec.c.routes["seq"]
    assert seq.asked == [40, 67]                               # 40 of 45 surviving quota -> 67 of 75
    assert len(slate.items) == 10


def test_all_routes_failing_goes_to_v2_retrieval():
    slate = build(routes="all_fail").recommend(HISTORY, 10)
    assert {"route_failed:seq", "route_failed:cf", "all_routes_failed", "v2_retrieval"} <= set(slate.fallbacks)
    assert slate.fallback_level == 2


def test_missing_routes_with_user_model_goes_to_v2_retrieval():
    rec = build(routes=None)
    slate = rec.recommend(HISTORY, 10)
    assert slate.fallbacks[:2] == ["routes_unavailable", "v2_retrieval"] and slate.fallback_level == 2
    assert rec.c.user_model.calls == 1


def test_custom_merge_gets_batched_outputs_like_design_4_3():
    seen = {}

    def batched(outputs, quotas, budget):                     # WS5 style: route -> per-request lists
        seen["shape"] = {name: len(out) for name, out in outputs.items()}
        merged = quota_merge({name: out[0] for name, out in outputs.items()}, quotas, budget)
        return [merged]

    slate = build(merge=batched).recommend(HISTORY, 10)
    assert seen["shape"] == {"seq": 1, "cf": 1, "cold": 1}
    assert slate.fallbacks == [] and len(slate.items) == 10


def test_merge_failure_goes_to_v2_retrieval():
    def broken(outputs, quotas, budget):
        raise RuntimeError("merge down")

    slate = build(merge=broken).recommend(HISTORY, 10)
    assert "merge_failed" in slate.fallbacks and "v2_retrieval" in slate.fallbacks


def test_v2_retrieval_failure_falls_to_popularity_pool():
    slate = build(user_model=None, v2=FakeV2(retrieve_fail=True)).recommend(HISTORY, 10)
    assert "v2_retrieval_failed" in slate.fallbacks and slate.fallback_level == 3
    assert len(slate.items) == 10 and not set(slate.items) & set(HISTORY)
    assert slate.model_versions["retrieval"] == "popularity"


@pytest.mark.parametrize("prerank, code", [(None, "prerank_unavailable"), ("fail", "prerank_failed"),
                                           ("bad", "prerank_failed")])
def test_prerank_fallback_uses_merge_order_top_keep(prerank, code):
    rec = build(prerank=prerank)
    seen = {}

    class Spy(FakeScorer):
        def score(self, state, pools):
            seen["n"] = len(pools[0].items)
            return super().score(state, pools)

    rec.c.ranker = Spy()
    slate = rec.recommend(HISTORY, 10)
    assert code in slate.fallbacks and slate.fallback_level == 1
    assert seen["n"] == 30 and slate.model_versions["prerank"] == "merge_order"


def test_prerank_fallback_without_merge_scores_uses_rrf():
    def unscored(outputs, quotas, budget):
        merged = quota_merge({name: out[0] for name, out in outputs.items()}, quotas, budget)
        merged.scores = None
        return [merged]

    rec = build(prerank=None, merge=unscored)
    seen = {}

    class Spy(FakeScorer):
        def score(self, state, pools):
            seen["pool"] = pools[0]
            return super().score(state, pools)

    rec.c.ranker = Spy()
    slate = rec.recommend(HISTORY, 10)
    assert slate.model_versions["prerank"] == "rrf60" and len(seen["pool"].items) == 30
    assert seen["pool"].scores == sorted(seen["pool"].scores, reverse=True)


@pytest.mark.parametrize("ranker, code", [(None, "ranker_unavailable"), ("fail", "ranker_failed")])
def test_ranker_fallback_alone_uses_v2_din(ranker, code):
    v2 = FakeV2()                                  # no pre-rank model, user model without score_all
    slate = build(ranker=ranker, prerank=None, v2=v2).recommend(HISTORY, 10)
    assert code in slate.fallbacks and v2.used == ["din"] and slate.model_versions["ranker"] == "v2-din:test"


def test_fuse_is_equal_weight_and_scale_free():
    x, y = np.array([3.0, 1.0, 2.0, 5.0]), np.array([0.2, 0.9, 0.1, 0.4])
    assert np.allclose(fuse({"a": x, "b": -x}), 0.0)
    assert np.allclose(fuse({"a": x, "b": 100 * y + 7}), fuse({"a": x, "b": y}))
    assert np.allclose(fuse({"a": x}), zscore(x)) and np.allclose(zscore(np.ones(3)), 0.0)


def test_ranker_fallback_fuses_user_model_din_and_prerank():
    v2 = FakeV2()
    rec = build(ranker=None, slate=None, user_model="scoring", v2=v2)
    slate = rec.recommend(HISTORY, 10)
    assert slate.model_versions["ranker"] == "fusion:user_model+v2_din+prerank"
    assert slate.model_versions["v2_din"] == "v2-din:test" and v2.used == ["din"]
    assert slate.fallbacks == ["ranker_unavailable", "slate_unavailable"] and slate.fallback_level == 1
    order = np.asarray(slate.order, dtype=float)
    fused = fuse({"user_model": order % 13, "v2_din": -order, "prerank": order})
    assert len(order) == 30 and np.all(np.diff(fused) <= 1e-9)        # ranked by the fused score
    # DIN stand-in (-id) and pre-rank stand-in (+id) cancel, so the user model's item % 13 decides
    assert np.all(np.diff(order % 13) <= 0)


def test_fusion_skips_parts_that_fail_or_do_not_exist():
    slate = build(ranker=None, user_model="scores_fail").recommend(HISTORY, 10)
    assert "user_model_scores_failed" in slate.fallbacks
    assert slate.model_versions["ranker"] == "fusion:v2_din+prerank"
    slate = build(ranker=None, prerank=None, user_model="scoring").recommend(HISTORY, 10)
    assert slate.model_versions["ranker"] == "fusion:user_model+v2_din"       # RRF/merge order is not a model
    slate = build(ranker=None, user_model="scoring", v2=FakeV2(din_fail=True)).recommend(HISTORY, 10)
    assert slate.model_versions["ranker"] == "fusion:user_model+lightgbm+prerank"
    assert slate.model_versions["lightgbm"] == "lightgbm:test" and "v2_din_failed" in slate.fallbacks
    slate = build(ranker=None, user_model=None, v2=FakeV2()).recommend(HISTORY, 10)
    assert slate.model_versions["ranker"] == "v2-din:test"                    # V2 path: no state, no pre-rank


def test_din_failure_uses_lightgbm_then_pool_order():
    v2 = FakeV2(din_fail=True)
    slate = build(ranker=None, prerank=None, v2=v2).recommend(HISTORY, 10)
    assert {"ranker_unavailable", "v2_din_failed"} <= set(slate.fallbacks)
    assert v2.used == ["din", "lightgbm"] and slate.model_versions["ranker"] == "lightgbm:test"
    v2 = FakeV2(din=False, lightgbm_fail=True)
    slate = build(ranker=None, prerank=None, v2=v2).recommend(HISTORY, 10)
    assert {"v2_din_unavailable", "lightgbm_failed"} <= set(slate.fallbacks)
    assert slate.model_versions["ranker"] == "pool_order" and len(slate.items) == 10
    v2 = FakeV2(din=False, lightgbm=False)
    slate = build(ranker=None, prerank=None, v2=v2).recommend(HISTORY, 10)
    assert {"v2_din_unavailable", "lightgbm_unavailable"} <= set(slate.fallbacks)


@pytest.mark.parametrize("slate_state, code", [("fail", "slate_failed"), (None, "slate_unavailable")])
def test_slate_failure_returns_ranker_order(slate_state, code):
    slate = build(slate=slate_state).recommend(HISTORY, 10)
    assert code in slate.fallbacks and slate.reasons == ["rank"] * 10
    assert slate.items == sorted(slate.items, reverse=True)    # FakeScorer: highest id first
    assert slate.model_versions["slate"] == "ranker_order"


@pytest.mark.parametrize("history", [[], [100000, 100001]])
def test_empty_or_unknown_history_gives_popularity_with_explore(history):
    rec = build()
    slate = rec.recommend(history, 10, request_id="anon")
    assert "empty_history" in slate.fallbacks and slate.fallback_level == 3
    assert len(slate.items) == 10 and slate.reasons.count("explore") == 1 and slate.reasons[7] == "explore"
    if history:
        assert "unknown_history_items_ignored" in slate.fallbacks
    assert rec.c.user_model.calls == 0


def test_deadline_skips_prerank_and_ranker():
    ticks = iter(np.arange(0, 10, 0.05))                       # every clock read advances 50 ms
    rec = build(clock=lambda: float(next(ticks)))
    slate = rec.recommend(HISTORY, 10)
    assert "deadline:prerank" in slate.fallbacks and "deadline:ranker" in slate.fallbacks
    assert len(slate.items) == 10 and rec.c.prerank.calls == 0 and rec.c.ranker.calls == 0
    assert slate.model_versions["ranker"] == "pool_order"


def test_backfill_when_pool_is_too_small():
    class Tiny(FakeV2):
        def retrieve(self, history):
            return Pool([60, 61, 62], {"clip": [1, 1, 1]}, {"clip": [1, 2, 3]}, [3.0, 2.0, 1.0],
                        version="v2-hybrid-400")

    slate = build(user_model=None, v2=Tiny()).recommend(HISTORY, 10)
    assert "popularity_backfill" in slate.fallbacks and len(slate.items) == 10
    assert slate.items[:3] == [60, 61, 62] and slate.reasons[3:] == ["popularity"] * 7


def test_history_is_truncated_and_inputs_validated():
    rec = build()
    slate = rec.recommend(list(range(1, 80)), 10)
    assert "history_truncated" in slate.fallbacks and fallback_level(["history_truncated"]) == 0
    with pytest.raises(ValueError):
        rec.recommend(HISTORY, 0)
    with pytest.raises(ValueError):
        rec.recommend(["a", 1], 10)
    with pytest.raises(ValueError):
        rec.recommend([True], 10)


def test_fallback_levels():
    assert fallback_level([]) == 0
    assert fallback_level(["route_failed:cf"]) == 1
    assert fallback_level(["prerank_unavailable", "user_model_unavailable"]) == 2
    assert fallback_level(["empty_history"]) == 3


def test_quota_merge_dedupes_keeps_all_route_scores_and_refills():
    outputs = {"seq": [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6)], "cf": [(2, 5.0), (5, 4.0), (9, 3.0)]}
    pool = quota_merge(outputs, {"seq": 2, "cf": 2}, budget=5, exclude=[9])
    assert pool.items == [1, 2, 5, 3, 4]
    assert pool.route_scores["cf"][1] == 5.0 and pool.route_ranks["seq"][1] == 2
    assert pool.route_ranks["cf"][0] is None and pool.sources is None
    assert np.argmax(rrf_scores(pool, 60)) == 1                # item 2 is in both routes


def test_proportional_quotas_sum_to_budget():
    quotas = {"seq": 300, "multi": 160, "cf": 150, "cluster": 50, "cold": 50, "explore": 20}
    scaled = _proportional(quotas, ["seq", "cf", "cold"], 730)
    assert sum(scaled.values()) == 730 and scaled["seq"] > scaled["cf"] > scaled["cold"]


def test_model_version_names_artifact_fold_and_weights_digest():
    class Model:
        meta = {"sha256": {"model.pt": "66e1d66b90ca71ace41446bccceef4ce"}}

    spec = {"path": "shared:artifacts/ws4/user_model_idclip_v1_s2025"}
    assert model_version(Model(), spec) == "user_model_idclip_v1_s2025/full@66e1d66b90ca"
    assert model_version(Model(), {**spec, "fold": 0}) == "user_model_idclip_v1_s2025/fold0@66e1d66b90ca"
    assert model_version(object(), spec) == "user_model_idclip_v1_s2025/full"


def test_artifact_version_reads_the_weights_digest_from_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path))
    root = tmp_path / "artifacts" / "ws6" / "ranker_v1"
    root.mkdir(parents=True)
    spec = {"factory": "m:f", "path": "shared:artifacts/ws6/ranker_v1"}
    assert artifact_version(spec) == "ranker_v1"                              # no manifest yet
    (root / "MANIFEST.json").write_text(json.dumps({"files": {"model.pt": "6bc6565cfe030113c49f"}}))
    assert artifact_version(spec) == "ranker_v1@6bc6565cfe03"
    assert artifact_version({"factory": "m:f"}) == "m:f"


def test_resolve_prefixes(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(tmp_path))
    assert resolve("shared:a/b") == tmp_path.resolve() / "a" / "b"
    assert resolve("configs/v3/slate.json") == paths.REPO_ROOT / "configs" / "v3" / "slate.json"
    assert resolve(None) is None
    with pytest.raises(ValueError):
        resolve(str(Path("/abs/path")))


# ---------------------------------------------------------------- real bundle (skipped without it)
BUNDLE = paths.shared_root()
STANDIN = None if BUNDLE is None else BUNDLE / "seed_outputs" / "v2_reference" / "val_frozen_v2"
CACHE = paths.OUTPUT_ROOT / "emb" / "clip-vit-b32" / "microlens"
needs_bundle = pytest.mark.skipif(
    STANDIN is None or not (STANDIN / "din_scores.jsonl").is_file() or not (CACHE / "item_ids.npy").is_file()
    or not (BUNDLE / "artifacts" / "ws3" / "vectors_aligned").is_dir()
    or not (paths.DATA_ROOT / "microlens" / "train.tsv").is_file(),
    reason="needs the shared V3 bundle, the CLIP cache and WS3 artifacts")


def registered_artifacts() -> dict[str, str]:
    """Artifact names serve.json points at for the user model, pre-ranker and ranker."""
    cfg = load_config(paths.CONFIG_DIR / "serve.json", SCHEMA)
    return {stage: str((cfg[stage] or {}).get("path", "")).split(":", 1)[-1].rstrip("/")
            for stage in ("user_model", "prerank", "ranker")}


needs_v3_modules = pytest.mark.skipif(
    BUNDLE is None or not all(name and (BUNDLE / name).is_dir() for name in registered_artifacts().values()),
    reason="needs the user model, pre-ranker and ranker registered in serve.json in the shared store")


@pytest.fixture(scope="module")
def real_recommender():
    """V2 tier only: the V3 stages switched off, as before WS4/WS5 were registered."""
    return Recommender.from_config(user_model=None, retrieval=None, prerank=None, ranker=None)


@pytest.fixture(scope="module")
def real_v3_recommender():
    # no request deadline: on a busy machine a slow request legitimately skips the ranker (deadline:ranker),
    # which these path checks are not about (test_deadline_skips_prerank_and_ranker covers the deadline)
    return Recommender.from_config(deadline_ms=1e6)


@needs_bundle
def test_v2_tier_reproduces_frozen_v2_pool_and_din_scores(real_recommender):
    with open(STANDIN / "candidates_top400.jsonl", encoding="utf-8") as stream:
        row = json.loads(stream.readline())
    with open(STANDIN / "din_scores.jsonl", encoding="utf-8") as stream:
        scored = json.loads(stream.readline())
    v2 = real_recommender.c.v2
    pool = v2.retrieve(row["history"])
    assert pool.items == row["candidates"]
    scores = v2.score_din(row["history"], pool)
    assert np.allclose(scores, scored["scores"], atol=2e-6)
    # DIN also ranks a pool that did not come from V2 retrieval: V2 route features and RRF order are
    # rebuilt for its items (differences come only from the 6-decimal rounding in the frozen files)
    reverse = Pool(row["candidates"][::-1])
    rebuilt, order = v2.v2_row(row["history"], reverse)
    assert rebuilt["candidates"] == row["candidates"] and rebuilt["route_ranks"] == row["route_ranks"]
    assert np.allclose(v2.score_din(row["history"], reverse)[::-1], scored["scores"], atol=1e-4)


@needs_bundle
def test_real_recommend_returns_k_items_with_v2_fallbacks(real_recommender):
    slate = real_recommender.recommend([3176, 16351, 17865, 17698], 10)
    assert len(slate.items) == 10 and slate.fallback_level == 2
    assert slate.fallbacks == ["user_model_unavailable", "v2_retrieval", "ranker_unavailable"]
    empty = real_recommender.recommend([], 10)
    assert len(empty.items) == 10 and "empty_history" in empty.fallbacks


@needs_bundle
@needs_v3_modules
def test_registered_serve_json_runs_the_v3_path(real_v3_recommender):
    rec = real_v3_recommender
    assert rec.c.startup_fallbacks == [] and rec.c.user_model is not None and rec.c.prerank is not None
    assert set(rec.c.routes) == set(rec.c.quotas) and rec.c.budget == 650
    assert rec.c.ranker is not None
    slate = rec.recommend([3176, 16351, 17865, 17698], 10)
    assert len(slate.items) == 10 and len(set(slate.items)) == 10
    assert slate.fallbacks == [] and slate.fallback_level == 0
    names = {stage: path.rsplit("/", 1)[-1] for stage, path in registered_artifacts().items()}
    assert slate.model_versions["ranker"].startswith(names["ranker"] + "@")
    assert slate.model_versions["prerank"].startswith(names["prerank"] + "@")
    assert slate.model_versions["user_model"].startswith(names["user_model"] + "/full@")


@needs_bundle
@needs_v3_modules
def test_real_ranker_outage_uses_the_fused_fallback(real_v3_recommender, monkeypatch):
    monkeypatch.setattr(real_v3_recommender.c, "ranker", None)
    slate = real_v3_recommender.recommend([3176, 16351, 17865, 17698], 10)
    assert slate.fallbacks == ["ranker_unavailable"] and slate.fallback_level == 1
    assert slate.model_versions["ranker"] == "fusion:user_model+v2_din+prerank" and len(slate.items) == 10


def test_serve_queries_feed_v3_slate_with_per_query_fallbacks(tmp_path):
    import pandas as pd

    from mmrr.io import read_jsonl
    from mmrr.v3 import contracts
    from mmrr.v3.slate import batch

    histories = [[5, 17, 33, 2], [10, 11, 12], [100000, 100001], [40, 41]]
    frame = pd.DataFrame({"query_id": [f"val-{n}" for n in range(4)], "user": ["u0", "u1", "u2", "u3"],
                          "split": "val", "fold": -1, "prefix_end": [4, 3, 2, 2], "history": histories,
                          "target": [7, 13, 50, 99], "full_history_len": [4, 3, 2, 2]})
    contracts.write_queries(frame, tmp_path / "val.parquet", "val", 50)
    rec = build(ranker=None, user_model="scoring")
    queries, info = batch.serve_queries(rec, tmp_path / "val.parquet", "val", log=lambda *_: None)
    assert [q.query_id for q in queries] == ["val-0", "val-1", "val-2", "val-3"]
    assert queries[0].fallbacks == ["ranker_unavailable"]
    assert queries[0].versions["ranker"] == "fusion:user_model+v2_din+prerank"
    assert queries[2].fallbacks == ["unknown_history_items_ignored", "empty_history"]
    assert info["fallbacks"] == {"ranker_unavailable": 3, "unknown_history_items_ignored,empty_history": 1}
    assert 0.0 <= info["retrieval_recall"] <= 1.0 and info["retrieval_pool_size"] > len(queries[0].pool.items)
    slates = batch.run(queries, rec.c.slate)
    for n in (0, 1, 3):                        # batch slates are exactly what recommend() serves
        assert slates[n].items == rec.recommend(histories[n], 10, request_id=f"val-{n}").items
    result = batch.evaluate(queries, slates, rec.c.items, rec.c.slate.cfg, samples=0)
    batch.export(tmp_path / "out", queries, slates, rec.c.slate, info, result, {"split": "val"})
    rows = list(read_jsonl(tmp_path / "out" / "slate.jsonl"))
    assert rows[0]["fallbacks"] == ["ranker_unavailable"] and rows[0]["fallback_level"] == 1
    assert rows[2]["fallback_level"] == 3
    assert rows[0]["model_versions"]["ranker"] == "fusion:user_model+v2_din+prerank"

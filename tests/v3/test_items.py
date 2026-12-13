"""WS3 item module: hashtags, item table, aligner (leakage + determinism), semantic ids, store, eval."""
import json

import numpy as np
import pytest

from mmrr.v3 import contracts
from mmrr.v3.config import validate
from mmrr.v3.items import align, evaluate, features, semantic_ids
from mmrr.v3.items import hashtags as ht
from mmrr.v3.items.behavior import TrainingBehavior, frequency, item_index, pair_weights, positive_pairs
from mmrr.v3.items.store import ItemStore

TAGS = ["comic", "food", "game", "pet", "music", "travel"]
CFG = {
    "dataset": "microlens", "clip_cache": "emb/clip-vit-b32/microlens", "hashtag_min_videos": 2,
    "align_dim": 8, "align_temperature": 0.05, "align_logq": True,
    "align_positive_pairs": ["transition", "co_occurrence"], "align_window": 3, "align_co_occurrence_span": 50,
    "align_kind_weights": {"transition": 1.0, "co_occurrence": 0.5}, "align_popularity": "inv_log_freq",
    "align_inputs": ["text_clip", "cover_clip", "hashtags"], "align_tag_dim": 4, "align_hidden": 16,
    "align_dropout": 0.1, "align_batch": 32, "align_epochs": 2, "align_lr": 0.01, "align_weight_decay": 0.0001,
    "align_threads": 1, "semantic_id_levels": 3, "semantic_id_codebook": 4, "semantic_id_n_init": 1,
    "eval_ks": [5, 10], "folds": 5, "seed": 2025,
}


def _write_split(path, rows):
    path.write_text("".join(f"{u}\t{' '.join(map(str, items))}\n" for u, items in rows), encoding="utf-8")


@pytest.fixture
def toy(tmp_path):
    """60-item catalog with sparse ids, fake CLIP cache, tagged titles and user-disjoint splits."""
    rng = np.random.default_rng(0)
    item_ids = np.arange(60) * 3 + 1
    data = tmp_path / "data"
    (data / "microlens").mkdir(parents=True)
    lines = ["item,title"]
    for k, item in enumerate(item_ids):
        tags = " ".join(f"# {TAGS[(k + j) % len(TAGS)].title()}" for j in range(k % 3))
        lines.append(f'{item},"video {k} body {tags}"')
    (data / "microlens" / "Microlens_titles.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    users = [(f"u{i:02d}", rng.choice(item_ids, size=int(rng.integers(4, 9)), replace=False).tolist())
             for i in range(30)]
    _write_split(data / "microlens" / "train.tsv", users)
    _write_split(data / "microlens" / "val.tsv",
                 [(f"v{i}", rng.choice(item_ids, size=5, replace=False).tolist()) for i in range(6)])
    _write_split(data / "microlens" / "test.tsv",
                 [(f"t{i}", rng.choice(item_ids, size=5, replace=False).tolist()) for i in range(6)])
    output = tmp_path / "outputs"
    cache = output / CFG["clip_cache"]
    cache.mkdir(parents=True)
    unit = lambda x: (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)  # noqa: E731
    np.save(cache / "item_ids.npy", item_ids.astype(np.int64))
    np.save(cache / "item_text.npy", unit(rng.normal(size=(60, 16))))
    np.save(cache / "item_img.npy", unit(rng.normal(size=(60, 16))))
    has = np.ones(60, dtype=bool)
    has[[5, 17]] = False
    np.save(cache / "item_has_img.npy", has)
    return {"data": data, "output": output, "items": output / "v3" / "items", "item_ids": item_ids,
            "users": users}


def _build_and_align(toy, folds=(None,), cfg=CFG):
    features.build(toy["data"], toy["output"], toy["items"], cfg)
    for fold in folds:
        align.run(toy["data"], toy["items"], cfg, fold)


# ---------------------------------------------------------------- hashtags and behaviour

def test_parse_title_normalizes_tags_and_body():
    body, tags = ht.parse_title("Funny cat  video # Cute Pets # funny # cute pets #  ")
    assert body == "Funny cat video"
    assert tags == ["cutepets", "funny"]
    assert ht.parse_title("no tags here") == ("no tags here", [])


def test_vocab_threshold_and_bag_of_words():
    lists = [["a", "b"], ["a"], ["a", "c"], ["b", "zzz"]]
    vocab = ht.build_vocab(lists, min_videos=2)
    assert vocab == [ht.UNK, "a", "b"]
    bow = ht.bag_of_words(lists, vocab).toarray()
    assert bow.tolist() == [[0, 1, 1], [0, 1, 0], [1, 1, 0], [1, 0, 1]]


def test_positive_pairs_window_kinds_and_weights():
    index = {i: i for i in range(10)}
    seqs = [("u", [0, 1, 2, 3, 4, 0])]
    a, b, kind = positive_pairs(seqs, index, window=2, kinds=["transition", "co_occurrence"])
    pairs = set(zip(a.tolist(), b.tolist(), kind.tolist()))
    assert (0, 1, 0) in pairs and (0, 2, 0) in pairs and (0, 3, 1) in pairs
    assert all(x != y for x, y, _ in pairs)  # (0, 0) repeat view dropped
    a2, _, k2 = positive_pairs(seqs, index, window=2, kinds=["transition"])
    assert set(k2.tolist()) == {0} and len(a2) == 5 + 4
    freq = frequency(seqs, index)
    w = pair_weights(a, b, kind, freq, {"transition": 1.0, "co_occurrence": 0.5}, "inv_log_freq")
    assert np.all(w > 0) and w[kind == 1].max() < w[kind == 0].max()


def test_fold_users_exclude_exactly_that_fold(toy):
    behavior = TrainingBehavior.load(toy["data"], "microlens", 5, 2025)
    for fold in range(5):
        kept = {u for u, _ in behavior.users_for(fold)}
        excluded = behavior.excluded_users(fold)
        assert kept.isdisjoint(excluded) and len(kept) + len(excluded) == 30
        assert all(behavior.assignment[u] == fold for u in excluded)


# ---------------------------------------------------------------- build-items

def test_config_file_matches_schema():
    from mmrr.v3 import paths

    validate(json.loads((paths.CONFIG_DIR / "items.json").read_text(encoding="utf-8")), features.SCHEMA)


def test_build_items_table_rows_and_fold_frequencies(toy):
    features.build(toy["data"], toy["output"], toy["items"], CFG)
    table = features.load_table(toy["items"])
    assert table["item_id"].tolist() == toy["item_ids"].tolist()
    assert table["row"].tolist() == list(range(2, 62))
    behavior = TrainingBehavior.load(toy["data"], "microlens", 5, 2025)
    index = item_index(toy["item_ids"])
    assert np.array_equal(table["train_freq"], frequency(behavior.users_for(None), index))
    for fold in range(5):
        assert np.array_equal(table[f"train_freq_fold{fold}"], frequency(behavior.users_for(fold), index))
    assert table.loc[1, "hashtags"] == ["food"] and table.loc[1, "title_body"] == "video 1 body"
    for name in ("text_clip", "cover_clip", "fusion_clip"):
        ids, vectors, meta = contracts.read_vectors(toy["items"] / "vectors" / name)
        assert np.array_equal(ids, toy["item_ids"]) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        assert meta["fold"] is None and meta["uses_behavior"] is False


# ---------------------------------------------------------------- aligner: contract, determinism, leakage

def test_align_writes_unit_vectors_with_fold_meta(toy):
    _build_and_align(toy, folds=(None, 2))
    for fold in (None, 2):
        ids, vectors, meta = contracts.read_vectors(align.vector_dir(toy["items"], "aligned_v1", fold))
        assert vectors.shape == (60, CFG["align_dim"]) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        assert meta["fold"] == fold and meta["uses_behavior"] and meta["config_sha256"]
    full = contracts.read_vectors(align.vector_dir(toy["items"], "aligned_v1", None))[2]
    fold2 = contracts.read_vectors(align.vector_dir(toy["items"], "aligned_v1", 2))[2]
    assert full["excluded_users"] == 0 and fold2["excluded_users"] > 0
    assert fold2["train_users"] + fold2["excluded_users"] == 30
    again = align.run(toy["data"], toy["items"], CFG, 2)
    assert again["skipped"]


def test_align_is_deterministic(toy, tmp_path):
    _build_and_align(toy)
    first = np.load(align.vector_dir(toy["items"], "aligned_v1", None) / "vectors.npy")
    other = tmp_path / "other_items"
    features.build(toy["data"], toy["output"], other, CFG)
    align.run(toy["data"], other, CFG, None)
    assert np.array_equal(first, np.load(align.vector_dir(other, "aligned_v1", None) / "vectors.npy"))


def test_fold_vectors_do_not_depend_on_fold_users_behaviour(toy, tmp_path):
    """Rewriting every fold-k user's sequence leaves fold-k vectors byte-identical (no leakage)."""
    fold = 1
    _build_and_align(toy, folds=(None, fold))
    before_fold = np.load(align.vector_dir(toy["items"], "aligned_v1", fold) / "vectors.npy")
    before_full = np.load(align.vector_dir(toy["items"], "aligned_v1", None) / "vectors.npy")
    behavior = TrainingBehavior.load(toy["data"], "microlens", 5, 2025)
    rng = np.random.default_rng(99)
    changed = [(u, rng.choice(toy["item_ids"], size=6, replace=False).tolist()
                if behavior.assignment[u] == fold else items) for u, items in toy["users"]]
    assert changed != toy["users"]
    _write_split(toy["data"] / "microlens" / "train.tsv", changed)
    items2 = tmp_path / "items2"
    features.build(toy["data"], toy["output"], items2, CFG)
    for f in (None, fold):
        align.run(toy["data"], items2, CFG, f)
    assert np.array_equal(before_fold, np.load(align.vector_dir(items2, "aligned_v1", fold) / "vectors.npy"))
    assert not np.array_equal(before_full, np.load(align.vector_dir(items2, "aligned_v1", None) / "vectors.npy"))


def test_validation_and_test_users_never_enter_fitting(toy, tmp_path):
    _build_and_align(toy, folds=(None, 0))
    before = {f: np.load(align.vector_dir(toy["items"], "aligned_v1", f) / "vectors.npy") for f in (None, 0)}
    table_before = features.load_table(toy["items"])
    for split in ("val", "test"):
        _write_split(toy["data"] / "microlens" / f"{split}.tsv", [(f"{split}x", toy["item_ids"][:20].tolist())])
    items2 = tmp_path / "items2"
    _build_and_align({**toy, "items": items2}, folds=(None, 0))
    for f in (None, 0):
        assert np.array_equal(before[f], np.load(align.vector_dir(items2, "aligned_v1", f) / "vectors.npy"))
    assert features.load_table(items2)["train_freq"].equals(table_before["train_freq"])


# ---------------------------------------------------------------- semantic ids

def test_rq_kmeans_codes_and_stats():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 8)).astype(np.float32)
    codes, books, errors = semantic_ids.rq_kmeans(x, levels=3, codebook=8, seed=0, n_init=1)
    assert codes.shape == (200, 3) and codes.min() >= 0 and codes.max() < 8
    assert books.shape == (3, 8, 8) and errors[0] > errors[1] > errors[2]
    recon = sum(books[level][codes[:, level]] for level in range(3))
    assert np.isclose(((x - recon) ** 2).sum(axis=1).mean(), errors[-1], rtol=1e-4)
    stats = semantic_ids.code_stats(codes, 8)
    assert stats["levels"]["1"]["utilization"] == 1.0
    assert 0 <= stats["collision_rate"] <= 1 and stats["unique_full_codes"] <= 200
    dup = semantic_ids.code_stats(np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]]), 4)
    assert dup["collision_rate"] == pytest.approx(2 / 3) and dup["prefix1"]["collision_rate"] == pytest.approx(2 / 3)


def test_semantic_ids_per_fold_follow_their_vectors(toy):
    _build_and_align(toy, folds=(None, 3))
    for fold in (None, 3):
        out = toy["items"] / "semantic_ids" / "aligned_v1"
        out = out if fold is None else out / f"fold{fold}"
        semantic_ids.build(align.vector_dir(toy["items"], "aligned_v1", fold), out, CFG, "aligned_v1", fold, 2025)
        ids, codes, meta = contracts.read_semantic_ids(out)
        assert codes.shape == (60, 3) and codes.dtype == np.int16 and meta["fold"] == fold
        assert (out / "codebooks.npy").exists() and "collision_rate" in meta["stats"]
    with pytest.raises(contracts.ContractError, match="fold"):
        semantic_ids.build(align.vector_dir(toy["items"], "aligned_v1", 3), toy["items"] / "bad", CFG, "x", None, 0)


# ---------------------------------------------------------------- store (local and published)

def _full_pipeline(toy):
    _build_and_align(toy, folds=(None, *range(5)))
    for fold in (None, *range(5)):
        out = toy["items"] / "semantic_ids" / "aligned_v1"
        semantic_ids.build(align.vector_dir(toy["items"], "aligned_v1", fold),
                           out if fold is None else out / f"fold{fold}", CFG, "aligned_v1", fold, 2025)
    semantic_ids.build(toy["items"] / "vectors" / "fusion_clip", toy["items"] / "semantic_ids" / "clip_v1",
                       CFG, "clip_v1", None, 2025)


def test_item_store_local_and_published(toy, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mmrr.v3.commands import items_publish

    _full_pipeline(toy)
    local = ItemStore.local(toy["items"])
    first = int(toy["item_ids"][0])
    assert local.index(first) == 0 and local.row(first) == 2 and local.row(999_999) == 1
    assert local.vectors("aligned_v1").shape == (60, 8)
    padded = local.vectors("aligned_v1", fold=4, padded=True)
    assert padded.shape == (62, 8) and not padded[:2].any()
    assert np.array_equal(padded[local.row(first)], local.vectors("aligned_v1", 4)[0])
    assert local.semantic_ids("aligned_v1", fold=2).shape == (60, 3)
    assert local.hashtags(int(toy["item_ids"][1])) == ["food"] and local.hashtags(999_999) == []
    assert local.hashtag_bow().shape[0] == 60
    freq = local.train_freq()
    rows = local.rows(toy["item_ids"], min_freq=2)
    assert np.all(rows[freq < 2] == 1) and np.all(rows[freq >= 2] >= 2)
    assert not np.array_equal(local.train_freq(0), freq) or freq.sum() == 0

    shared = tmp_path / "shared"
    monkeypatch.setenv("MMRR_SHARED_ROOT", str(shared))
    items_publish.run(SimpleNamespace(items_root=toy["items"], only=list(items_publish.NOTES), skip_existing=False))
    published = ItemStore.published(shared)
    for fold in (None, 0, 4):
        assert np.array_equal(published.vectors("aligned_v1", fold), local.vectors("aligned_v1", fold))
        assert np.array_equal(published.semantic_ids("aligned_v1", fold), local.semantic_ids("aligned_v1", fold))
    assert np.array_equal(published.vectors("fusion_clip"), local.vectors("fusion_clip"))
    assert np.array_equal(published.semantic_ids("clip_v1"), local.semantic_ids("clip_v1"))
    with pytest.raises(ValueError):
        published.vectors("text_clip", fold=0)


def test_item_store_refuses_mismatched_items_or_fold(toy):
    _full_pipeline(toy)
    store = ItemStore.local(toy["items"])
    fold_dir = align.vector_dir(toy["items"], "aligned_v1", 1)
    meta = json.loads((fold_dir / "meta.json").read_text(encoding="utf-8"))
    meta["fold"] = 2
    (fold_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(contracts.ContractError, match="fold"):
        store.vectors("aligned_v1", 1)
    bad = toy["items"] / "vectors" / "shuffled"
    ids, vectors, meta = contracts.read_vectors(toy["items"] / "vectors" / "text_clip")
    contracts.write_vectors(bad, ids[::-1].copy(), vectors[::-1].copy(), {**meta, "name": "shuffled"})
    with pytest.raises(contracts.ContractError, match="item_ids"):
        store.vectors("shuffled")


# ---------------------------------------------------------------- evaluation

def test_target_ranks_match_brute_force_and_exclude_history():
    rng = np.random.default_rng(3)
    ids = np.arange(30) * 2 + 5
    V = rng.normal(size=(30, 6)).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    histories = [[int(ids[i]) for i in rng.choice(30, size=4, replace=False)] for _ in range(20)]
    targets = [int(ids[rng.integers(30)]) for _ in range(20)]
    histories[0] = [targets[0], int(ids[0])] if targets[0] != ids[0] else [targets[0]]
    for mode in evaluate.QUERY_MODES:
        ranks = evaluate.target_ranks(V, ids, histories, targets, mode, batch=7)
        for h, t, r in zip(histories, targets, ranks):
            rows = [int(np.where(ids == i)[0][0]) for i in h]
            sims = V[rows] @ V.T
            if mode == "last":
                s = sims[-1]
            elif mode == "mean":
                q = V[rows].sum(0)
                s = (q / np.linalg.norm(q)) @ V.T
            else:
                s = 0.75 * sims.max(0) + 0.25 * sims[-1]
            s[rows] = -np.inf
            order = sorted(range(30), key=lambda j: (-s[j], ids[j]))
            expected = None if t in h else order.index(int(np.where(ids == t)[0][0])) + 1
            assert r == expected
    assert evaluate.target_ranks(V, ids, histories[:1], targets[:1], "last")[0] is None


def test_ties_break_by_item_id_and_buckets():
    ids = np.array([1, 2, 3, 4])
    V = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], dtype=np.float32)
    assert evaluate.target_ranks(V, ids, [[1]], [3], "last") == [2]
    assert evaluate.target_ranks(V, ids, [[1]], [2], "last") == [1]
    buckets = evaluate.recall_by_bucket([1, None, 3, 50], [0, 5, 50, 500], [10])
    assert buckets["0"]["Recall@10"] == 1.0 and buckets["1-10"]["Recall@10"] == 0.0
    assert buckets[">100"]["n"] == 1 and buckets[">100"]["Recall@10"] == 0.0


def test_shared_tag_rate_detects_tag_clusters():
    from scipy import sparse

    bow = sparse.csr_matrix(np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=np.float32))
    aligned = evaluate.shared_tag_rate(bow, np.array([0, 0, 1, 1]))
    assert aligned["same_code_share_rate"] == 1.0 and aligned["random_share_rate"] == pytest.approx(1 / 3)
    mixed = evaluate.shared_tag_rate(bow, np.array([0, 1, 0, 1]))
    assert mixed["same_code_share_rate"] == 0.0
    assert evaluate.primary_tag_nmi(bow, np.array([0, 0, 1, 1])) == pytest.approx(1.0)


def test_label_agreement_and_category_input(toy):
    perfect = evaluate.label_agreement(np.array([0, 0, 1, 1, 2]), np.array([1, 1, 2, 2, 0]))
    assert perfect["n"] == 4 and perfect["purity"] == 1.0 and perfect["nmi"] == pytest.approx(1.0)
    (toy["data"] / "microlens_official" / "100k").mkdir(parents=True)
    (toy["data"] / "microlens_official" / "100k" / "tags_to_summary.csv").write_text(
        "".join(f"{item},{'Game' if k % 2 else 'Music'}\n" for k, item in enumerate(toy["item_ids"][:50])),
        encoding="utf-8")
    cfg = {**CFG, "align_inputs": ["text_clip", "cover_clip", "hashtags", "category"]}
    features.build(toy["data"], toy["output"], toy["items"], cfg)
    table = features.load_table(toy["items"])
    assert set(table["category_id"]) == {0, 1, 2} and table["category"].isna().sum() == 10
    _, dense, _, _ = align.model_inputs(toy["items"], cfg)
    assert dense.shape[1] == 16 + 16 + 1 + 2

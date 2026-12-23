"""WS3 experiment scripts/v3/align_mask_partners.py: control equals the released aligner, mask, leakage."""
import importlib.util

import numpy as np
import pytest

from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash
from mmrr.v3.items import align, features
from mmrr.v3.items.behavior import TrainingBehavior
from test_items import CFG, _write_split, toy  # noqa: F401 - toy is a fixture

_spec = importlib.util.spec_from_file_location("align_mask_partners",
                                               paths.REPO_ROOT / "scripts" / "v3" / "align_mask_partners.py")
amp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(amp)


def _train(toy, partners, folds=(None,), items=None, seed=2025):
    items = items or toy["items"]
    if not (items / "item_table.parquet").exists():
        features.build(toy["data"], toy["output"], items, CFG)
    for fold in folds:
        amp.run(toy["data"], items, CFG, fold, partners, seed)
    return {f: contracts.read_vectors(align.vector_dir(items, amp.version_name(partners, seed), f)) for f in folds}


def test_control_is_byte_identical_to_the_released_aligner(toy):
    control = _train(toy, "none", folds=(None, 2))
    for fold in (None, 2):
        align.run(toy["data"], toy["items"], CFG, fold)
        ids, vectors, meta = contracts.read_vectors(align.vector_dir(toy["items"], "aligned_v1", fold))
        assert np.array_equal(control[fold][1], vectors) and np.array_equal(control[fold][0], ids)
        assert control[fold][2]["config_sha256"] == meta["config_sha256"] == config_hash(CFG)


def test_masks_cover_known_partners_only():
    torch = pytest.importorskip("torch")
    A, B, C, D, X, Y = range(6)
    a, b = np.array([A, A, D, X]), np.array([B, C, A, Y])  # training pairs AB, AC, DA, XY
    ia, ib = torch.tensor([A, A, X]), torch.tensor([B, C, Y])  # batch AB, AC, XY
    off = torch.eye(3, dtype=torch.bool)

    released, extra = amp.batch_masks(ia, ib, None)
    assert extra == [0, 0] and not released[0].any()                       # A -> B still has C as a negative
    assert released[1].nonzero().tolist() == [[0, 1], [1, 0]]              # B, C -> the other copy of A

    directed, extra = amp.batch_masks(ia, ib, amp.known_partners(a, b, 6, "directed"))
    assert directed[0].tolist() == [[False, True, False], [True, False, False], [False, False, False]]
    assert torch.equal(directed[1], released[1]) and extra == [2, 0]       # those cells were already masked
    assert not (directed[0] & off).any() and not (directed[1] & off).any()  # the positive is never masked

    # batch AB, XD: only (D, A) is a training pair, so D is a partner of A only when the order is ignored
    ia, ib = torch.tensor([A, X]), torch.tensor([B, D])
    assert not amp.batch_masks(ia, ib, amp.known_partners(a, b, 6, "directed"))[0][0].any()
    both, extra = amp.batch_masks(ia, ib, amp.known_partners(a, b, 6, "both"))
    assert both[0].nonzero().tolist() == [[0, 1]] and both[1].nonzero().tolist() == [[1, 0]] and extra == [1, 1]
    assert amp.known_partners(a, b, 6, "none") is None
    with pytest.raises(ValueError):
        amp.known_partners(a, b, 6, "other")


def test_masked_versions_are_deterministic_and_labelled(toy, tmp_path):
    first = _train(toy, "directed")[None]
    again = _train(toy, "directed", items=tmp_path / "again")[None]
    control = _train(toy, "none")[None]
    assert np.array_equal(first[1], again[1]) and not np.array_equal(first[1], control[1])
    assert first[2]["config"]["align_mask_partners"] == "directed"
    assert first[2]["config_sha256"] != control[2]["config_sha256"]
    assert first[2]["history"][-1]["masked_partners_per_row"][0] > 0
    assert amp.run(toy["data"], toy["items"], CFG, None, "directed", 2025)["skipped"]


@pytest.mark.parametrize("partners", ["directed", "both"])
def test_partners_never_come_from_held_out_users(toy, tmp_path, partners):
    """Rewriting fold-1, validation and test users leaves the fold-1 version byte-identical."""
    before = _train(toy, partners, folds=(None, 1))
    behavior = TrainingBehavior.load(toy["data"], "microlens", 5, 2025)
    rng = np.random.default_rng(99)
    _write_split(toy["data"] / "microlens" / "train.tsv",
                 [(u, rng.choice(toy["item_ids"], size=6, replace=False).tolist()
                   if behavior.assignment[u] == 1 else items) for u, items in toy["users"]])
    for split in ("val", "test"):
        _write_split(toy["data"] / "microlens" / f"{split}.tsv", [(f"{split}x", toy["item_ids"][:20].tolist())])
    after = _train(toy, partners, folds=(None, 1), items=tmp_path / "items2")
    assert np.array_equal(before[1][1], after[1][1])
    assert not np.array_equal(before[None][1], after[None][1])


def test_compare_pairs_seeds_and_buckets():
    base = {1: [1, 9, 9, None], 2: [1, 9, 1, None]}
    variant = {1: [1, 1, 9, 1], 2: [9, 1, 1, None]}
    out = amp.compare(base, variant, np.array([0, 5, 50, 500]), [5])["Recall@5"]
    assert out["per_seed"]["1"]["diff"] == pytest.approx(0.5) and out["per_seed"]["2"]["diff"] == pytest.approx(0.0)
    assert out["seed_mean"]["diff"] == pytest.approx(0.25) and out["seed_mean"]["n"] == 4
    assert out["seed_mean"]["ci_low"] <= 0.25 <= out["seed_mean"]["ci_high"]
    assert {k: v["diff"] for k, v in out["buckets"].items()} == {"0": -0.5, "1-10": 1.0, "11-100": 0.0, ">100": 0.5,
                                                                "<=10": 0.25}


def test_bootstrap_mean_matches_resampling():
    from mmrr.v3.items import evaluate

    rng = np.random.default_rng(0)
    base, variant = rng.integers(1, 20, size=4000).tolist(), rng.integers(1, 20, size=4000).tolist()
    direct = evaluate.paired_recall_bootstrap(base, variant, 10)
    fast = amp.bootstrap_mean(amp.hits(variant, 10) - amp.hits(base, 10))
    assert fast["diff"] == pytest.approx(direct["diff"])
    assert fast["ci_low"] == pytest.approx(direct["ci_low"], abs=0.003)
    assert fast["ci_high"] == pytest.approx(direct["ci_high"], abs=0.003)

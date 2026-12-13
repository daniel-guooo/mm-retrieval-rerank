"""WS1: ID check, item table, protocol B time split, protocol C KuaiRand tables (synthetic data)."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mmrr.v3 import contracts
from mmrr.v3.data import item_table, kuairand, microlens_official as mo, temporal, ws1_config

CFG = ws1_config.load()
DATA_ROOT = Path(os.environ.get("MMRR_DATA_ROOT", ""))
HAS_OFFICIAL = (DATA_ROOT / CFG["official_50k_dir"] / mo.OFFICIAL_FILES["pairs_csv"]).is_file()
HAS_KUAIRAND = (DATA_ROOT / CFG["kuairand_dir"] / "data" / kuairand.LOGS["random_4_22_to_5_08"]).is_file()

# user -> (split, [(item, timestamp ms), ...]) in chronological order
USERS = {
    "1": ("train", [(1, 1_000), (2, 2_000), (3, 3_000), (4, 9_000)]),
    "2": ("train", [(2, 1_500), (5, 4_000), (6, 8_000)]),
    "3": ("train", [(1, 2_500), (3, 5_000), (7, 7_000), (8, 9_500), (9, 10_000)]),
    "4": ("val", [(4, 3_500), (6, 6_000), (8, 8_500), (10, 9_900)]),
    "5": ("test", [(9, 4_500), (10, 6_500), (2, 7_500), (11, 10_500)]),
}
TITLES = {i: f"video {i} # tag{i % 3} # common tag" for i in range(1, 12)}


def _write_seq(path, rows, newline="\n"):
    path.write_text("".join(f"{u}\t{' '.join(str(i) for i in items)}{newline}" for u, items in rows.items()),
                    encoding="utf-8")


def _write_titles(path, titles):
    frame = pd.DataFrame({"item": list(titles), "title": list(titles.values())})
    frame.to_csv(path, index=False)


@pytest.fixture
def micro_root(tmp_path):
    root = tmp_path / "data"
    subset, official, o100 = root / "microlens", root / "microlens_official" / "50k", root / "microlens_official" / "100k"
    for d in (subset, official, o100):
        d.mkdir(parents=True)
    seqs = {u: [i for i, _ in rows] for u, (_, rows) in USERS.items()}
    _write_seq(subset / "Microlens_pairs.csv", seqs)
    _write_seq(official / "MicroLens-50k_pairs.tsv", seqs, newline="\r\n")
    for split in contracts.SPLITS:
        _write_seq(subset / f"{split}.tsv", {u: seqs[u] for u, (s, _) in USERS.items() if s == split}, "\r\n")
    _write_titles(subset / "Microlens_titles.csv", TITLES)
    _write_titles(official / "MicroLens-50k_titles.csv", TITLES)
    pairs = [(int(u), i, t) for u, (_, rows) in USERS.items() for i, t in rows]
    pd.DataFrame(sorted(pairs, key=lambda r: (r[1], r[2])), columns=["user", "item", "timestamp"]).to_csv(
        official / "MicroLens-50k_pairs.csv", index=False)
    (official / "MicroLens-50k_likes_and_views.txt").write_text(
        "".join(f"{i}\t{i * 10}\t{i * 100}\n" for i in TITLES), encoding="utf-8")
    (o100 / "tags_to_summary.csv").write_text("".join(f"{i},Cat{i % 2}\n" for i in range(1, 13)), encoding="utf-8")
    comments = [f"{u}\t{i}\tnice {i}\r\n" for u, i, _ in pairs] + ["999\t3\tother user\r\n", "998\t4glued\r\n",
                                                                   "997\t5\tline one\r\n", "line two\r\n"]
    (o100 / "MicroLens-100k_comment_en.txt").write_text("".join(comments), encoding="utf-8")
    return root


# ---------------------------------------------------------------- v3-verify-ids

def test_identical_ids_match_fully_with_timestamps(micro_root):
    id_map, report = mo.verify(micro_root, CFG)
    assert report["ok"] and report["match_rate_interactions"] == 1.0 and report["exceptions"] == []
    assert report["user_mapping"] == {"identity": 5} and report["item_mapping"] == {"identity": 11}
    assert len(id_map) == sum(len(r) for _, r in USERS.values())
    row = id_map[(id_map["hanorec_user"] == "3") & (id_map["position"] == 2)].iloc[0]
    assert row["item_id"] == 7 and row["timestamp"] == 7_000 and row["split"] == "train"
    mo.validate_id_map(id_map)


def test_fallbacks_map_renumbered_users_and_items(micro_root):
    official = micro_root / "microlens_official" / "50k"
    # official renumbers user u -> 100+u and item i -> 50+i (titles carry the identity)
    seqs = {str(100 + int(u)): [50 + i for i, _ in rows] for u, (_, rows) in USERS.items()}
    _write_seq(official / "MicroLens-50k_pairs.tsv", seqs)
    _write_titles(official / "MicroLens-50k_titles.csv", {50 + i: t for i, t in TITLES.items()})
    pairs = [(100 + int(u), 50 + i, t) for u, (_, rows) in USERS.items() for i, t in rows]
    pd.DataFrame(pairs, columns=["user", "item", "timestamp"]).to_csv(official / "MicroLens-50k_pairs.csv", index=False)
    id_map, report = mo.verify(micro_root, CFG)
    assert report["ok"]
    assert report["user_mapping"] == {"sequence_hash": 5} and report["item_mapping"] == {"title": 11}
    row = id_map[(id_map["hanorec_user"] == "1") & (id_map["position"] == 0)].iloc[0]
    assert row["official_user"] == 101 and row["official_item_id"] == 51 and row["item_id"] == 1


def test_mismatches_are_listed_one_by_one(micro_root):
    official = micro_root / "microlens_official" / "50k"
    seqs = {u: [i for i, _ in rows] for u, (_, rows) in USERS.items()}
    seqs["2"] = [2, 6, 5]  # order differs from the subset
    _write_seq(official / "MicroLens-50k_pairs.tsv", seqs)
    id_map, report = mo.verify(micro_root, CFG)
    assert not report["ok"]
    kinds = {(e["kind"], e.get("hanorec_user", e.get("official_user"))) for e in report["exceptions"]}
    assert ("user_unmapped", "2") in kinds
    assert report["match_rate_users"] == pytest.approx(4 / 5)
    assert "2" not in set(id_map["hanorec_user"])
    with pytest.raises(ValueError, match="exceptions"):
        mo.export(micro_root, micro_root.parent / "out", CFG)


def test_export_writes_map_report_and_meta(micro_root, tmp_path):
    meta = mo.export(micro_root, tmp_path / "id_map", CFG)
    assert meta["ok"] and meta["n_rows"] == 20
    assert json.loads((tmp_path / "id_map" / "verify_report.json").read_text())["n_exceptions"] == 0
    assert len(mo.read_id_map(tmp_path / "id_map")) == 20


def test_comment_reader_repairs_missing_tab_and_continuation(micro_root):
    comments, stats = mo.read_comments(micro_root / "microlens_official" / "100k" / "MicroLens-100k_comment_en.txt")
    assert stats["missing_second_tab"] == 1 and stats["continuation_lines"] == 1
    glued = comments[comments["user"] == 998].iloc[0]
    assert glued["item_id"] == 4 and glued["comment"] == "glued"
    assert comments[comments["user"] == 997].iloc[0]["comment"] == "line one\nline two"


# ---------------------------------------------------------------- item table

def test_hashtags_are_cut_at_punctuation_and_deduplicated():
    assert item_table.parse_hashtags("text # Comic # Two Yuan # comic") == ["comic", "two yuan"]
    assert item_table.parse_hashtags("# Dragon, how do you # x") == ["dragon", "x"]
    assert item_table.parse_hashtags("no tags here") == []
    assert item_table.parse_hashtags("#a b c d e f g h") == ["a b c d e f"]


def test_item_table_rows_freq_and_leak_flags(micro_root, tmp_path):
    clip = tmp_path / "clip"
    clip.mkdir()
    np.save(clip / "item_ids.npy", np.arange(1, 12, dtype=np.int64))
    np.save(clip / "item_has_img.npy", np.array([True] * 10 + [False]))
    meta = item_table.export(micro_root, tmp_path / "items", CFG, clip_dir=clip)
    table = item_table.read_item_table(tmp_path / "items")
    assert list(table["row"]) == list(range(2, 13))
    freq = dict(zip(table["item_id"], table["train_freq"]))
    assert freq[1] == 2 and freq[10] == 0 and freq[11] == 0  # val/test users never count
    assert table.set_index("item_id").loc[11, "cover_path"] is pd.NA
    assert table.set_index("item_id").loc[3, "category"] == "Cat1"
    assert set(meta["leak_risk_columns"]) >= {"likes", "views"}
    comments = pd.read_parquet(tmp_path / "items" / "comments_100k.parquet")
    assert comments["in_50k"].sum() == 20 and comments.loc[~comments["in_50k"], "timestamp"].isna().all()


# ---------------------------------------------------------------- protocol B

def _temporal_cfg(val_q=0.6, test_q=0.8):
    return {**CFG, "temporal": {**CFG["temporal"], "val_quantile": val_q, "test_quantile": test_q, "folds": 2}}


def _assert_no_time_travel(tables, inter, cut_val, cut_test):
    stamp = {(u, int(p)): int(t) for u, p, t in zip(inter["user"], inter["position"], inter["timestamp"])}
    item_at = {(u, int(p)): int(i) for u, p, i in zip(inter["user"], inter["position"], inter["item_id"])}
    for split, frame in tables.items():
        for row in frame.itertuples():
            assert item_at[(row.user, row.prefix_end)] == row.target
            assert stamp[(row.user, row.prefix_end)] == row.timestamp
            first = row.full_history_len - len(row.history)
            for offset, item in enumerate(row.history):
                position = first + offset
                assert item_at[(row.user, position)] == item
                assert stamp[(row.user, position)] < row.timestamp  # strictly earlier: no time travel
        if split == "train":
            assert (frame["timestamp"] < cut_val).all()
        elif split == "val":
            assert frame["timestamp"].between(cut_val, cut_test - 1).all()
        else:
            assert (frame["timestamp"] >= cut_test).all()
    fit = inter[inter["split"] == "train"]
    assert (fit["timestamp"] < cut_val).all()


def test_temporal_split_has_no_time_travel(micro_root):
    id_map, _ = mo.verify(micro_root, CFG)
    tables, inter, days, meta = temporal.build(id_map, _temporal_cfg())
    assert sum(meta["interactions"].values()) == len(id_map)
    assert meta["interactions"]["train"] == 12 and meta["cut_val_ms"] == 7_500 and meta["cut_test_ms"] == 9_500
    _assert_no_time_travel(tables, inter, meta["cut_val_ms"], meta["cut_test_ms"])
    test = tables["test"].set_index("query_id")
    assert test.loc["5__3", "history"] == [9, 10, 2] and bool(test.loc["5__3", "target_new"])
    assert int(days["n_interactions"].sum()) == len(id_map)


def test_temporal_validator_refuses_future_history(micro_root):
    id_map, _ = mo.verify(micro_root, CFG)
    tables, _, _, meta = temporal.build(id_map, _temporal_cfg())
    broken = tables["val"].copy()
    broken.loc[broken.index[0], "history_last_ts"] = broken.loc[broken.index[0], "timestamp"]
    with pytest.raises(contracts.ContractError, match="time travel"):
        temporal.validate_temporal_queries(broken, "val", meta["cut_val_ms"], meta["cut_test_ms"], 50)
    leaked = tables["train"].copy()
    leaked.loc[leaked.index[0], "timestamp"] = meta["cut_val_ms"]
    with pytest.raises(contracts.ContractError, match="outside"):
        temporal.validate_temporal_queries(leaked, "train", meta["cut_val_ms"], meta["cut_test_ms"], 50)


def test_temporal_export_is_deterministic_and_needs_clean_id_map(micro_root, tmp_path):
    mo.export(micro_root, tmp_path / "id_map", CFG)
    a = temporal.export(tmp_path / "id_map", tmp_path / "t1", _temporal_cfg())
    b = temporal.export(tmp_path / "id_map", tmp_path / "t2", _temporal_cfg())
    assert {k: v for k, v in a["files"].items()} == {k: v for k, v in b["files"].items()}
    frame = temporal.read_temporal_queries(tmp_path / "t1", "train")
    assert frame.groupby("user")["fold"].nunique().max() == 1
    meta_path = tmp_path / "id_map" / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "ok": False}))
    with pytest.raises(ValueError, match="KuaiRand"):
        temporal.export(tmp_path / "id_map", tmp_path / "t3", _temporal_cfg())


@pytest.mark.skipif(not HAS_OFFICIAL, reason="needs MMRR_DATA_ROOT with microlens_official/50k")
def test_real_microlens_ids_match_and_split_has_no_time_travel():
    id_map, report = mo.verify(DATA_ROOT, CFG)
    assert report["ok"], report["exceptions"][:5]
    assert report["counts"]["split_interactions"] == 359_708 and report["match_rate_interactions"] == 1.0
    tables, inter, _, meta = temporal.build(id_map, CFG)
    assert abs(meta["interaction_share"]["train"] - 0.8) < 1e-3
    for split, frame in tables.items():
        temporal.validate_temporal_queries(frame, split, meta["cut_val_ms"], meta["cut_test_ms"], 50)
    # Full check of every history item against the interaction timestamps on a sample of queries.
    sample = {s: f.sample(min(len(f), 3000), random_state=0) for s, f in tables.items()}
    _assert_no_time_travel(sample, inter, meta["cut_val_ms"], meta["cut_test_ms"])


# ---------------------------------------------------------------- protocol C

LOG_ROWS = {
    # user, video, date, time_ms, click, long_view, like, hate, play, duration
    "standard_4_08_to_4_21": [(0, 1, 20220410, 1_000, 1, 1, 0, 0, 9_000, 10_000),
                              (0, 2, 20220410, 2_000, 0, 0, 0, 0, 100, 50_000),
                              (0, 2, 20220410, 2_000, 0, 0, 0, 0, 100, 50_000),  # exact duplicate
                              (1, 3, 20220411, 1_500, 1, 0, 1, 0, 2_000, 30_000),
                              (2, 1, 20220412, 3_000, 1, 1, 0, 0, 10_000, 10_000)],
    "standard_4_22_to_5_08": [(0, 3, 20220423, 5_000, 1, 1, 0, 0, 30_000, 30_000),
                              (1, 4, 20220424, 6_000, 0, 0, 0, 1, 0, 0)],
    "random_4_22_to_5_08": [(0, 4, 20220425, 5_000, 1, 0, 0, 0, 500, 20_000),  # same ms as a click: not history
                            (0, 1, 20220504, 9_000, 0, 0, 0, 0, 300, 10_000),
                            (1, 2, 20220430, 7_000, 0, 0, 0, 1, 50, 50_000),
                            (2, 3, 20220505, 8_000, 1, 1, 1, 0, 30_000, 30_000)],
}


@pytest.fixture
def kuai_root(tmp_path):
    root = tmp_path / "data"
    data = root / "kuairand" / "pure" / "data"
    data.mkdir(parents=True)
    for name, rows in LOG_ROWS.items():
        records = []
        for user, video, date, time_ms, click, long_view, like, hate, play, duration in rows:
            record = dict.fromkeys(kuairand.LOG_COLUMNS, 0)
            record.update(user_id=user, video_id=video, date=date, hourmin=1200, time_ms=time_ms, is_click=click,
                          long_view=long_view, is_like=like, is_hate=hate, play_time_ms=play, duration_ms=duration,
                          is_rand=int(name.startswith("random")), tab=1)
            records.append(record)
        pd.DataFrame(records, columns=list(kuairand.LOG_COLUMNS)).to_csv(data / kuairand.LOGS[name], index=False)
    pd.DataFrame({"user_id": [0, 1, 2], "user_active_degree": ["full_active"] * 3}).to_csv(
        data / kuairand.FEATURE_FILES["users"], index=False)
    pd.DataFrame({"video_id": [1, 2, 3, 4], "video_duration": [10_000, 50_000, 30_000, None], "tag": [1, 2, 1, 3]}).to_csv(
        data / kuairand.FEATURE_FILES["videos_basic"], index=False)
    pd.DataFrame({"video_id": [1, 2, 3, 4], "counts": [5, 4, 3, 2]}).to_csv(
        data / kuairand.FEATURE_FILES["videos_statistic"], index=False)
    return root


def _kuai_cfg(**overrides):
    expected = {"users": 3, "standard_rows": 7, "random_rows": 4, "videos_readme_text": 4, "videos_readme_table": 4}
    return {**CFG, "kuairand": {**CFG["kuairand"], "folds": 2, "duration_buckets": 2, "expected": expected,
                                **overrides}}


def test_kuairand_splits_labels_and_histories(kuai_root):
    built = kuairand.build(kuai_root, _kuai_cfg())
    queries, labels, report = built["queries"], built["labels"], built["report"]
    kuairand.validate(queries, labels, 20220503)
    assert report["exact_duplicates"]["rows"] == 1 and report["rows_after_dedup"] == 10
    assert all(v for k, v in report["checks"].items())
    assert dict(queries["split"].value_counts()) == {"train": 6, "val": 2, "test": 2}
    q = queries.set_index("query_id")
    # user 0: clicks at 1_000 (video 1) and 5_000 (video 3); the random row at 5_000 sees only the first
    random_row = q[(q["user"] == "0") & (q["log"] == "random_4_22_to_5_08") & (q["time_ms"] == 5_000)].iloc[0]
    assert random_row["prefix_end"] == 1 and random_row["split"] == "val"
    sequences = {u: (np.asarray(i), np.asarray(t)) for u, i, t in
                 zip(built["click_sequences"]["user"], built["click_sequences"]["items"], built["click_sequences"]["times"])}
    later = q[(q["user"] == "0") & (q["time_ms"] == 9_000)].iloc[0]
    assert kuairand.histories(sequences, ["0"], [later["prefix_end"]], 50) == [[1, 3, 4]]
    for row in queries.itertuples():  # every history click is strictly earlier than the impression
        times = sequences.get(row.user, (np.zeros(0), np.zeros(0)))[1][:row.prefix_end]
        assert (times < row.time_ms).all()
    assert set(labels.loc[queries["split"] != "train", "is_rand"]) == {1}
    unknown = labels[labels["duration_ms"] == 0]
    assert (unknown["duration_bucket"] == -1).all() and unknown["watch_pct"].isna().all()


def test_kuairand_strict_past_training_and_export(kuai_root, tmp_path):
    built = kuairand.build(kuai_root, _kuai_cfg(train_logs=["standard_4_08_to_4_21"]))
    assert dict(built["queries"]["split"].value_counts())["unused"] == 2
    meta = kuairand.export(kuai_root, tmp_path / "k", _kuai_cfg())
    assert meta["checks_passed"] and meta["n_items"] == 4
    queries, labels, _ = kuairand.read(tmp_path / "k")
    assert len(queries) == len(labels) == 10
    items = pd.read_parquet(tmp_path / "k" / "items.parquet")
    assert list(items["row"]) == [2, 3, 4, 5]


@pytest.mark.skipif(not HAS_KUAIRAND, reason="needs MMRR_DATA_ROOT with kuairand/pure")
def test_real_kuairand_scale_matches_official_counts():
    built = kuairand.build(DATA_ROOT, CFG)
    checks = built["report"]["checks"]
    assert checks["users == expected"] and checks["standard_rows == expected"] and checks["random_rows == expected"]
    assert built["report"]["counts"]["videos_in_logs"] == built["report"]["counts"]["videos_in_features"] == 7583
    kuairand.validate(built["queries"], built["labels"], CFG["kuairand"]["test_first_date"])

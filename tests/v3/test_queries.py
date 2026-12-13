import pandas as pd
import pytest

from mmrr.v3 import contracts
from mmrr.v3.data import queries

from conftest import REAL_DATA, requires_real_data

CFG = {"dataset": "microlens", "history_len": 50, "short_history_len": 5, "folds": 5, "seed": 2025}


def test_train_queries_cover_every_position_without_future_items(toy_data):
    tables = queries.build(toy_data, CFG)
    train = tables["train"]
    assert len(train) == (4 - 1) + (3 - 1) + (5 - 1) + (3 - 1) + (3 - 1)
    rows = {r.query_id: r for r in train.itertuples()}
    assert rows["u1__3"].history == [1, 2, 3] and rows["u1__3"].target == 4
    sequences = dict(queries.read_split(toy_data, "microlens", "train"))
    for r in train.itertuples():
        items = sequences[r.user]
        assert r.history == items[max(0, r.prefix_end - 50):r.prefix_end]
        assert r.target == items[r.prefix_end]


def test_folds_are_per_user_and_deterministic(toy_data):
    a = queries.build(toy_data, CFG)["train"]
    b = queries.build(toy_data, CFG)["train"]
    pd.testing.assert_frame_equal(a, b)
    assert a.groupby("user")["fold"].nunique().max() == 1
    assert set(a["fold"]) <= set(range(5))


def test_holdout_history_is_capped_and_short_table_matches_v2(toy_data):
    tables = queries.build(toy_data, CFG)
    val = tables["val"].set_index("user")
    assert len(val.loc["v1", "history"]) == 50 and val.loc["v1", "target"] == 59
    assert val.loc["v1", "full_history_len"] == 58
    short = tables["val_h5"].set_index("user")
    assert short.loc["v1", "history"] == [54, 55, 56, 57, 58]


def test_overlapping_users_are_refused(toy_data):
    (toy_data / "microlens" / "test.tsv").write_text("u1\t1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="users shared"):
        queries.build(toy_data, CFG)


def test_export_writes_valid_parquet_and_meta(toy_data, tmp_path):
    meta = queries.export(toy_data, tmp_path / "q", CFG)
    assert meta["counts"]["test"] == 1
    frame = contracts.read_queries(tmp_path / "q" / "train.parquet", "train")
    assert isinstance(frame.loc[0, "history"], list)
    with pytest.raises(FileExistsError):
        queries.export(toy_data, tmp_path / "q", CFG)


@requires_real_data
def test_real_microlens_counts():
    tables = queries.build(REAL_DATA.parent.parent, CFG)
    assert len(tables["train"]) == 248_116
    assert len(tables["val"]) == len(tables["test"]) == 5_000

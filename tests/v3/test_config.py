import json

import pytest

from mmrr.v3 import paths
from mmrr.v3.config import config_hash, load_config, validate
from mmrr.v3.data import queries


def test_validate_refuses_unknown_missing_and_wrong_types():
    schema = {"a": int, "b": [int], "c": {"d": float}}
    assert validate({"a": 1, "b": [1, 2], "c": {"d": 1}, "_note": "x"}, schema) == \
        {"a": 1, "b": [1, 2], "c": {"d": 1}}
    with pytest.raises(KeyError):
        validate({"a": 1, "b": [], "c": {"d": 1.0}, "e": 2}, schema)
    with pytest.raises(KeyError):
        validate({"a": 1, "b": []}, schema)
    with pytest.raises(TypeError):
        validate({"a": True, "b": [], "c": {"d": 1.0}}, schema)
    with pytest.raises(TypeError):
        validate({"a": 1, "b": ["x"], "c": {"d": 1.0}}, schema)


def test_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


def test_shipped_configs_parse():
    for path in sorted(paths.CONFIG_DIR.glob("*.json")):
        json.loads(path.read_text(encoding="utf-8"))
    load_config(paths.CONFIG_DIR / "queries.json", queries.SCHEMA)

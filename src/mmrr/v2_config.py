"""Configuration shared by the V2 training and retrieval entry points."""
from math import isfinite

from mmrr.artifacts import load_json
from mmrr.multiroute import TOWER_ROUTES


def load_config(path):
    config = load_json(path)
    model, train, retrieval = (config[key] for key in ("model", "training", "retrieval"))
    positive_ints = [config["folds"], config["history_length"], model["width"], model["heads"],
                     model["layers"], train["epochs"], train["batch_size"], retrieval["rrf_constant"],
                     *retrieval["budgets"]]
    rates = [train["learning_rate"], train["temperature"], *retrieval["weights"].values()]
    if (any(type(n) is not int or n < 1 for n in positive_ints) or type(config["seed"]) is not int
            or config["folds"] < 2 or train["batch_size"] < 2 or model["width"] % model["heads"]
            or model["features"] not in ("multimodal", "content", "id")
            or any(not 0 <= model[key] < 1 for key in ("dropout", "id_dropout"))
            or any(not isfinite(rate) or rate <= 0 for rate in rates)
            or set(retrieval["weights"]) != set(TOWER_ROUTES)
            or not retrieval["budgets"] or sorted(set(retrieval["budgets"])) != retrieval["budgets"]):
        raise ValueError("Invalid V2 experiment configuration")
    return config

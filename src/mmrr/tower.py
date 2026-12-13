"""Train, export and serve the V2 exact-retrieval tower."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from mmrr.artifacts import load_json, new_directory, save_json, sha256
from mmrr.data.loaders import clean_title, dataset_dir, read_interactions, read_titles
from mmrr.data.prefixes import training_prefixes, user_folds
from mmrr.models.two_tower import FIRST_ITEM, PAD, UNKNOWN, TwoTower, in_batch_loss
from mmrr.prepare import CLIP_ARRAYS

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class TowerCatalog:
    ids: np.ndarray
    text: np.ndarray
    cover: np.ndarray
    mask: np.ndarray
    hashes: dict[str, str]

    @classmethod
    def load(cls, dataset, cache):
        sources = {f"{name}.npy": cache / f"{name}.npy" for name in CLIP_ARRAYS}
        ids, text, cover, has_image = [np.load(path, allow_pickle=False) for path in sources.values()]
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 2 or np.any(ids[1:] <= ids[:-1])
                or text.shape != (len(ids), 512) or cover.shape != text.shape
                or has_image.shape != ids.shape or has_image.dtype != np.bool_):
            raise ValueError("Invalid CLIP catalog arrays")
        titles = read_titles(dataset)
        has_title = np.array([bool(clean_title(titles.get(item))) for item in ids])
        mask = np.column_stack((has_title, has_image))
        for array, present in zip((text, cover), mask.T, strict=True):
            if (array.dtype.kind != "f" or not np.isfinite(array).all()
                    or not np.allclose(np.linalg.norm(array[present], axis=1), 1, atol=1e-5)):
                raise ValueError("Present CLIP embeddings must be finite and normalized")
        sources["titles"] = next(dataset_dir(dataset).glob("*_titles.csv"))
        if (cache / "meta.json").is_file():
            meta = load_json(cache / "meta.json")
            if meta.get("dataset") != dataset or meta.get("n_items") != len(ids):
                raise ValueError("CLIP cache metadata and catalog differ")
            sources["clip_meta.json"] = cache / "meta.json"
        return cls(ids, text, cover, mask, {name: sha256(path) for name, path in sources.items()})

    def item_rows(self):
        return {item: row for row, item in enumerate(self.ids.tolist(), FIRST_ITEM)}

    def tensors(self, device):
        return tuple(torch.as_tensor(np.pad(a, ((FIRST_ITEM, 0), (0, 0))), dtype=dtype, device=device)
                     for a, dtype in zip((self.text, self.cover, self.mask),
                                         (torch.float32, torch.float32, torch.bool), strict=True))


def training_batch(model, history, targets, known, video_features, temperature):
    history_vectors, history_valid = model.videos(history, *video_features)
    users, valid = model.users(history_vectors, history_valid)
    target_ids = targets.unique(sorted=True)
    videos, target_valid = model.videos(target_ids, *video_features)
    valid = valid & target_valid[torch.searchsorted(target_ids, targets)]
    if not valid.any():
        return None, 0
    targets = targets[valid]
    videos = videos[torch.searchsorted(target_ids, targets.unique(sorted=True))]
    return in_batch_loss(users[valid], videos, targets, known[valid], temperature), len(targets)


def fit_two_tower(dataset, cache, output, config, *, threads, device, holdout_fold=None):
    catalog = TowerCatalog.load(dataset, cache)
    train_path = dataset_dir(dataset) / "train.tsv"
    train_hash = sha256(train_path)
    observations = read_interactions(dataset, "train")
    rows = catalog.item_rows()
    if any(item not in rows for _, items in observations for item in items):
        raise ValueError("A training item is missing from the frozen catalog")

    length, seed = config["history_length"], config["seed"]
    groups = user_folds(dict(observations), config["folds"], seed)
    prefixes = list(training_prefixes(observations, config["folds"], seed, length))
    if holdout_fold is not None:
        if not 1 <= holdout_fold <= len(groups):
            raise ValueError("Holdout fold must be within the configured user folds")
        holdout = groups[holdout_fold - 1]
        observations = [(user, items) for user, items in observations if user not in holdout]
        prefixes = [prefix for prefix in prefixes if prefix.user not in holdout]
    if len({prefix.target for prefix in prefixes}) < 2:
        raise ValueError("Two-tower training needs at least two distinct targets")
    known = [torch.tensor(sorted({rows[item] for item in items}), dtype=torch.long) for _, items in observations]
    user_rows = {user: index for index, (user, _) in enumerate(observations)}
    users = [user_rows[prefix.user] for prefix in prefixes]
    histories = pack_histories((prefix.history for prefix in prefixes), rows, length)
    targets = torch.tensor([rows[prefix.target] for prefix in prefixes], dtype=torch.long)
    seen = torch.zeros(len(rows) + FIRST_ITEM, dtype=torch.bool)
    seen[torch.cat(known)] = True

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    options = {"n_items": len(rows), "length": length, **config["model"]}
    train = config["training"]
    model = TwoTower(**options).to(device)
    features = (*catalog.tensors(device), seen.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"])
    losses = []
    start = perf_counter()
    with new_directory(output) as stage:
        for epoch in range(train["epochs"]):
            total, count = 0.0, 0
            for batch in torch.randperm(len(prefixes)).split(train["batch_size"]):
                batch_known = pad_sequence([known[users[index]] for index in batch.tolist()], batch_first=True)
                loss, n = training_batch(model, histories[batch].to(device), targets[batch].to(device),
                                         batch_known.to(device), features, train["temperature"])
                if n == 0:
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * n
                count += n
            if not count:
                raise ValueError("No trainable prefixes with the configured video features")
            losses.append({"epoch": epoch + 1, "loss": total / count, "n_queries": count})
            print(f"Two-tower epoch {epoch + 1}/{train['epochs']}: loss={total / count:.5f}, queries={count}",
                  flush=True)
        weights = stage / "two_tower.pt"
        torch.save({"state": model.cpu().state_dict(), "seen": seen}, weights)
        save_json(stage / "two_tower.json", {
            "schema_version": SCHEMA_VERSION, "dataset": dataset, "split": "train",
            "source_sha256": {"train.tsv": train_hash, **catalog.hashes}, "model_sha256": sha256(weights),
            "config": config, "model": options, "device": device, "threads": threads, "loss": losses,
            "n_train_users": len(observations), "n_prefixes": len(prefixes), "n_seen_items": int(seen.sum()),
            "holdout_fold": holdout_fold,
            "fold_users": [len(users) for users in groups], "seconds": perf_counter() - start,
        }, meta=True)


def pack_histories(histories, rows, length):
    tokens = []
    for history in histories:
        items = [rows.get(item, UNKNOWN) for item in history[-length:]]
        tokens.append(items + [PAD] * (length - len(items)))
    return torch.tensor(tokens, dtype=torch.long)


def load_tower(dataset, catalog, checkpoint):
    meta = load_json(checkpoint / "two_tower.json")
    weights = checkpoint / "two_tower.pt"
    source = {"train.tsv": sha256(dataset_dir(dataset) / "train.tsv"), **catalog.hashes}
    if (meta["schema_version"] != SCHEMA_VERSION or meta["dataset"] != dataset or meta["split"] != "train"
            or meta["source_sha256"] != source or meta["model_sha256"] != sha256(weights)
            or meta["model"]["n_items"] != len(catalog.ids)):
        raise ValueError("Two-tower checkpoint does not match the training data, catalog or CLIP features")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = TwoTower(**meta["model"]).eval()
    model.load_state_dict(state["state"])
    return model, state["seen"], meta


def export_video_embeddings(dataset, cache, checkpoint, output, *, batch_size, threads):
    torch.set_num_threads(threads)
    catalog = TowerCatalog.load(dataset, cache)
    model, seen, meta = load_tower(dataset, catalog, checkpoint)
    with new_directory(output) as stage, torch.inference_mode():
        features = (*catalog.tensors("cpu"), seen)
        vectors, eligible = [], []
        for rows in torch.arange(FIRST_ITEM, len(catalog.ids) + FIRST_ITEM).split(batch_size):
            encoded, valid = model.videos(rows, *features)
            vectors.append(encoded.numpy())
            eligible.append(valid.numpy())
        arrays = {"item_ids.npy": catalog.ids, "video_embeddings.npy": np.concatenate(vectors),
                  "eligible.npy": np.concatenate(eligible), "modality_mask.npy": catalog.mask}
        for name, array in arrays.items():
            np.save(stage / name, array, allow_pickle=False)
        save_json(stage / "meta.json", {
            "schema_version": SCHEMA_VERSION, "dataset": dataset,
            "model_sha256": meta["model_sha256"], "source_sha256": meta["source_sha256"],
            "n_items": len(catalog.ids), "n_eligible": int(arrays["eligible.npy"].sum()),
            "width": meta["model"]["width"], "modality_order": ["title", "cover"],
            "sha256": {name: sha256(stage / name) for name in arrays},
        }, meta=True)


class TowerSearch:
    def __init__(self, dataset, catalog, checkpoint, embeddings):
        self.model, _, training = load_tower(dataset, catalog, checkpoint)
        meta = load_json(embeddings / "meta.json")
        names = ("item_ids.npy", "video_embeddings.npy", "eligible.npy", "modality_mask.npy")
        if (meta["schema_version"] != SCHEMA_VERSION or meta["dataset"] != dataset
                or meta["model_sha256"] != training["model_sha256"]
                or meta["source_sha256"] != training["source_sha256"]
                or meta["sha256"] != {name: sha256(embeddings / name) for name in names}):
            raise ValueError("Video index does not match the two-tower checkpoint or catalog")
        ids, vectors, eligible, mask = (np.load(embeddings / name, allow_pickle=False) for name in names)
        if (not np.array_equal(ids, catalog.ids) or not np.array_equal(mask, catalog.mask)
                or vectors.shape != (len(ids), training["model"]["width"]) or vectors.dtype != np.float32
                or eligible.shape != ids.shape or eligible.dtype != np.bool_ or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors[eligible], axis=1), 1, atol=1e-5)
                or np.any(vectors[~eligible])):
            raise ValueError("Invalid exported video index arrays")
        self.ids, self.eligible = ids, eligible
        self.rows = catalog.item_rows()
        self.length = training["model"]["length"]
        self.training = training
        self.history_vectors = torch.from_numpy(np.pad(vectors, ((FIRST_ITEM, 0), (0, 0))))
        self.history_eligible = torch.from_numpy(np.pad(eligible, (FIRST_ITEM, 0)))
        self.model_hash = training["model_sha256"]
        self.index_hash = sha256(embeddings / "meta.json")

    @torch.inference_mode()
    def score_candidates(self, histories, candidates):
        """Cosine scores in input order for zero-based catalog rows. History pad is -1."""
        order = histories.lt(0).long().argsort(dim=1, stable=True)
        aligned = histories.gather(1, order)
        tokens = torch.where(aligned >= 0, aligned + FIRST_ITEM, PAD)
        items = candidates + FIRST_ITEM
        users, valid = self.model.users(self.history_vectors[tokens], self.history_eligible[tokens])
        scores = torch.einsum("bd,bkd->bk", users, self.history_vectors[items])
        return scores.masked_fill(~(valid[:, None] & self.history_eligible[items]), torch.nan).numpy()

    def retrieve(self, histories, k, batch_size=128):
        iterator = iter(histories)
        while batch := list(islice(iterator, batch_size)):
            tokens = pack_histories(batch, self.rows, self.length)
            with torch.inference_mode():
                users, valid = self.model.users(self.history_vectors[tokens], self.history_eligible[tokens])
                scores = (users @ self.history_vectors[FIRST_ITEM:].T).numpy()
            for history, score, usable in zip(batch, scores, valid.tolist(), strict=True):
                if not usable:
                    yield {}
                    continue
                score[~self.eligible] = -np.inf
                score[[self.rows[item] - FIRST_ITEM for item in history if item in self.rows]] = -np.inf
                order = np.argsort(-score, kind="stable")[:k]
                yield {int(self.ids[row]): float(score[row]) for row in order if np.isfinite(score[row])}

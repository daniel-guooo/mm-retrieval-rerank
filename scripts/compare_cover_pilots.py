"""Compare OCR diagnostics on the same MicroLens inputs in two pilot archives."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path


def load_pilot(path):
    with tarfile.open(path, "r:gz") as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return stream.read()

        config = json.loads(read("config.json"))
        summary = json.loads(read("summary.json"))
        records = [json.loads(line) for line in read("features.jsonl").splitlines()]
        failures = [json.loads(line) for line in read("failures.jsonl").splitlines()]
    rows = {row["item_id"]: row for row in records}
    ids = rows.keys() | {row["item_id"] for row in failures}
    if (len(rows) != len(records) or len(ids) != len(records) + len(failures)
            or (len(ids), len(rows), len(failures)) != (summary["selected"], summary["valid"], summary["failed"])):
        raise ValueError(f"Pilot counts or item IDs disagree: {path}")
    return config, summary, rows, ids, failures


def normalized(value):
    return " ".join((value or "").casefold().split())


def compare(before, after, titles_file):
    old_config, old_summary, old, old_ids, _ = load_pilot(before)
    new_config, new_summary, new, new_ids, failures = load_pilot(after)
    fields = ("model", "revision", "titles_sha256", "seed")
    if old_ids != new_ids or any(old_config[key] != new_config[key] for key in fields):
        raise ValueError("Pilot runs must use the same cohort, title data, model, and seed")
    if hashlib.sha256(titles_file.read_bytes()).hexdigest() != old_config["titles_sha256"]:
        raise ValueError("Local title file differs from the pilot source")
    with titles_file.open(encoding="utf-8-sig", newline="") as stream:
        titles = {int(row["item"]): " ".join(row["title"].split()) for row in csv.DictReader(stream)}

    shared = sorted(old.keys() & new.keys())
    categories = Counter()
    examples = {}
    copies = {"before": 0, "after": 0}
    for item in shared:
        title = titles.get(item, "")
        if (old[item]["source"] != new[item]["source"]
                or new[item]["source"]["title_sha256"] != hashlib.sha256(title.encode()).hexdigest()):
            raise ValueError(f"Input features differ for item {item}")
        old_text, new_text = old[item]["cover_text"], new[item]["cover_text"]
        left, right, original = normalized(old_text), normalized(new_text), normalized(title)
        copies["before"] += bool(original and left == original)
        copies["after"] += bool(original and right == original)
        if left == right:
            status = "same"
        elif not right:
            status = "became_empty"
        elif not left:
            status = "became_nonempty"
        else:
            status = "changed_text"
        categories[status] += 1
        sample = examples.setdefault(status, [])
        if len(sample) < 4:
            sample.append({"item_id": item, "title": title, "before": old_text, "after": new_text})
    return {"cohort_size": len(old_ids), "paired_valid": len(shared), "before": old_summary, "after": new_summary,
            "exact_title_matches_on_paired_ids": copies, "ocr_changes": categories,
            "after_failure_stages": Counter(row.get("stage", "input") for row in failures), "examples": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--titles", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after, args.titles), ensure_ascii=False, indent=2))

"""v3-kuairand-fuse: score fusion of the multi-task heads on KuaiRand random-exposure lists (WS8, 10.2).

    python scripts/pipeline.py v3-kuairand-fuse --run-id ws8-kr-fuse --fit-runs ws8-kr-mmoe-s2025
    python scripts/pipeline.py v3-kuairand-fuse --run-id ws8-kr-fuse-final \
        --fit-runs ws8-kr-final-s2025,ws8-kr-final-s2026,ws8-kr-final-s2027 --final --record

For each fit run (one per seed): grid-search the fusion weights on the validation lists (objective =
long_view@K + like@K - hate@K; a second "balanced" choice divides each rate by its validation base rate so
the rare like / hate signals weigh as much as long views), keep the 4-objective and 2-D Pareto fronts, and compare the chosen
fusion with click-only ranking (and the initial weights) by a paired bootstrap over user lists.
``--final`` repeats the comparison on the test dates with the validation-chosen weights (once).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mmrr.artifacts import save_json
from mmrr.v3 import contracts, paths
from mmrr.v3.config import config_hash
from mmrr.v3.feedback import fusion as FU
from mmrr.v3.feedback import kr_metrics as KM
from mmrr.v3.feedback import settings

NAME = "v3-kuairand-fuse"
HELP = "WS8 protocol C: grid-search fusion weights on validation lists, Pareto fronts, test comparison"
METRICS = ("long_view", "watch_pct", "play_s", "ndcg10_long_view", "like", "hate", "click", "satisfaction")


def add_arguments(p):
    p.add_argument("--run-id", required=True)
    p.add_argument("--fit-runs", required=True, help="comma list of v3-kuairand-fit run ids (one per seed)")
    p.add_argument("--final", action="store_true", help="evaluate the chosen weights on the test dates (once)")
    p.add_argument("--record", action="store_true")
    p.add_argument("--config", type=Path, default=settings.CONFIG_PATH)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="kuairand.KEY=VALUE")
    p.add_argument("--output-root", type=Path, help="defaults to $MMRR_OUTPUT_ROOT/v3/feedback")
    p.add_argument("--svg-dir", type=Path, default=None, help="write Pareto SVGs here (default: the run dir)")


def single(name: str) -> dict:
    return {c: (1.0 if c == name else 0.0) for c in FU.COMPONENTS}


def comparisons(frame: pd.DataFrame, rankings: dict[str, np.ndarray], k: int, min_size: int, samples: int,
                base: str = "click_only") -> dict:
    per = {name: FU.list_metrics(frame, scores, k, min_size) for name, scores in rankings.items()}
    out = {"summary": {name: FU.summary(t) for name, t in per.items()}, "vs": {}}
    for name, table in per.items():
        if name == base:
            continue
        out["vs"][f"{name}_vs_{base}"] = {
            m: KM.bootstrap_lists((table[m] - per[base][m]).dropna(), samples) for m in METRICS}
    return out


def run(args):
    cfg = settings.load(args.config, settings.parse_overrides(args.overrides))["kuairand"]
    root = args.output_root or paths.stage_dir("feedback")
    out = root / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    svg_dir = args.svg_dir or out
    k, samples = cfg["fusion_k"], cfg["bootstrap_samples"]
    min_size = 2 * k
    extra = {"init": cfg["fusion_init"], "long_view_only": single("long_view"), "watch_only": single("watch")}
    report = {"config": cfg, "config_sha256": config_hash(cfg), "k": k, "min_list_size": min_size, "runs": {}}
    for run_id in [r.strip() for r in args.fit_runs.split(",") if r.strip()]:
        fit_dir = root / run_id
        val = pd.read_parquet(fit_dir / "preds_val.parquet")
        table = FU.grid_search(val, cfg["fusion_grid"], cfg["fusion_transform"], k, min_size, extra)
        base = {c: float(val[c].mean()) for c in ("long_view", "like", "hate")}
        table["satisfaction_balanced"] = (table["long_view"] / base["long_view"] + table["like"] / base["like"]
                                          - table["hate"] / base["hate"])
        table.to_csv(out / f"grid_{run_id}.csv", index=False)
        grid_rows = table[table["name"] == ""]
        best = grid_rows.sort_values(["satisfaction", "long_view"], ascending=False).iloc[0]
        weights = {c: float(best[f"w_{c}"]) for c in FU.COMPONENTS}
        best_bal = grid_rows.sort_values(["satisfaction_balanced", "long_view"], ascending=False).iloc[0]
        weights_bal = {c: float(best_bal[f"w_{c}"]) for c in FU.COMPONENTS}
        front4 = table[FU.pareto_front(table)]
        info = {"chosen_weights": weights, "balanced_weights": weights_bal, "val_base_rates": base,
                "val_chosen": {m: float(best[m]) for m in METRICS if m in best},
                "val_init": table[table["name"] == "init"].iloc[0][list(METRICS)].astype(float).to_dict(),
                "pareto_4d_size": int(len(front4)), "grid_size": int(len(grid_rows))}
        pairs = {"long_view_vs_like": ("long_view", "like", 1, 1), "long_view_vs_hate": ("long_view", "hate", 1, -1),
                 "long_view_vs_watch": ("long_view", "watch_pct", 1, 1), "like_vs_hate": ("like", "hate", 1, -1)}
        info["pareto_2d"] = {}
        init = table[table["name"] == "init"].iloc[0]
        for name, (x, y, dx, dy) in pairs.items():
            front = FU.pareto_2d(grid_rows, x, y, dx, dy)
            info["pareto_2d"][name] = front[[f"w_{c}" for c in FU.COMPONENTS] + [x, y]].round(6).to_dict("records")
            svg = FU.svg_scatter(grid_rows, x, y, front, f"{run_id}: {x} vs {y} (val, top-{k})",
                                 {"chosen": (best[x], best[y], "#c0392b"), "init": (init[x], init[y], "#27ae60"),
                                  "balanced": (best_bal[x], best_bal[y], "#8e44ad")})
            (Path(svg_dir) / f"pareto_{run_id}_{name}.svg").write_text(svg, encoding="utf-8")
        splits = {"val": val}
        if args.final:
            splits["test"] = pd.read_parquet(fit_dir / "preds_test.parquet")
        for split, frame in splits.items():
            parts = FU.transform(frame, cfg["fusion_transform"])
            rankings = {"click_only": frame["p_click"].to_numpy(np.float64),
                        "fusion": FU.fused(parts, weights), "fusion_balanced": FU.fused(parts, weights_bal),
                        "init": FU.fused(parts, cfg["fusion_init"]),
                        "long_view_only": frame["p_long_view"].to_numpy(np.float64)}
            info[split] = comparisons(frame, rankings, k, min_size, samples)
        report["runs"][run_id] = info
        print(json.dumps({"run": run_id, "weights": weights, "val": info["val"]["summary"]["fusion"]}, indent=1))
    tag = "final" if args.final else "val"
    report = {**contracts.provenance(), **report}
    save_json(out / f"fusion_{tag}.json", report)
    if args.record:
        for run_id, info in report["runs"].items():
            for split in (["val", "test"] if args.final else ["val"]):
                s = info[split]["summary"]["fusion"]
                vs = info[split]["vs"]["fusion_vs_click_only"]
                contracts.save_run_record({
                    "run_id": f"{args.run_id}-{run_id}-{split}", "workstream": "WS8", "split": split,
                    "protocol": "C", "history_len": cfg["history_len"], "seed": json.loads(
                        (root / run_id / "run_config.json").read_text(encoding="utf-8"))["seed"],
                    "metrics": {"NDCG@10": s["ndcg10_long_view"], "HR@10": None, "Recall@400": None, "MRR": None,
                                f"long_view@{k}": s["long_view"], f"watch_pct@{k}": s["watch_pct"],
                                f"play_s@{k}": s["play_s"], f"like@{k}": s["like"], f"hate@{k}": s["hate"],
                                "satisfaction": s["satisfaction"],
                                f"long_view@{k}_diff_vs_click": vs["long_view"]["diff"],
                                f"watch_pct@{k}_diff_vs_click": vs["watch_pct"]["diff"], "p95_ms": None},
                    "config_sha256": config_hash(cfg), "artifact_dir": f"v3/feedback/{args.run_id}",
                    "frozen": split == "test", "fusion_weights": info["chosen_weights"],
                    "note": "KuaiRand fused ranking of each user's random-exposure list; NDCG@10 uses long_view."})
    print(json.dumps({"run_dir": str(out)}))
    return 0

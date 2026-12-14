"""Recompute four-task metrics. Keep item-level evidence separate from the paper-only row."""

import json
from statistics import fmean, pstdev

from common import ROOT, close, emit, read, require

KEYS = ("avg_acc", "bwt", "plasticity", "final_prior_kl")
TASKS = ["gsm8k", "mbpp", "countdown", "arc"]
MISSING = "q25_3b_jmadam_s42"


def metrics(d):
    tasks = d["tasks"]
    require(tasks == TASKS and d["steps"] == 20, d["tag"])
    m = d["matrix"]
    require(set(m) == {"base", *("after_" + t for t in tasks)}, "Missing evaluation stage")
    for row in m.values():
        require(set(row) == set(tasks), "Missing task")
        for v in row.values():
            require(0 <= v <= 1 and abs(v * 120 - round(v * 120)) < 1e-8, "Invalid accuracy")
    last = m["after_arc"]
    for task in tasks:
        items = d["per_item_final"][task]
        require(len(items) == 120 and set(items) <= {0, 1}, f"Invalid vector for {task}")
        close(fmean(items), last[task], f"{d['tag']} final {task}")
    gains, changes = [], []
    previous = m["base"]
    for i, t in enumerate(tasks):
        after = m["after_" + t]
        gains.append(after[t] - previous[t])
        if i < len(tasks) - 1:
            changes.append(last[t] - after[t])
        previous = after
    kl = d["kl_drifts"]["after_arc"]
    require(set(kl) == set(tasks[:-1]), "Final prior KL must contain exactly the first three tasks")
    out = dict(
        avg_acc=fmean(last.values()),
        bwt=fmean(changes),
        plasticity=fmean(gains),
        final_prior_kl=fmean(kl.values()),
    )
    for k, v in out.items():
        close(v, d[k], f"{d['tag']} {k}")
    return out


def aggregate(runs, method, seeds):
    tags = [f"q25_3b_{method}_s{seed}" for seed in seeds]
    return {
        k: {"mean": fmean(runs[tag][k] for tag in tags), "sd": pstdev(runs[tag][k] for tag in tags)}
        for k in KEYS
    }


def build_four(data, out, *, archive):
    runs = {}
    for f in sorted((data / "exp2_4task").glob("*.json")):
        d = read(f)
        require(f.stem == d["tag"] and d["mode"] == "exp2_4task", f.name)
        runs[d["tag"]] = dict(source="per-item + matrix", **metrics(d))
    raw_count = len(runs)
    if archive:
        require(MISSING not in runs and raw_count == 15, "Expected 15 archived four-task records")
        paper = read(ROOT / "reference/seed42_paper_only.json")
        require(paper["tag"] == MISSING, "Wrong seed-42 reference")
        runs[MISSING] = dict(source="paper only (rounded)", **{k: paper[k] for k in KEYS})
    require(
        len(runs) == 16 and MISSING in runs,
        "A fresh replay needs all 16 runs. No paper-only value is used for fresh results.",
    )
    # The matched 101/202 analysis never uses the transcribed seed.
    paired = {m: aggregate(runs, m, [101, 202]) for m in ("adamw", "jmadam")}
    summary = {m: aggregate(runs, m, [42, 101, 202]) for m in ("adamw", "jmadam")}
    result = {
        "runs": runs,
        "seeds_101_202": paired,
        "seeds_42_101_202": summary,
        "includes_paper_only_row": archive,
        "n_item_files": raw_count,
    }
    if archive:
        for method, expected in [
            ("adamw", [38.6, 12.0, -23.1, 15.3, 6.9, 2.5, 1.665]),
            ("jmadam", [65.7, 7.0, -0.2, 1.3, 16.5, 5.4, 0.038]),
        ]:
            vals = [100 * summary[method][k][field] for k in KEYS[:3] for field in ("mean", "sd")]
            close(vals, expected[:6], f"{method} Table 3", atol=0.0501)
            close(summary[method]["final_prior_kl"]["mean"], expected[6], "Table 3 KL", atol=0.000501)
    out.mkdir(parents=True, exist_ok=True)
    (out / "four_task.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    emit(out / "tables/table3_runs.csv", [dict(tag=k, **v) for k, v in sorted(runs.items())])
    rows = []
    for name, values in [("101,202", paired), ("42,101,202", summary)]:
        for method, group in values.items():
            row = dict(
                method=method,
                seeds=name,
                includes_paper_only_row=(archive and "42" in name and method == "jmadam"),
            )
            for k in KEYS:
                row[k + "_mean"] = group[k]["mean"]
                row[k + "_pop_sd"] = group[k]["sd"]
            rows.append(row)
    emit(out / "tables/table3_groups.csv", rows)
    for name, values in [("Matched seeds 101/202", paired), ("Seeds 42/101/202", summary)]:
        print(
            f"{name}: "
            + " vs ".join(f"{key} {100 * s['avg_acc']['mean']:.2f}%" for key, s in values.items())
        )
    if archive:
        print("The JM-Adam 3-seed figure includes the rounded paper-only seed 42.")
    return result

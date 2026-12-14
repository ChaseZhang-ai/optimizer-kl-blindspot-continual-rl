"""Table 1 is a qualitative resource comparison. Recompute Tables 2–5 from measurements."""

from statistics import fmean

from common import close, emit, read, require
from four_task import build_four


def tabulate(data, out, *, archive):
    target = out / "tables"
    rows = []
    for f in sorted((data / "exp1_pareto").glob("*.json")):
        d = read(f)
        require(f.stem == d["tag"] and d["mode"] == "exp1_pareto", f.name)
        row = {k: d[k] for k in ["tag", "opt", "algo", "lr", "alpha", "ewc_lambda", "seed"]}
        for t in ("mbpp", "gsm8k"):
            v = d[t + "_per_item"]
            require(len(v) == 120 and set(v) <= {0, 1}, f"Invalid vector for {f.stem}")
            after = fmean(v)
            change = after - d[t + "_before"]
            close(after, d[t + "_after"], f"{f.stem} {t}")
            close(change, d[t + "_delta"], f"{f.stem} {t} delta")
            row[t + "_pct"] = 100 * after
            row[t + "_delta_pp"] = 100 * change
        row["avg_pct"] = (row["mbpp_pct"] + row["gsm8k_pct"]) / 2
        row["kl_t1"], row["kl_t2"] = d["kl_t1"], d["kl_t2"]
        b = d.get("blindspot")
        row["sampled_qf"] = b["total_quad_forgetting"] if b else None
        if b:
            require(len(b["deciles"]) == 10, f.name)
            close(
                sum(part["quad_forgetting"] for part in b["deciles"]),
                row["sampled_qf"],
                f"{f.stem} decile sum",
                rtol=1e-5,
                atol=1e-24,
            )
        rows.append(row)
    require(len(rows) == 14, "Need all 14 Pareto conditions")
    if archive:
        close(
            next(r["avg_pct"] for r in rows if r["tag"] == "jm_adam_a1"), 73.75, "Table 2 JM-Adam mean"
        )
    emit(target / "table2_pareto.csv", rows)
    build_four(data, out, archive=archive)

    sims = read(out / "controlled_t5_and_theory.json")["multitask_t5"]
    require(len(sims) == 10, "Missing controlled conditions")
    emit(target / "table4_t5.csv", [dict(method=k, **v) for k, v in sims.items()])
    probe = read(data / "pilot_r01/mechanistic_probe.json")
    rows = []
    for component, steps in probe["matched_norm_steps"].items():
        c = probe["components"][component]
        rows.append(
            dict(
                component=component,
                active_tokens=c["active_tokens"],
                grad_norm=c["grad_norm"],
                forgetting_dot=c["forgetting_dot"],
                delta_nll=steps["0.3"]["delta_nll"],
                kl=steps["0.3"]["probe_kl"],
            )
        )
    require(len(rows) == 4, "Missing matched-norm conditions")
    emit(target / "table5_probe.csv", rows)
    for group in ("pilot_r01", "pilot_r02"):
        rows = []
        for f in sorted((data / group).glob("cond_*.json")):
            d = read(f)
            for step in d["history"]:
                rows.append(dict(condition=d["condition"], **step))
        emit(target / (group + ".csv"), rows)

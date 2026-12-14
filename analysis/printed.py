"""Compare numeric cells with the archived LaTeX tables, including their printed precision."""

import csv
import re

from common import ROOT, require


def records(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8") as src:
        return list(csv.DictReader(src))


def printed(label, offset):
    (tex,) = (ROOT / "paper").glob("*.tex")
    text = tex.read_text(encoding="utf-8").split(r"\label{tab:" + label + "}", 1)[1]
    body = text.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    for line in body.splitlines():
        if "&" in line:
            values = " & ".join(line.split("&")[offset:]).replace("$-$", "-")
            values = re.sub(r"\\times\s*10\^\{(-?\d+)\}", r"e\1", values)
            yield re.findall(r"[+-]?\d+\.\d+(?:e-?\d+)?", values)


def compare(label, skip, computed):
    count = 0
    for (tag, row), printed_row in zip(computed, printed(label, skip), strict=True):
        for x, token in zip(row, printed_row, strict=True):
            number, _, exponent = token.partition("e")
            places = len(number.split(".")[1])
            tolerance = 0.500001 * 10 ** (int(exponent or 0) - places)
            require(
                abs(float(x) - float(token)) <= tolerance,
                f"{label} {tag}: computed {x}, printed {token}",
            )
            count += 1
    require(count > 0, label + " missing")
    return count


def check_tables(folder):
    pareto = {r["tag"]: r for r in records(folder, "table2_pareto")}
    rows = []
    for tag in (
        "adamw_lr5e-6",
        "adamw_lr1e-5",
        "adamw_lr2e-5",
        "adamw_lr4e-5",
        "ewc_lam100",
        "ewc_lam1000",
        "sgd_m",
        "jm_adam_a1",
        "jm_adam_a5",
        "jm_adam_a20",
        "adamw_kl",
        "jm_adam_kl",
        "adamw_restem",
        "jm_adam_restem",
    ):
        r = pareto[tag]
        rows.append(
            (
                tag,
                [
                    r[k]
                    for k in (
                        "mbpp_pct",
                        "mbpp_delta_pp",
                        "gsm8k_pct",
                        "gsm8k_delta_pp",
                        "avg_pct",
                        "kl_t1",
                        "kl_t2",
                        "sampled_qf",
                    )
                    if r[k]
                ],
            )
        )
    total = compare("exp1", 3, rows)
    rows = []
    for r in records(folder, "table3_groups"):
        if r["seeds"] != "42,101,202":
            continue
        cells = [
            100 * float(r[k + suffix])
            for k in ("avg_acc", "bwt", "plasticity")
            for suffix in ("_mean", "_pop_sd")
        ]
        rows.append((r["method"], cells + [r["final_prior_kl_mean"]]))
    runs = {r["tag"]: r for r in records(folder, "table3_runs")}
    for tag in (
        "q25_3b_adamw_s42",
        "q25_3b_ewc_s42",
        "q25_3b_adamw_lowlr_s42",
        "q25_3b_jmadam_s42",
        "q25_3b_adamw_kl_s42",
        "q25_3b_jmadam_sum_s42",
        "q3_4b_adamw_s42",
        "q3_4b_jmadam_s42",
        "q25_1.5b_adamw_s42",
        "q25_1.5b_jmadam_s42",
        "q25_7b_adamw_s42",
        "q25_7b_jmadam_s42",
    ):
        r = runs[tag]
        rows.append(
            (tag, [100 * float(r[k]) for k in ("avg_acc", "bwt", "plasticity")] + [r["final_prior_kl"]])
        )
    total += compare("exp2_4task", 4, rows)
    rows = []
    for r in records(folder, "table4_t5"):
        cells = [
            100 * float(r[k + suffix]) for k in ("acc", "bwt", "plast") for suffix in ("_mean", "_std")
        ]
        if r["method"] != "sgd_m":
            cells.append(r["d10_qf_mean"])
        rows.append((r["method"], cells))
    total += compare("t5", 1, rows)
    total += compare(
        "probe",
        2,
        [
            (r["component"], [r[k] for k in ("grad_norm", "forgetting_dot", "delta_nll", "kl")])
            for r in records(folder, "table5_probe")
        ],
    )
    print(
        f"Matched {total} numeric entries across Tables 2–5, including the explicitly marked paper-only row."
    )

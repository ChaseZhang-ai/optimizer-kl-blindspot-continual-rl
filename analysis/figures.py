#!/usr/bin/env python3
"""Generate five figures, with provenance labels on the four-task comparison."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("JM_INPUT", ROOT / "data"))
BUILD = Path(os.environ.get("JM_OUTPUT", ROOT / "build"))
FIG_DIR = BUILD / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

exp1_stats = json.loads((BUILD / "exp1_and_theory_stats.json").read_text())
t5_data = json.loads((BUILD / "controlled_t5_and_theory.json").read_text())
four = json.loads((BUILD / "four_task.json").read_text())


# -------------------------------------------------------------------------
# Figure 1: Theory & LLM Blindspot Verification (3 panels)
# -------------------------------------------------------------------------
def make_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), constrained_layout=True)

    # Panel (a): Theorem 2 exact suppression factor 1/(1 + alpha * kappa)
    ax = axes[0]
    kappas = np.array(t5_data["theory"]["kappas"])
    colors = {"a1.0": "#1f77b4", "a5.0": "#2ca02c", "a20.0": "#d62728"}
    labels = {
        "a1.0": r"JM-Adam ($\alpha=1$)",
        "a5.0": r"JM-Adam ($\alpha=5$)",
        "a20.0": r"JM-Adam ($\alpha=20$)",
    }
    ax.axhline(1.0, color="#555555", linestyle=":", linewidth=1.3, label="AdamW (baseline = 1)")
    for k, col in colors.items():
        ax.loglog(
            kappas, t5_data["theory"]["suppression"][k], color=col, linewidth=2.0, label=labels[k]
        )
    ax.set_xlabel(r"Blindspot Ratio $\kappa_i = f_{<t,i} / f_{t,i}$")
    ax.set_ylabel(r"Relative Quadratic Forgetting")
    ax.set_title(r"(a) Theorem 2: Selective Suppression")
    ax.set_ylim(1e-7, 2.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    # Panel (b): Real Qwen2.5-3B total sampled QF (log bar chart)
    ax = axes[1]
    tags = ["adamw_lr2e-5", "ewc_lam100", "ewc_lam1000", "jm_adam_a1", "jm_adam_a5", "jm_adam_a20"]
    xlabels = [
        "AdamW\n(2e-5)",
        "EWC\n($\\lambda$=100)",
        "EWC\n($\\lambda$=1000)",
        "JM\n($\\alpha$=1)",
        "JM\n($\\alpha$=5)",
        "JM\n($\\alpha$=20)",
    ]
    vals = [
        json.loads((DATA / "exp1_pareto" / (t + ".json")).read_text())["blindspot"][
            "total_quad_forgetting"
        ]
        for t in tags
    ]
    bar_colors = ["#d62728", "#ff7f0e", "#ff7f0e", "#1f77b4", "#2ca02c", "#006400"]
    ax.bar(range(len(tags)), vals, color=bar_colors, edgecolor="black", linewidth=0.6, width=0.65)
    ax.set_yscale("log")
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels(xlabels, fontsize=7.8)
    ax.set_ylabel(r"Sampled Quad. Forgetting $\mathrm{QF}_{T_1}$")
    ax.set_title("(b) Qwen2.5-3B: Prior-Task Quad. Drift")
    ax.set_ylim(5e-14, 4e-11)
    # Annotate reduction factors vs AdamW
    base_v = vals[0]
    for i, v in enumerate(vals):
        if i >= 3:
            fac = base_v / v
            ax.text(
                i,
                v * 1.35,
                f"{fac:.1f}$\\times$\nlower",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
        elif i in (1, 2):
            ax.text(i, v * 1.25, "stuck", ha="center", va="bottom", fontsize=7.2, color="#b35900")

    # Panel (c): Theorem 3 EWC-under-AdamW instability gain
    ax = axes[2]
    ewc_th = t5_data["theory"]["ewc_instability"]
    ax.axhline(
        2.0, color="#d62728", linestyle="--", linewidth=1.4, label=r"Instability threshold ($=2$)"
    )
    for lam, col in [(10, "#9467bd"), (100, "#ff7f0e"), (1000, "#d62728")]:
        ax.loglog(
            kappas,
            ewc_th[f"lam{lam}_gain"],
            color=col,
            linewidth=1.9,
            label=rf"EWC-AdamW ($\lambda={lam}$)",
        )
    ax.fill_between(kappas, 2.0, 1e3, color="#d62728", alpha=0.07)
    ax.text(2.5e3, 12.0, "Oscillatory\nDivergence Regime", color="#a00000", fontsize=8, ha="center")
    ax.set_xlabel(r"Blindspot Ratio $\kappa_i = f_{<t,i} / f_{t,i}$")
    ax.set_ylabel(r"EWC Pull-Back Gain $\eta \lambda f_{<t}/(\sqrt{f_t}+\varepsilon)$")
    ax.set_title(r"(c) Theorem 3: EWC-AdamW Instability")
    ax.set_ylim(1e-4, 5e2)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

    fig.savefig(FIG_DIR / "fig1_theory_and_blindspot.pdf", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------------
# Figure 2: Formal Exp 1 Pareto Frontier & Paired Bootstrap CIs (2 panels)
# -------------------------------------------------------------------------
def make_fig2():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)
    runs = exp1_stats["exp1"]["runs"]

    # Panel (a): GSM8K vs MBPP Pareto scatter
    ax = axes[0]
    # AdamW LR trajectory
    lr_tags = ["adamw_lr5e-6", "adamw_lr1e-5", "adamw_lr2e-5"]
    xs = [runs[t]["mbpp"] * 100 for t in lr_tags]
    ys = [runs[t]["gsm8k"] * 100 for t in lr_tags]
    ax.plot(xs, ys, color="#d62728", linestyle="--", linewidth=1.3, alpha=0.7, zorder=2)

    pts = [
        ("adamw_lr5e-6", "AdamW (5e-6)", "#d62728", "o", (-4, 6)),
        ("adamw_lr1e-5", "AdamW (1e-5)", "#d62728", "o", (-6, -13)),
        ("adamw_lr2e-5", "AdamW (2e-5)", "#d62728", "o", (-10, -13)),
        ("ewc_lam100", "EWC ($\\lambda$=100)", "#ff7f0e", "s", (-45, -10)),
        ("ewc_lam1000", "EWC ($\\lambda$=1000)", "#ff7f0e", "s", (-45, -12)),
        ("adamw_kl", "AdamW+KL", "#9467bd", "D", (-38, 6)),
        ("sgd_m", "SGD-m", "#8c564b", "^", (5, -10)),
        ("jm_adam_a1", "JM-Adam ($\\alpha$=1)", "#1f77b4", "*", (-68, 7)),
        ("jm_adam_a5", "JM-Adam ($\\alpha$=5)", "#2ca02c", "P", (-52, 6)),
        ("jm_adam_a20", "JM-Adam ($\\alpha$=20)", "#006400", "P", (5, -10)),
    ]
    for tag, lbl, col, mk, offset in pts:
        x = runs[tag]["mbpp"] * 100
        y = runs[tag]["gsm8k"] * 100
        ms = 11 if mk == "*" else 7
        ax.scatter([x], [y], color=col, marker=mk, s=ms**2, edgecolor="black", linewidth=0.6, zorder=5)
        ax.annotate(
            lbl,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if "JM-Adam ($\\alpha$=1)" in lbl else "normal",
            color=col,
        )

    ax.axvline(65.0, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axhline(80.8, color="gray", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.text(65.2, 41.5, "Init MBPP\n(65.0%)", fontsize=7.2, color="gray")
    ax.text(60.5, 81.5, "Init GSM8K (80.8%)", fontsize=7.2, color="gray")
    ax.set_xlabel("Task 2 Accuracy: MBPP (%)")
    ax.set_ylabel("Task 1 Retention: GSM8K (%)")
    ax.set_title("(a) Qwen2.5-3B Stability–Plasticity Frontier")
    ax.set_xlim(60.0, 75.5)
    ax.set_ylim(39.0, 86.0)

    # Panel (b): Paired Bootstrap 95% CIs for JM-Adam (alpha=1) vs Baselines
    ax = axes[1]
    comps = exp1_stats["exp1"]["paired_comparisons"]
    keys = [
        ("jm_adam_a1_vs_adamw_lr2e-5", "vs. AdamW (2e-5)"),
        ("jm_adam_a1_vs_ewc_lam1000", "vs. EWC ($\\lambda$=1000)"),
        ("jm_adam_a1_vs_ewc_lam100", "vs. EWC ($\\lambda$=100)"),
        ("jm_adam_a1_vs_adamw_lr1e-5", "vs. AdamW (1e-5)"),
    ]
    y_pos = np.arange(len(keys))
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    for i, (k, lbl) in enumerate(keys):
        c_gsm = comps[k]["gsm8k"]
        c_avg = comps[k]["avg"]
        # GSM8K
        d_g = c_gsm["diff"] * 100
        lo_g, hi_g = c_gsm["ci95"][0] * 100, c_gsm["ci95"][1] * 100
        ax.errorbar(
            d_g,
            i + 0.14,
            xerr=[[d_g - lo_g], [hi_g - d_g]],
            fmt="o",
            color="#1f77b4",
            capsize=3.5,
            linewidth=1.8,
            markersize=5.5,
            label="GSM8K Retention" if i == 0 else "",
        )
        # Combined Avg
        d_a = c_avg["diff"] * 100
        lo_a, hi_a = c_avg["ci95"][0] * 100, c_avg["ci95"][1] * 100
        ax.errorbar(
            d_a,
            i - 0.14,
            xerr=[[d_a - lo_a], [hi_a - d_a]],
            fmt="s",
            color="#2ca02c",
            capsize=3.5,
            linewidth=1.8,
            markersize=5.5,
            label="Combined Avg Acc" if i == 0 else "",
        )
        p_str = (
            f"p={c_avg['mcnemar_p']:.1e}"
            if c_avg["mcnemar_p"] < 1e-3
            else f"p={c_avg['mcnemar_p']:.3f}"
        )
        ax.text(max(hi_g, hi_a) + 1.0, i, p_str, va="center", fontsize=7.6, color="#333333")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([k[1] for k in keys])
    ax.invert_yaxis()
    ax.set_xlabel(r"Paired Accuracy Gain of JM-Adam ($\alpha=1$) (pp, 95% CI)")
    ax.set_title("(b) Paired Bootstrap Gains & McNemar Tests")
    ax.set_xlim(-8, 52)
    ax.legend(frameon=True, facecolor="white", loc="lower right")

    fig.savefig(FIG_DIR / "fig2_pareto_exp1.pdf", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------------
# Figure 3: Round 02 Online Trajectory (30 steps GSM8K -> MBPP)
# -------------------------------------------------------------------------
def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), constrained_layout=True)
    r02 = DATA / "pilot_r02"
    series = [
        ("cond_adamw.json", "AdamW", "#d62728", "o", "-"),
        ("cond_jm_adam.json", "JM-Adam ($\\alpha$=5)", "#1f77b4", "s", "-"),
        ("cond_sgd_m.json", "SGD-Momentum", "#2ca02c", "^", "--"),
        ("cond_dg_centered.json", "DG-Centered (neg. ctrl)", "#7f7f7f", "x", ":"),
    ]
    for fname, lbl, col, mk, ls in series:
        d = json.load(open(r02 / fname))
        steps = [h["step"] for h in d["history"]]
        gsm = [h["gsm8k_acc"] * 100 for h in d["history"]]
        kl1 = [h["gsm_kl"] for h in d["history"]]
        axes[0].plot(
            steps, gsm, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=lbl
        )
        axes[1].plot(
            steps, kl1, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6, label=lbl
        )

    axes[0].set_xlabel("Task 2 (MBPP) Online GRPO Step")
    axes[0].set_ylabel("Task 1 (GSM8K) Accuracy (%)")
    axes[0].set_title("(a) Online Task 1 Retention Trajectory")
    axes[0].set_xticks([0, 10, 20, 30])
    axes[0].set_ylim(10, 88)
    axes[0].legend(frameon=True, facecolor="white", loc="lower left")

    axes[1].set_xlabel("Task 2 (MBPP) Online GRPO Step")
    axes[1].set_ylabel(r"Task 1 Probe KL Drift $D_{\mathrm{KL}}^{(T_1)}$")
    axes[1].set_title("(b) Online Prior-Task KL Drift")
    axes[1].set_xticks([0, 10, 20, 30])
    axes[1].legend(frameon=True, facecolor="white", loc="upper left")

    fig.savefig(FIG_DIR / "fig3_dynamics_r02.pdf", bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------------------
# Figure 5: Controlled T=5 Multi-Task Continual Self-Training (10 Seeds)
# -------------------------------------------------------------------------
def make_fig5():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), constrained_layout=True)
    m = t5_data["multitask_t5"]

    order = [
        ("adamw", "AdamW", "#d62728"),
        ("adamw_lowlr", "AdamW\n(0.3x LR)", "#e377c2"),
        ("ewc_lam10", "EWC\n($\\lambda$=10)", "#ffbb78"),
        ("ewc_lam100", "EWC\n($\\lambda$=100)", "#ff7f0e"),
        ("ewc_lam1000", "EWC\n($\\lambda$=1000)", "#d95f02"),
        ("jm_max_a1", "JM-max\n($\\alpha$=1)", "#6baed6"),
        ("jm_max_a5", "JM-max\n($\\alpha$=5)", "#2171b5"),
        ("jm_max_a20", "JM-max\n($\\alpha$=20)", "#084594"),
        ("jm_sum_a5", "JM-sum\n($\\alpha$=5)", "#2ca02c"),
    ]
    x = np.arange(len(order))
    accs = [m[k]["acc_mean"] * 100 for k, _, _ in order]
    acc_stds = [m[k]["acc_std"] * 100 for k, _, _ in order]
    bwts = [-m[k]["bwt_mean"] * 100 for k, _, _ in order]  # positive = forgetting
    bwt_stds = [m[k]["bwt_std"] * 100 for k, _, _ in order]
    cols = [c for _, _, c in order]

    # Panel (a): Final 5-Task Average Accuracy
    ax = axes[0]
    ax.bar(x, accs, yerr=acc_stds, color=cols, edgecolor="black", linewidth=0.5, capsize=3, width=0.68)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.3)
    ax.set_ylabel("5-Task Final Avg Accuracy (%)")
    ax.set_title("(a) T=5 Continual Self-Training Accuracy (10 Seeds)")
    ax.set_ylim(28, 54)

    # Panel (b): Backward Forgetting (-BWT, lower is better)
    ax = axes[1]
    ax.bar(x, bwts, yerr=bwt_stds, color=cols, edgecolor="black", linewidth=0.5, capsize=3, width=0.68)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.3)
    ax.set_ylabel("Backward Forgetting $-\\mathrm{BWT}$ (pp, $\\downarrow$)")
    ax.set_title("(b) T=5 Backward Forgetting (10 Seeds)")
    ax.set_ylim(-1.0, 12.5)

    fig.savefig(FIG_DIR / "fig5_multitask_t5.pdf", bbox_inches="tight")
    plt.close(fig)


from four_plot import render


def make_fig4():
    render(four, FIG_DIR / "fig4_llm_4task.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all 5 PDF figures in", FIG_DIR)

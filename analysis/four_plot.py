"""Rebuild the three panels of v03 Figure 4 and mark every use of a printed value."""

import matplotlib.pyplot as plt
import numpy as np


def render(result, path):
    runs = result["runs"]
    groups = result["seeds_42_101_202"]
    mark = result["includes_paper_only_row"]
    fig, axes = plt.subplots(1, 3, figsize=(12.9, 4.4))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.87, bottom=0.26, wspace=0.33)
    red, blue = "#BD493C", "#1E6091"
    ax = axes[0]
    for j, (key, label, col) in enumerate([("adamw", "AdamW", red), ("jmadam", "JM-Adam", blue)]):
        fields = ("avg_acc", "plasticity", "bwt")
        means = [groups[key][k]["mean"] * (-100 if k == "bwt" else 100) for k in fields]
        errs = [groups[key][k]["sd"] * 100 for k in fields]
        ax.bar(
            np.arange(3) + (j - 0.5) * 0.36,
            means,
            width=0.36,
            yerr=errs,
            capsize=3,
            color=col,
            label=label + (" *" if mark and j else ""),
            zorder=3,
        )
    ax.set_xticks(range(3), ["Accuracy\n(%)", "Plasticity\n(pp)", "Forgetting\n−BWT (pp)"])
    ax.set_title("(a) Qwen2.5-3B, three seeds", pad=12)
    ax.legend(loc="upper right", frameon=False)
    ax.set_ylim(min(-5, ax.get_ylim()[0]), max(80, ax.get_ylim()[1]))
    ax.axhline(0, color=".3", linewidth=0.7)
    methods = [
        ("adamw", "AdamW\n2e−5", red),
        ("ewc", "EWC\nλ = 100", "#DA9222"),
        ("adamw_lowlr", "AdamW\n5e−6", "#DC897C"),
        ("jmadam", "JM-max\nα = 1", blue),
        ("adamw_kl", "AdamW\n+ KL", "#825C91"),
        ("jmadam_sum", "JM-sum\nα = 1", "#087F72"),
    ]
    for j, field, title, ylabel in [
        (1, "avg_acc", "(b) Six methods, seed 42", "Final four-task accuracy (%)"),
        (2, "final_prior_kl", "(c) Drift at seed 42", "Final mean prior-task KL"),
    ]:
        ax = axes[j]
        pairs = [(runs[f"q25_3b_{key}_s42"][field], key, label, color) for key, label, color in methods]
        if j == 2:
            pairs.sort(reverse=True)
        labels = []
        for i, (value, key, label, color) in enumerate(pairs):
            y = value * 100 if j == 1 else value
            starred = mark and key == "jmadam"
            ax.bar(i, y, width=0.75, color=color, edgecolor=color, zorder=3)
            ax.annotate(
                (f"{y:.1f}" if j == 1 else f"{y:.3f}") + ("*" if starred else ""),
                xy=(i, y),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
            labels.append(label)
        ax.set_xticks(range(6), labels, fontsize=7.2)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=12)
        if j == 1:
            ax.set_ylim(0, max(80, max(p[0] for p in pairs) * 115))
        else:
            ax.set_yscale("log")
            ax.set_ylim(
                min(0.001, min(p[0] for p in pairs) * 0.6), max(4, max(p[0] for p in pairs) * 2)
            )
    note = "Error bars show population SD across seeds 42, 101 and 202."
    if mark:
        note += "   * JM-max uses the rounded seed-42 row from Table 3. Its per-item records are unavailable."
    fig.text(0.06, 0.047, note, fontsize=9, color="#333B47")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

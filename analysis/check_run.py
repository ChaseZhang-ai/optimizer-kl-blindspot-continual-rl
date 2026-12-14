"""Compute metrics from one new four-task JSON without pooling it with archived runs."""

import argparse
from pathlib import Path

from common import ROOT, read
from four_task import MISSING, metrics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("file", type=Path)
args = parser.parse_args()
record = read(args.file)
values = metrics(record)
print(f"{record['tag']} (independent run)")
paper = read(ROOT / "reference/seed42_paper_only.json") if record["tag"] == MISSING else None
for key, value in values.items():
    factor = 1 if key == "final_prior_kl" else 100
    suffix = " nats" if factor == 1 else (" %" if key == "avg_acc" else " pp")
    comparison = f"   printed {paper[key] * factor:.3f}{suffix}" if paper else ""
    print(f"{key:17s} {factor * value:.3f}{suffix}{comparison}")

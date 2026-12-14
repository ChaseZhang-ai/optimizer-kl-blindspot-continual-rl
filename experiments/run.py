"""Command catalogue. Print by default. Execution requires an explicit --execute."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/runs.json"


def catalogue():
    runs = json.loads(CONFIG.read_text())
    for tag, row in runs.items():
        if not (ROOT / "experiments" / row["script"]).is_file():
            raise ValueError(f"Missing script for {tag}")
        if not (ROOT / row["output"]).resolve().is_relative_to(ROOT / "build/fresh"):
            raise ValueError(f"Invalid output for {tag}")
    return runs


def command(row):
    cmd = [sys.executable, "-B", "experiments/" + row["script"]]
    for key, value in row["args"].items():
        cmd.extend(["--" + key, str(value)])
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", nargs="?", help="One configuration name, or all")
    p.add_argument("--list", action="store_true", help="List IDs in execution order")
    p.add_argument("--execute", action="store_true", help="Run on the first visible CUDA device")
    args = p.parse_args()
    runs = catalogue()
    if args.list or not args.tag:
        print(*runs, sep="\n")
        return
    if args.tag != "all" and args.tag not in runs:
        p.error("Unknown tag. Use --list.")
    env = os.environ.copy()
    for var, directory in {
        "HF_HOME": "hf",
        "TORCH_HOME": "torch",
        "XDG_CACHE_HOME": "cache",
        "CUDA_CACHE_PATH": "cuda",
        "TRITON_CACHE_DIR": "triton",
    }.items():
        env.setdefault(var, str(ROOT / "build" / directory))
    env.update(TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    for tag in runs if args.tag == "all" else [args.tag]:
        row = runs[tag]
        cmd = command(row)
        print(f"[{tag}] {shlex.join(cmd)}", flush=True)
        if not args.execute:
            continue
        for relpath in row.get("requires", []):
            if not (ROOT / relpath).is_file():
                raise SystemExit(f"Missing {relpath}. Execute pilot_r02_task1 first.")
        output = ROOT / row["output"]
        if output.exists():
            raise SystemExit(f"Existing output {output}. Save it before a new run.")
        output.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)
        result = json.loads(output.read_text())
        if "tag" in result and tag != result["tag"]:
            raise RuntimeError(f"Unexpected tag in {output}")
        if "history" in result and result["history"][-1]["step"] != row["args"]["steps"]:
            raise RuntimeError(f"Incomplete run: {tag}")


if __name__ == "__main__":
    main()

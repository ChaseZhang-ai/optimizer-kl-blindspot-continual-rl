"""Integrity, numeric comparisons, and CSV output. Requires only Python 3.11+."""

import csv
import json
import math
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b, context, *, atol=1e-12, rtol=1e-9):
    if isinstance(b, dict):
        require(isinstance(a, dict) and a.keys() == b.keys(), f"{context} has unexpected keys")
        for k in b:
            close(a[k], b[k], f"{context}.{k}", atol=atol, rtol=rtol)
    elif isinstance(b, list):
        require(isinstance(a, list) and len(a) == len(b), f"{context} length mismatch")
        for i, v in enumerate(b):
            close(a[i], v, f"{context}[{i}]", atol=atol, rtol=rtol)
    elif isinstance(b, (float, int)):
        require(
            math.isfinite(a) and math.isclose(a, b, rel_tol=rtol, abs_tol=atol),
            f"{context} expected {b}, got {a}",
        )
    else:
        require(a == b, f"{context} expected {b}, got {a}")


def integrity():
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        path = ROOT / filename
        require(path.resolve().is_relative_to(ROOT) and filename not in seen, filename)
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Checksum mismatch for {filename}")
        seen.add(filename)
    expected = {
        f.relative_to(ROOT).as_posix()
        for name in ("paper", "data", "reference")
        for f in (ROOT / name).rglob("*")
        if f.is_file()
    }
    require(expected == seen, f"Untracked or missing inputs: {expected ^ seen}")
    print(f"Verified {len(seen)} manuscript, measurement and reference files.")


def emit(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path.name}: {len(rows)} rows")

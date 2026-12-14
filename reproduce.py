"""Rebuild the public artifact. Outputs stay in build/ and never replace the paper."""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
from common import ROOT, close, integrity, read, require
from printed import check_tables
from tables import tabulate


def supports_replay_kernel(cpuinfo):
    """Require AVX2 and FMA on every visible logical CPU before overriding OpenBLAS."""
    flags = [
        set(line.partition(":")[2].split())
        for line in cpuinfo.splitlines()
        if line.partition(":")[0].strip() == "flags"
    ]
    return bool(flags) and all({"avx", "avx2", "fma"} <= f for f in flags)


def simulation_env(env):
    # Tiny GEMM differences can change the sampled trajectory of EWC at seed index 5.
    # Select the reference kernel before the new interpreter imports NumPy.
    if sys.platform == "linux" and platform.machine() in ("x86_64", "amd64"):
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text()
        except OSError:
            cpuinfo = ""
        if supports_replay_kernel(cpuinfo):
            print(
                "T=5 replay: OpenBLAS Haswell, single thread, NumPy SIMD up to x86-64-v3.",
                flush=True,
            )
            return dict(
                env,
                OPENBLAS_CORETYPE="Haswell",
                NPY_DISABLE_CPU_FEATURES="X86_V4,AVX512_ICL,AVX512_SPR",
            )
    print("T=5 uses native BLAS. Results may differ. See docs/evidence.md.", flush=True)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify archived files without dependencies"
    )
    parser.add_argument(
        "--fresh", action="store_true", help="Use a complete new GPU sweep in build/fresh"
    )
    args = parser.parse_args()
    if args.check and args.fresh:
        parser.error("Choose either --check or --fresh")
    integrity()
    if args.check:
        return
    data = ROOT / ("build/fresh" if args.fresh else "data")
    out = ROOT / ("build/reanalysis" if args.fresh else "build")
    require(data.is_dir(), "Missing input directory. See docs/experiments.md")
    out.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        JM_INPUT=str(data),
        JM_OUTPUT=str(out),
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLCONFIGDIR=str(out / "mpl"),
        XDG_CACHE_HOME=str(out / "cache"),
    )

    def run(name, child_env=env):
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "analysis" / name)],
            cwd=ROOT,
            env=child_env,
            check=True,
        )

    run("paired.py")
    run("simulation.py", simulation_env(env))
    if not args.fresh:
        for name in ("exp1_and_theory_stats.json", "controlled_t5_and_theory.json"):
            close(read(out / name), read(ROOT / "reference" / name), name, atol=1e-15, rtol=1e-8)
    tabulate(data, out, archive=not args.fresh)
    if not args.fresh:
        check_tables(out / "tables")
    run("figures.py")
    names = {p.name for p in (ROOT / "paper/figures").glob("*.pdf")}
    require(len(names) == 5, "Incomplete figure archive")
    for name in sorted(names):
        payload = (out / "figures" / name).read_bytes()
        require(payload.startswith(b"%PDF-") and len(payload) > 2000, name)
    if args.fresh:
        print("Fresh inputs analysed independently. No agreement with archived scores is assumed.")
    else:
        print(
            "CPU replay passed. This checks archived evidence and does not retrain language models."
        )
    print("Output:", out)


if __name__ == "__main__":
    main()

"""Linux-only MBPP grading. Use only in a disposable VM with no secrets.

Never run generated code in the training interpreter. The worker sees a minimal
read-only system Python, no environment or host working tree, and no network.
The CPU artifact replay never calls this module.
"""

import shutil
import subprocess
from pathlib import Path


def _worker(program):
    bwrap = shutil.which("bwrap")
    if not bwrap or not Path("/usr/bin/prlimit").is_file():
        raise RuntimeError("MBPP needs Bubblewrap and util-linux. See docs/experiments.md.")
    args = [
        bwrap,
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/bin",
        "--setenv",
        "LANG",
        "C.UTF-8",
    ]
    for path in ("/usr/bin", "/usr/lib", "/lib", "/lib64"):
        if Path(path).exists():
            args += ["--ro-bind", path, path]
    args += [
        "--chdir",
        "/",
        "--",
        "/usr/bin/prlimit",
        "--as=536870912",
        "--cpu=2",
        "--fsize=0",
        "--nofile=32",
        "--nproc=32",
        "--",
        "/usr/bin/python3",
        "-I",
        "-B",
        "-S",
        "-",
    ]
    try:
        result = subprocess.run(
            args,
            input=program.encode("utf-8"),
            timeout=1.5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def preflight():
    if not _worker("assert 2 + 2 == 4\n") or _worker("assert False\n"):
        raise RuntimeError("Isolated MBPP smoke test failed. Refusing to grade without isolation.")


def grade(program):
    return float(_worker(program))


if __name__ == "__main__":
    preflight()
    print("Isolated pass/fail smoke test passed.")

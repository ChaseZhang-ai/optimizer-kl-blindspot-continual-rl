"""Optional Poppler check of the archived and regenerated plots."""

import hashlib
import subprocess

from common import ROOT, require


def digest(path):
    ppm = subprocess.check_output(["pdftoppm", "-scale-to", "1100", "-singlefile", str(path)])
    return hashlib.sha256(ppm).digest()


def main():
    redraws = {"fig1_theory_and_blindspot.pdf", "fig4_llm_4task.pdf"}
    for f in sorted((ROOT / "paper/figures").glob("*.pdf")):
        new = ROOT / "build/figures" / f.name
        require(new.is_file(), f"Run reproduce.py first. Missing {f.name}.")
        if f.name in redraws:
            digest(new)  # Check that Poppler decodes the new plot.
            print(f"{f.name}: redrawn, see docs/evidence.md")
            continue
        require(digest(f) == digest(new), f"Different render for {f.name}. Check fonts and versions.")
        print(f"{f.name}: identical 1100-pixel render")


if __name__ == "__main__":
    main()

# Joint-Metric Adam for continual self-improvement

[**Read the v03 paper**](paper/optimizer-kl-blindspot-continual-rl-v03.pdf) · [CPU reproduction](#cpu-reproduction) · [Results](#results) · [Figures](#figures) · [Training](docs/experiments.md) · [Evidence guide](docs/evidence.md) · [Citation](#citation)

**An update that barely changes today’s predictions can disrupt earlier tasks.** JM-Adam keeps one extra second-moment buffer to protect parameters that mattered on earlier tasks. On Qwen2.5-3B, the max variant raised final four-task accuracy from **38.6% to 65.7%** without replaying earlier examples.

<picture>
  <source media="(max-width: 740px)" srcset="docs/highlights/overview-mobile.svg">
  <img width="100%" src="docs/highlights/overview.svg" alt="Qwen2.5-3B, AdamW versus JM-Adam max. Three paper seeds 38.6% versus 65.7%. Two fully recorded seeds 36.25% versus 64.69%.">
</picture>

> **Evidence coverage**
>
> The four-task archive contains **15 of 16** run files. The Qwen2.5-3B JM-Adam max run at seed 42 survives here only as [rounded Table 3 values](reference/seed42_paper_only.json). The replay separates the two fully recorded matched seeds from the three-seed paper summary. [How to rerun the missing configuration](docs/experiments.md#the-missing-run)

## Results

The four-task sequence is GSM8K → MBPP → Countdown → ARC-Challenge. Final accuracy averages the four task scores after the last update. Backward transfer (BWT) measures how the earlier tasks changed after later training.

| Qwen2.5-3B comparison | AdamW accuracy | JM-Adam max accuracy | AdamW BWT | JM-Adam max BWT |
|---|---:|---:|---:|---:|
| Matched seeds 101 and 202, recorded outcomes only | 36.25% | **64.69%** | −26.39 pp | +0.69 pp |
| Paper seeds 42, 101 and 202, including the rounded JM-Adam value | 38.6% | **65.7%** | −23.1 pp | −0.2 pp |

The two-seed comparison is a subset of the paper's experiments. On Qwen2.5-7B at seed 42 the ordering reverses, with 74.2% for AdamW and 49.0% for JM-Adam. The paper reports instability during the first task in the latter run. See the [measured outcomes](data/exp2_4task/) for the scope of each comparison.

[![Three-seed Qwen2.5-3B accuracy favored JM-Adam max. On Qwen2.5-7B at seed 42, AdamW led 74.2% to 49.0%.](docs/highlights/comparison.svg)](paper/optimizer-kl-blindspot-continual-rl-v03.pdf)

## How it works

The [optimizer](experiments/jm_adam.py) divides the bias-corrected first moment by `sqrt(v_current + alpha * v_prior) + eps`. At task boundaries the previous buffer is merged with the current one using a coordinatewise maximum or a sum. The [training engine](experiments/continual_rlvr_engine.py) contains the baseline, KL, EWC, and ReST-EM paths. The [controlled experiment](analysis/simulation.py) needs only NumPy.

## CPU reproduction

For the strict numerical check, use x86-64 Linux with AVX2 and FMA, Python 3.14 and the locked PyPI wheels. Once dependencies are installed, the entire CPU path runs offline without a GPU, model weights, or benchmark downloads. See [CPU sensitivity](docs/evidence.md#cpu-sensitivity) for other processors.

```bash
git clone https://github.com/ChaseZhang-ai/optimizer-kl-blindspot-continual-rl.git
cd optimizer-kl-blindspot-continual-rl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python reproduce.py
```

The replay runs a new **ten-seed, five-task simulation**, recomputes paired statistics for 14 two-task conditions, and checks all 15 recorded four-task matrices against their final per-item outcomes. It exports CSV files under `build/tables/` and five PDF figures under `build/figures/`. Look for **CPU replay passed**.

| Goal | Command |
|---|---|
| Check input hashes with standard Python alone | `python reproduce.py --check` |
| Run seven regression and error-detection tests | `python -m unittest discover -s tests -v` |
| Check plots with Poppler | `python analysis/check_plots.py` |
| Build the paper with TeX Live | `python analysis/build_paper.py` |
| Print a command for the missing run | `python experiments/run.py q25_3b_jmadam_s42` |

The [evidence guide](docs/evidence.md) maps Tables 2–5 to the 258 numerical entries checked, including the marked transcription. The [training guide](docs/experiments.md) gives the checkpoint procedure, datasets, optimizer settings, a small offline training test, and commands for every configuration.

## Figures

[![Figure 1. Quadratic suppression, observed prior-task drift, and EWC gain.](docs/fig1_theory_and_blindspot.png)](paper/figures/fig1_theory_and_blindspot.pdf)

*Figure 1.* The center panel uses total sampled quadratic forgetting, summed across all deciles.

[![Figure 2. Two-task tradeoff and paired comparisons.](docs/fig2_pareto_exp1.png)](paper/figures/fig2_pareto_exp1.pdf)

*Figure 2.* The learning-rate sweep matters. A smaller AdamW step is competitive on this two-task comparison.

[![Figure 3. Accuracy and KL drift during the second pilot.](docs/fig3_dynamics_r02.png)](paper/figures/fig3_dynamics_r02.pdf)

*Figure 3.* The pilot used a different MBPP slice from the formal sweep.

[![Figure 4. Qwen2.5-3B accuracy, plasticity, forgetting and prior-task KL across four tasks. Asterisks identify the rounded seed-42 observation.](docs/fig4_llm_4task.png)](paper/figures/fig4_llm_4task.pdf)

*Figure 4, rebuilt from the released measurements.* The asterisks mark the use of one rounded row from Table 3. Click through for the original figure.

[![Figure 5. Five-task simulation accuracy and forgetting.](docs/fig5_multitask_t5.png)](paper/figures/fig5_multitask_t5.pdf)

*Figure 5.* The error bars show population standard deviations across ten simulation seeds. The full table also includes momentum SGD.

## Citation

*The Adaptive-Optimizer Blindspot in Continual Self-Improvement: Theory and Joint-Metric Preconditioning*. Manuscript v03, 2026. The paper's anonymous byline is retained.

[GitHub citation metadata](CITATION.cff) · [BibTeX](CITATION.bib) · [LaTeX](paper/optimizer-kl-blindspot-continual-rl-v03.tex) · [Checksums](SHA256SUMS)

The [reuse notice](NOTICE.md) describes the scope of this release and third-party resources.

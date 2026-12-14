# Evidence guide for manuscript v03

[Home](../README.md) · [Paper](../paper/optimizer-kl-blindspot-continual-rl-v03.pdf) · [GPU experiments](experiments.md)

## What can be verified

| Manuscript | Source | Output under `build/` |
|---|---|---|
| Table 1 | Qualitative resource comparison. See the [optimizer](../experiments/jm_adam.py) and [training engine](../experiments/continual_rlvr_engine.py). | No numerical replay |
| Table 2 and Figures 1–2 | [14 two-task runs](../data/exp1_pareto/) with binary final outcomes on 120 prompts per task, drift measures and sampled coordinate summaries | `tables/table2_pareto.csv` and `exp1_and_theory_stats.json` |
| Figure 3 | [Second pilot](../data/pilot_r02/) at steps 0, 10, 20 and 30 | `tables/pilot_r02.csv` |
| Table 3 and Figure 4 | [15 four-task records](../data/exp2_4task/) and [one printed summary](../reference/seed42_paper_only.json) | `four_task.json`, `tables/table3_runs.csv` and `tables/table3_groups.csv` |
| Table 4 and Figure 5 | [Controlled simulation](../analysis/simulation.py) run afresh, 10 seeds and 10 methods | `tables/table4_t5.csv`, `t5_per_seed.json` and `controlled_t5_and_theory.json` |
| Table 5 and first pilot | [Matched-norm measurements](../data/pilot_r01/mechanistic_probe.json) at step size 0.3 and the first pilot histories | `tables/table5_probe.csv` and `tables/pilot_r01.csv` |

The [printed-cell check](../analysis/printed.py) compares 258 decimal or scientific-notation values against the manuscript. This includes the transcribed values and the group statistics that use them. The check is not a count of independent experiments.

## One missing measurement file

The original per-item JSON for `q25_3b_jmadam_s42` was absent from the archive. The release uses the rounded Table 3 row only in the marked paper reconstruction. Its final ACC, BWT, plasticity and mean prior KL are 67.7%, −1.9 pp, +20.6 pp and 0.031. There is no inferred per-item vector or invented training trajectory.

[Four-task analysis](../analysis/four_task.py) produces two summaries. The first uses only complete matched seeds 101 and 202. The second also includes seed 42. The CSV field `includes_paper_only_row` identifies the affected group. The population standard deviation uses divisor *n*. The three-seed JM-Adam mean is approximate because one input is rounded. A fresh analysis requires 16 complete files. [Run only the missing configuration](experiments.md#the-missing-run) to compare a new observation with the manuscript without mixing it into the archive.

## Calculations

- Final accuracy averages the last matrix row. BWT averages the difference between final accuracy and the diagonal value for the first three tasks. Plasticity averages each task's diagonal value minus its immediately preceding value. The final prior KL is the mean of three probe estimates after ARC. Four-task CSV rates are fractions. Multiply by 100 for percent or percentage points.
- [Two-task statistics](../analysis/paired.py) use Wilson intervals, paired bootstrap differences with 10,000 samples and seed 42, and exact two-sided McNemar tests. The combined comparison concatenates the two 120-item outcome vectors. The sampled quadratic measure in Table 2 is summed over all ten deciles. The reference field `d10_qf` measures the last decile alone.
- The controlled benchmark uses a 200 × 4 linear policy, five tasks, 60 steps per task and eight actions sampled per prompt. Ten seeds generate the tasks and matched rollout streams. The model is separate from the LLM experiments.
- The archived plotting script predated the final manuscript. Figure 1 was updated to use total sampled quadratic forgetting in the center panel. Figure 4 was reimplemented from the matrices and printed row, with asterisks showing its provenance. Figures 2, 3 and 5 match the original 1,100-pixel renderings. The [original five PDFs](../paper/figures/) are included.

## CPU sensitivity

Small changes in matrix products can change the sampled actions in this online simulation. On a single x86-64 host, changing only the OpenBLAS kernel from Haswell to Nehalem changed final EWC accuracy at λ = 10 from 43.2% to 42.6% for task seed 1005 and rollout seed 2005. The ten-seed mean changed from 41.51% to 41.45%. The other 99 method–seed pairs agreed to within 1e-13 in the four reported metrics in this comparison.

The [replay entry point](../reproduce.py) pins the single-threaded Haswell OpenBLAS kernel and limits NumPy SIMD dispatch to x86-64-v3 for the simulation subprocess on Linux x86-64 when every visible CPU advertises AVX2 and FMA. Use the PyPI NumPy wheel in the lock file. The simulation still runs all 100 trajectories from scratch. No table values, random seeds, or comparison tolerances are changed. On other CPUs the program uses native dispatch and still checks the results strictly. A different trajectory can therefore fail the check. This issue is specific to the simulation and does not affect the archived LLM outcomes.

To inspect kernel sensitivity on a compatible x86-64 host, run the simulator directly in two separate output directories. Compare `t5_per_seed.json` in the two directories. The seed at index `i` uses task seed `1000 + i` and rollout seed `2000 + i`.

```bash
for kernel in Haswell Nehalem; do
  OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE="$kernel" \
    NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR \
    JM_OUTPUT="build/$kernel" python analysis/simulation.py
done
```

## Checks and rebuilding

The reproduction entry point checks [SHA-256 hashes](../SHA256SUMS) for every file under `paper/`, `data/` and `reference/`. A checksum establishes file integrity. Numerical tests check agreement with the archive. Neither establishes the provenance of a training run independently of the supplied measurements.

The tested CPU environment used Python 3.14.4 on Linux, NumPy 2.5.3 and Matplotlib 3.11.2. [requirements.lock](../requirements.lock) pins the analysis environment. [requirements.txt](../requirements.txt) lists direct dependencies. A Python 3.12.14 CPU environment with PyTorch 2.9.1, Transformers 5.3.0 and Datasets 4.8.4 was used for the small training test.

Run these commands after `python reproduce.py`.

```bash
python analysis/check_plots.py
python analysis/build_paper.py
python analysis/build_paper.py --regenerated
```

The optional plot check uses Poppler's `pdftoppm` at a 1,100-pixel long edge. Font and renderer differences may affect pixels. The build scripts require pdfLaTeX, BibTeX, Latin Modern, natbib and standard LaTeX packages. TeX Live 2026 was used for verification. The original and regenerated builds go to `build/paper/` and `build/paper-replay/`. Both use the supplied manuscript text, including its typeset tables. The table checks compare separately computed CSV values against that text.

## Interpretation

Compiling v03 also needs the multirow, enumitem and caption packages. The raw LLM outcomes, pilot histories and summary statistics support numerical reanalysis. They do not contain generated text, model weights, task-one checkpoints, full parameter updates or raw benchmark rows. Re-measuring the drift or computing new generations requires a fresh run. The public MBPP grader adds process isolation. Qwen2.5-1.5B and 7B sensitivity results, and the strong reduced-rate AdamW baseline, should be read alongside the main pair.

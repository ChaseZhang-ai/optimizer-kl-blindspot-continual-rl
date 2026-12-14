# Running the JM-Adam experiments

[Home](../README.md) · [Evidence and formulas](evidence.md) · [Command catalogue](../experiments/runs.json) · [The missing run](#the-missing-run)

## Environments

The CPU replay in the [README](../README.md) is independent of these environments. The original training runs used BF16 on NVIDIA GB300 GPUs with 284 GB of memory per GPU, PyTorch 2.9.1 and Transformers 5.3.0. Each process uses one visible GPU. Memory use on smaller devices has not been measured.

### Small offline test

Use a separate Python 3.12 environment. This test exercises the command parsers and a real forward and backward pass through a randomly initialized two-layer Qwen2 model. Fixed continuations and synthetic rewards exercise the training branches. No model weights or datasets are downloaded and no generated Python is executed.

```bash
python3.12 -m venv .venv-smoke
source .venv-smoke/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/requirements.txt
python experiments/smoke.py
deactivate
```

### GPU environment

Use a disposable, isolated Linux VM without secrets or personal files for code-generation benchmarks. The commands below assume a compatible CUDA 13.0 wheel and driver. If the platform requires a container, provision matching PyTorch and CUDA there before installing the other dependencies.

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r experiments/requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
python experiments/mbpp_runner.py
```

**MBPP grading.** Treat generated programs as untrusted. The [grader](../experiments/mbpp_runner.py) needs Linux user namespaces, Bubblewrap (`bwrap`), `prlimit` from util-linux, and `/usr/bin/python3`. It checks a passing and failing program before the model loads, clears the environment, uses read-only runtime mounts and a separate network namespace, restricts resources and sets a 1.5-second timeout. The original evaluations used subprocesses with a timeout. Isolation, interpreter versions and startup overhead can change borderline scores. The CPU artifact replay does not invoke this grader.

### Model and benchmark access

The loaders read [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`main`), [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) (`ARC-Challenge`) and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) (`sanitized`). The scripts generate Countdown. Obtain assets under their upstream terms. The original snapshot hashes were not retained. Record the resolved revisions, GPU, driver and package versions for new runs. The launcher sets the default Hugging Face cache to `build/hf` unless `HF_HOME` is set.

[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) · [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

## The missing run

Use the GPU environment from the repository root. The tag selects Qwen2.5-3B, max accumulation, α = 1, learning rate 2e−5, 20 steps per task and seed 42. This independent four-task run does not require the two-task checkpoint.

```bash
python experiments/run.py q25_3b_jmadam_s42
CUDA_VISIBLE_DEVICES=0 python experiments/run.py q25_3b_jmadam_s42 --execute
python analysis/check_run.py build/fresh/exp2_4task/q25_3b_jmadam_s42.json
```

The first command prints the invocation. The last verifies new per-item outcomes against the evaluation matrix and prints four metrics beside the rounded Table 3 values. A new run cannot recover a lost historical file. Keep the new JSON separate from the archive.

## Stage-by-stage commands

The [catalogue](../experiments/runs.json) includes both pilots, task-one checkpoint preparation, all 14 two-task configurations and all 16 four-task configurations. Without `--execute` the launcher only prints commands.

```bash
python experiments/run.py --list
python experiments/run.py all
CUDA_VISIBLE_DEVICES=0 python experiments/run.py pilot_r01_probe --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py pilot_r02_task1 --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py pilot_r02_jm_adam --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py adamw_lr2e-5 --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py jm_adam_a1 --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py q25_3b_adamw_s101 --execute
CUDA_VISIBLE_DEVICES=0 python experiments/run.py q25_3b_jmadam_s101 --execute
```

The phase-one command trains GSM8K for 15 steps at 1e−5 and writes `build/fresh/pilot_r02/task1_ckpt/` with the model and FP16 bias-corrected second moments. The phase-two pilot and all two-task conditions start there. No checkpoint is distributed. Reserve space for the 3B BF16 model, optimizer buffers and model caches. The source archive does not contain a reliable elapsed-time total for the LLM sweep.

To run everything serially from an empty `build/fresh/`, use the following commands. The launcher refuses to overwrite an existing result. If you have already run a subset, preserve its results and launch only the remaining named jobs.

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/run.py all --execute
deactivate
source .venv/bin/activate
python reproduce.py --fresh
```

The fresh path requires all 16 four-task outputs and does not use the paper-only row. It writes to `build/reanalysis/`.

## Protocol

| Stage | Configuration | Evidence |
|---|---|---|
| [First pilot](../experiments/pilot_round01.py) | Qwen2.5-3B, one matched-norm probe and four 20-step Countdown conditions, seed 42. | [Probe and histories](../data/pilot_r01/) |
| [Second pilot](../experiments/pilot_round02.py) | GSM8K with 160 training items, then 30 MBPP steps. Four conditions, 32 probe items. | [Phase 1 and trajectories](../data/pilot_r02/) |
| [Experiment 1](../experiments/continual_rlvr_engine.py) | Shared task-one checkpoint, 25 MBPP steps, 14 optimizer, learning-rate and objective combinations. | [Two-task records](../data/exp1_pareto/) |
| [Experiment 2](../experiments/continual_rlvr_engine.py) | Train all four tasks from a fresh base, 20 steps each. Compare seeds 42, 101, 202 for the main pair. Other comparisons are single-seed. | [Four-task records](../data/exp2_4task/) |

**Splits.** Formal task loaders select 200 training, 120 evaluation and 24 probe prompts per task. GSM8K uses the first training and test rows, with probes taken from the next training block. ARC uses train, test and validation respectively. The generated Countdown blocks use seeds 1001, 2002 and 3003. The Qwen3 template disables thinking.

**Custom MBPP split.** Concatenate sanitized train, validation, then test. The pilot trains on rows [0, 240) and evaluates [240, 360). The formal runs train on [0, 200) and evaluate [200, 320). Probe items come from the training block. The prompt includes two example tests. Scores are specific to that pooled split and should not be compared directly to results on the canonical MBPP test partition.

**Updates.** Use eight prompts per step and eight samples per prompt, temperature 0.9, top-p 0.95, 256 generated tokens and norm clipping at 1. Final accuracy uses greedy decoding. The label AdamW in the formal sweep denotes the shared [optimizer implementation](../experiments/jm_adam.py) with α = 0 and no separate decay term. Momentum SGD uses 100 times the nominal rate. GRPO-KL uses β = 0.04. KL probes retain 64 reference token probabilities plus a tail bucket.

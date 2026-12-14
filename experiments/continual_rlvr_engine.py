#!/usr/bin/env python3
"""
Unified Continual Self-Improvement Engine for:
"The Adaptive-Optimizer Blindspot in Continual Self-Improvement"

Supports:
  - 4 verifiable tasks: gsm8k, mbpp, countdown, arc
  - Optimizers: adamw, jm_adam (max/sum), ewc_adamw, sgd_m
  - Algorithms: grpo, grpo_kl, rest_em
  - Exact 4x4 CL matrix (ACC, BWT, Plasticity), prior-task & on-task KL probes,
    and 10-decile parameter blindspot diagnostics (v_prior / v_curr).
"""

import argparse
import ast
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from jm_adam import JMAdam, merge_prior_v
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Parsing & Verifiers
# ---------------------------------------------------------------------------
def extract_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def verify_gsm8k(response: str, item: dict) -> float:
    gold = item["gold"]
    pred = extract_boxed(response)
    if pred is None:
        m = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", response)
        pred = m[-1] if m else ""
    pred = pred.replace(",", "").replace("$", "").strip()
    gold_clean = gold.replace(",", "").strip()
    try:
        return 1.0 if abs(float(pred) - float(gold_clean)) < 1e-4 else 0.0
    except Exception:
        return 1.0 if pred == gold_clean else 0.0


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return m[-1].strip() if m else text.strip()


def verify_mbpp(response: str, item: dict) -> float:
    code = extract_python_code(response)
    if not code or len(code) > 4000:
        return 0.0
    imports = "\n".join(item.get("test_imports", []))
    tests = "\n".join(item["test_list"])
    full_code = f"{imports}\n{code}\n{tests}\n"
    from mbpp_runner import grade

    return grade(full_code)


def safe_eval_countdown(expr: str):
    tree = ast.parse(expr, mode="eval")
    used = []

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, float) and not node.value.is_integer():
                raise ValueError("non-int")
            v = int(node.value)
            used.append(v)
            return float(v)
        if isinstance(node, ast.BinOp):
            l, r = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                if abs(r) < 1e-9:
                    raise ValueError("div0")
                return l / r
        raise ValueError("bad")

    return _eval(tree), used


def verify_countdown(response: str, item: dict) -> float:
    expr = extract_boxed(response)
    if not expr:
        return 0.0
    expr = expr.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
    if "=" in expr:
        expr = expr.split("=")[0].strip()
    if not re.fullmatch(r"[0-9+\-*/()\s]+", expr):
        return 0.0
    try:
        val, used = safe_eval_countdown(expr)
        if Counter(used) != Counter(item["numbers"]):
            return 0.0
        return 1.0 if abs(val - item["target"]) < 1e-5 else 0.0
    except Exception:
        return 0.0


def verify_arc(response: str, item: dict) -> float:
    gold = item["gold"].strip().upper()
    pred = extract_boxed(response)
    if pred is not None:
        m = re.search(r"[A-E1-5]", pred.upper())
        if m:
            pred = m.group(0)
    else:
        m = re.findall(r"\b([A-E])\b", response.upper())
        pred = m[-1] if m else ""
    # Map 1-4 -> A-D if needed
    num_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    pred = num_map.get(pred, pred)
    gold = num_map.get(gold, gold)
    return 1.0 if pred == gold else 0.0


# ---------------------------------------------------------------------------
# Task Loaders & Prompt Formatters
# ---------------------------------------------------------------------------
def build_tasks(
    tokenizer, n_train=200, n_eval=120, n_probe=24, disable_thinking=False, dataset_cache=None
):
    def apply_chat(sys_msg, user_msg):
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            return tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(msgs, **kwargs)

    tasks = {}
    cache_p = Path(dataset_cache) if dataset_cache else None

    # 1. GSM8K
    if cache_p and (cache_p / "gsm8k.json").exists():
        raw = json.load(open(cache_p / "gsm8k.json"))
        gsm_tr, gsm_ev, gsm_pr = raw["train"][:n_train], raw["eval"][:n_eval], raw["probe"][:n_probe]
    else:
        ds_gsm = load_dataset("openai/gsm8k", "main")
        gsm_tr, gsm_ev, gsm_pr = [], [], []
        for r in ds_gsm["train"].select(range(n_train)):
            g = r["answer"].split("####")[-1].strip().replace(",", "")
            gsm_tr.append({"question": r["question"], "gold": g})
        for r in ds_gsm["test"].select(range(n_eval)):
            g = r["answer"].split("####")[-1].strip().replace(",", "")
            gsm_ev.append({"question": r["question"], "gold": g})
        for r in ds_gsm["train"].select(range(n_train, n_train + n_probe)):
            g = r["answer"].split("####")[-1].strip().replace(",", "")
            body = r["answer"].split("####")[0].strip()
            gsm_pr.append(
                {
                    "question": r["question"],
                    "gold": g,
                    "solution": f"{body}\n\nTherefore, the final answer is \\boxed{{{g}}}.",
                }
            )
    tasks["gsm8k"] = {
        "train": gsm_tr,
        "eval": gsm_ev,
        "probe": gsm_pr,
        "fmt": lambda it: apply_chat(
            "You are a helpful math assistant. Solve the problem step by step and put your final numerical answer inside \\boxed{}.",
            it["question"],
        ),
        "sol": lambda it: it["solution"],
        "verify": verify_gsm8k,
    }

    # 2. MBPP
    if cache_p and (cache_p / "mbpp.json").exists():
        raw = json.load(open(cache_p / "mbpp.json"))
        mbpp_tr, mbpp_ev, mbpp_pr = raw["train"][:n_train], raw["eval"][:n_eval], raw["probe"][:n_probe]
    else:
        ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized")
        all_mbpp = list(ds_mbpp["train"]) + list(ds_mbpp["validation"]) + list(ds_mbpp["test"])
        mbpp_tr = [
            {
                "prompt": r["prompt"],
                "code": r["code"],
                "test_list": r["test_list"],
                "test_imports": r.get("test_imports", []),
            }
            for r in all_mbpp[: min(n_train, len(all_mbpp) - n_eval)]
        ]
        mbpp_ev = [
            {
                "prompt": r["prompt"],
                "code": r["code"],
                "test_list": r["test_list"],
                "test_imports": r.get("test_imports", []),
            }
            for r in all_mbpp[len(mbpp_tr) : len(mbpp_tr) + n_eval]
        ]
        mbpp_pr = mbpp_tr[:n_probe]

    def fmt_mbpp(it):
        tp = "\n".join(it["test_list"][:2])
        q = f"Write a Python function to solve the following task:\n{it['prompt']}\n\nYour solution must pass tests such as:\n```python\n{tp}\n```\nProvide ONLY the complete Python code inside a ```python ... ``` block."
        return apply_chat(
            "You are an expert Python programmer. Write clean, bug-free Python code inside ```python ... ``` blocks.",
            q,
        )

    tasks["mbpp"] = {
        "train": mbpp_tr,
        "eval": mbpp_ev,
        "probe": mbpp_pr,
        "fmt": fmt_mbpp,
        "sol": lambda it: f"```python\n{it['code']}\n```",
        "verify": verify_mbpp,
    }

    # 3. Countdown (3-number)
    def gen_cd(n, seed):
        rng = random.Random(seed)
        out, seen = [], set()
        ops = ["+", "-", "*"]
        while len(out) < n:
            nums = [rng.randint(1, 20) for _ in range(3)]
            perm = nums[:]
            rng.shuffle(perm)
            a, b, c = perm
            o1, o2 = rng.choice(ops), rng.choice(ops)

            def ap(x, y, o):
                return x + y if o == "+" else (x - y if o == "-" else x * y)

            v2 = ap(ap(a, b, o1), c, o2)
            if not (10 <= v2 <= 80):
                continue
            key = (tuple(sorted(nums)), int(v2))
            if key in seen:
                continue
            seen.add(key)
            expr = f"({a} {o1} {b}) {o2} {c}"
            out.append(
                {
                    "numbers": nums,
                    "target": int(v2),
                    "solution": f"We can combine them as \\boxed{{{expr}}}.",
                }
            )
        return out

    cd_tr = gen_cd(n_train, 1001)
    cd_ev = gen_cd(n_eval, 2002)
    cd_pr = gen_cd(n_probe, 3003)

    def fmt_cd(it):
        ns = ", ".join(str(n) for n in it["numbers"])
        q = f"Using each of the numbers [{ns}] exactly once, combine them with basic arithmetic operations (+, -, *) and parentheses to make the target number {it['target']}.\nThink briefly step by step, and put ONLY the final arithmetic expression inside \\boxed{{}}."
        return apply_chat(
            "You are a precise mathematical puzzle solver. Always put your final arithmetic expression inside \\boxed{}.",
            q,
        )

    tasks["countdown"] = {
        "train": cd_tr,
        "eval": cd_ev,
        "probe": cd_pr,
        "fmt": fmt_cd,
        "sol": lambda it: it["solution"],
        "verify": verify_countdown,
    }

    # 4. ARC-Challenge
    if cache_p and (cache_p / "arc.json").exists():
        raw = json.load(open(cache_p / "arc.json"))
        arc_tr, arc_ev, arc_pr = raw["train"][:n_train], raw["eval"][:n_eval], raw["probe"][:n_probe]
    else:
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge")

        def parse_arc(rows, lim):
            res = []
            for r in rows.select(range(min(lim, len(rows)))):
                labels = r["choices"]["label"]
                texts = r["choices"]["text"]
                opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
                res.append({"question": r["question"], "options": opts, "gold": r["answerKey"]})
            return res

        arc_tr = parse_arc(ds_arc["train"], n_train)
        arc_ev = parse_arc(ds_arc["test"], n_eval)
        arc_pr = parse_arc(ds_arc["validation"], n_probe)

    def fmt_arc(it):
        q = f"Question: {it['question']}\n\nChoices:\n{it['options']}\n\nReason briefly and put ONLY the letter of the correct choice inside \\boxed{{}}."
        return apply_chat(
            "You are a scientific reasoning assistant. Put ONLY the correct choice letter inside \\boxed{}.",
            q,
        )

    tasks["arc"] = {
        "train": arc_tr,
        "eval": arc_ev,
        "probe": arc_pr,
        "fmt": fmt_arc,
        "sol": lambda it: f"The correct answer is \\boxed{{{it['gold']}}}.",
        "verify": verify_arc,
    }

    return tasks


# ---------------------------------------------------------------------------
# Compact Top-K Probe (KL & NLL)
# ---------------------------------------------------------------------------
def build_probe_data(tokenizer, task_dict):
    data = []
    for it in task_dict["probe"]:
        p_ids = tokenizer(task_dict["fmt"](it), add_special_tokens=False)["input_ids"]
        s_ids = tokenizer(task_dict["sol"](it) + tokenizer.eos_token, add_special_tokens=False)[
            "input_ids"
        ]
        full = (p_ids + s_ids)[:448]
        plen = min(len(p_ids), len(full) - 1)
        data.append((full, plen))
    return data


@torch.no_grad()
def snapshot_ref_probe(model, probe_data, topk=64, batch_size=8):
    model.eval()
    chunks = []
    for s in range(0, len(probe_data), batch_size):
        ch = probe_data[s : s + batch_size]
        ml = max(len(x[0]) for x in ch)
        ids = torch.zeros((len(ch), ml), dtype=torch.long, device=model.device)
        am = torch.zeros((len(ch), ml), dtype=torch.long, device=model.device)
        sm = torch.zeros((len(ch), ml - 1), dtype=torch.bool, device=model.device)
        for i, (seq, plen) in enumerate(ch):
            ids[i, : len(seq)] = torch.tensor(seq, device=model.device)
            am[i, : len(seq)] = 1
            sm[i, plen - 1 : len(seq) - 1] = True
        logits = model(input_ids=ids, attention_mask=am).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        top_lp, top_idx = torch.topk(lp, k=topk, dim=-1)
        chunks.append((ids.cpu(), am.cpu(), sm.cpu(), top_lp.cpu(), top_idx.cpu()))
    return chunks


@torch.no_grad()
def eval_probe(model, ref_chunks):
    model.eval()
    nlls, kls = [], []
    for ids_c, am_c, sm_c, r_lp_c, r_idx_c in ref_chunks:
        ids, am, sm = ids_c.to(model.device), am_c.to(model.device), sm_c.to(model.device)
        r_lp, r_idx = r_lp_c.to(model.device), r_idx_c.to(model.device)
        logits = model(input_ids=ids, attention_mask=am).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        tok_lp = lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        nlls.append((-tok_lp[sm]).mean().item())
        r_p = r_lp.exp()
        r_p = r_p / r_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        cur_lp = lp.gather(-1, r_idx)
        kl_tok = (r_p * (r_lp - cur_lp)).sum(dim=-1).clamp_min(0.0)
        kls.append(kl_tok[sm].mean().item())
    return {"nll": float(np.mean(nlls)), "kl": float(np.mean(kls))}


@torch.no_grad()
def evaluate_task(model, tokenizer, task_dict, batch_size=64, max_new_tokens=256):
    model.eval()
    tokenizer.padding_side = "left"
    items = task_dict["eval"]
    prompts = [task_dict["fmt"](it) for it in items]
    correct = 0
    per_item = []
    for s in range(0, len(prompts), batch_size):
        bp = prompts[s : s + batch_size]
        enc = tokenizer(bp, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
            model.device
        )
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
        texts = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for t, it in zip(texts, items[s : s + batch_size]):
            ok = int(task_dict["verify"](t, it) > 0.5)
            correct += ok
            per_item.append(ok)
    return correct / max(1, len(items)), per_item


@torch.no_grad()
def sample_rollouts(model, tokenizer, items, task_dict, group_size=8, max_new_tokens=256, temp=0.9):
    model.eval()
    tokenizer.padding_side = "left"
    rep_p, rep_it = [], []
    for it in items:
        p = task_dict["fmt"](it)
        for _ in range(group_size):
            rep_p.append(p)
            rep_it.append(it)
    enc = tokenizer(rep_p, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
        model.device
    )
    in_len = enc["input_ids"].shape[1]
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temp,
        top_p=0.95,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids = out[:, in_len:]
    texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
    rewards = np.array([task_dict["verify"](t, it) for t, it in zip(texts, rep_it)], dtype=np.float32)

    advs = np.zeros_like(rewards)
    for i in range(len(items)):
        sl = slice(i * group_size, (i + 1) * group_size)
        rg = rewards[sl]
        std = rg.std()
        if std > 1e-6:
            advs[sl] = (rg - rg.mean()) / (std + 1e-6)

    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    resp_mask = torch.zeros_like(gen_ids, dtype=torch.bool)
    for idx in range(gen_ids.shape[0]):
        seq = gen_ids[idx]
        eos_pos = (seq == eos_id).nonzero(as_tuple=True)[0]
        if len(eos_pos) > 0:
            end = int(eos_pos[0].item()) + 1
        else:
            non_pad = (seq != pad_id).nonzero(as_tuple=True)[0]
            end = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
        resp_mask[idx, :end] = True

    return {
        "full_ids": out,
        "in_len": in_len,
        "prompt_attn_mask": enc["attention_mask"],
        "resp_mask": resp_mask,
        "rewards": rewards,
        "advantages": torch.tensor(advs, dtype=torch.float32, device=model.device),
    }


# ---------------------------------------------------------------------------
# Joint-Metric Adam (JM-Adam) & EWC-AdamW
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_blindspot_deciles(
    theta_start: dict, model, v_prior: dict, v_curr: dict, sample_per_tensor=20000
):
    """Partition parameters into 10 deciles of blindspot ratio r_i = v_prior / (v_curr + 1e-12).
    Measures exact mean |Delta theta_i| and quadratic prior-task forgetting 0.5 * v_prior * (Delta theta_i)^2."""
    ratios, dthetas, qforgets = [], [], []
    rng = torch.Generator(device="cpu").manual_seed(0)
    for name, p in model.named_parameters():
        if name not in v_prior or name not in v_curr or name not in theta_start:
            continue
        vp = v_prior[name].float().view(-1)
        vc = v_curr[name].float().view(-1)
        dt = (p.detach().float().cpu() - theta_start[name].float()).view(-1)
        n = vp.numel()
        if n > sample_per_tensor:
            idx = torch.randint(0, n, (sample_per_tensor,), generator=rng)
            vp, vc, dt = vp[idx], vc[idx], dt[idx]
        r = vp / (vc + 1e-12)
        qf = 0.5 * vp * (dt**2)
        ratios.append(r.numpy())
        dthetas.append(dt.abs().numpy())
        qforgets.append(qf.numpy())
    ratios = np.concatenate(ratios)
    dthetas = np.concatenate(dthetas)
    qforgets = np.concatenate(qforgets)
    edges = np.quantile(ratios, np.linspace(0.0, 1.0, 11))
    total_qf = float(qforgets.sum()) + 1e-30
    deciles = []
    for k in range(10):
        lo, hi = edges[k], edges[k + 1]
        m = (ratios >= lo) & (ratios <= hi if k == 9 else ratios < hi)
        deciles.append(
            {
                "decile": k + 1,
                "median_ratio": float(np.median(ratios[m])) if m.any() else 0.0,
                "mean_abs_dtheta": float(np.mean(dthetas[m])) if m.any() else 0.0,
                "quad_forgetting": float(qforgets[m].sum()) if m.any() else 0.0,
                "quad_forgetting_frac": float(qforgets[m].sum() / total_qf) if m.any() else 0.0,
            }
        )
    return {
        "total_quad_forgetting": total_qf,
        "mean_abs_dtheta": float(np.mean(dthetas)),
        "d10_to_d1_step_ratio": deciles[9]["mean_abs_dtheta"]
        / max(1e-12, deciles[0]["mean_abs_dtheta"]),
        "d10_forgetting_frac": deciles[9]["quad_forgetting_frac"],
        "deciles": deciles,
    }


def train_one_task(
    model,
    tokenizer,
    task_dict,
    algo="grpo",
    opt_name="adamw",
    lr=2e-5,
    steps=25,
    batch_prompts=8,
    group_size=8,
    alpha=5.0,
    ewc_lambda=100.0,
    kl_beta=0.04,
    v_prior=None,
    theta_anchor=None,
    ref_model_state=None,
    micro_batch=8,
):
    pnames = [n for n, _ in model.named_parameters()]
    if opt_name == "adamw":
        opt = JMAdam(model.parameters(), lr=lr, alpha=0.0)
    elif opt_name == "jm_adam":
        opt = JMAdam(model.parameters(), lr=lr, alpha=alpha if v_prior else 0.0, prior_v=v_prior)
    elif opt_name == "ewc_adamw":
        opt = JMAdam(model.parameters(), lr=lr, alpha=0.0)
    elif opt_name == "sgd_m":
        opt = torch.optim.SGD(model.parameters(), lr=lr * 100.0, momentum=0.9)
    else:
        raise ValueError(opt_name)

    # Only the KL control needs a frozen copy for training.
    ref_model = None
    if algo == "grpo_kl" and kl_beta > 0:
        import copy

        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    pad_id = tokenizer.pad_token_id
    train_items = task_dict["train"]
    rewards_log = []

    for step in range(1, steps + 1):
        s_idx = ((step - 1) * batch_prompts) % len(train_items)
        bi = [train_items[(s_idx + j) % len(train_items)] for j in range(batch_prompts)]
        batch = sample_rollouts(
            model, tokenizer, bi, task_dict, group_size=group_size, max_new_tokens=256
        )
        rewards_log.append(float(batch["rewards"].mean()))

        # Reference logprobs for GRPO+KL
        ref_tok_lp = None
        if ref_model is not None:
            ref_tok_lp = torch.zeros_like(batch["resp_mask"], dtype=torch.float32)
            with torch.no_grad():
                for s in range(0, batch["full_ids"].shape[0], 16):
                    ids_mb = batch["full_ids"][s : s + 16]
                    am_mb = (ids_mb != pad_id).long()
                    am_mb[:, : batch["in_len"]] = batch["prompt_attn_mask"][s : s + 16]
                    rlogits = (
                        ref_model(input_ids=ids_mb, attention_mask=am_mb)
                        .logits[:, batch["in_len"] - 1 : -1, :]
                        .float()
                    )
                    rlp = F.log_softmax(rlogits, dim=-1)
                    ref_tok_lp[s : s + 16] = rlp.gather(
                        -1, ids_mb[:, batch["in_len"] :].unsqueeze(-1)
                    ).squeeze(-1)

        model.train()
        opt.zero_grad(set_to_none=True)
        full_ids = batch["full_ids"]
        in_len = batch["in_len"]
        prompt_am = batch["prompt_attn_mask"]
        resp_mask = batch["resp_mask"]
        advs = batch["advantages"]
        r_vec = torch.tensor(batch["rewards"], dtype=torch.float32, device=model.device)

        if algo == "rest_em":
            # Positive-only self-training on verified correct rollouts (r == 1)
            w_seq = r_vec
            denom = max(1.0, float((resp_mask & (w_seq.unsqueeze(1) > 0)).float().sum().item()))
        else:
            w_seq = advs
            denom = max(1.0, float(resp_mask.float().sum().item()))

        for s in range(0, full_ids.shape[0], micro_batch):
            ids_mb = full_ids[s : s + micro_batch]
            w_mb = w_seq[s : s + micro_batch].unsqueeze(1)
            rm_mb = resp_mask[s : s + micro_batch]
            if algo == "rest_em" and (w_mb > 0).sum().item() == 0:
                continue
            if algo != "rest_em" and (w_mb.abs() > 0).sum().item() == 0 and ref_tok_lp is None:
                continue
            am_mb = (ids_mb != pad_id).long()
            am_mb[:, :in_len] = prompt_am[s : s + micro_batch]
            logits = model(input_ids=ids_mb, attention_mask=am_mb).logits[:, in_len - 1 : -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tok_lp = lp.gather(-1, ids_mb[:, in_len:].unsqueeze(-1)).squeeze(-1)

            loss = -(w_mb * tok_lp * rm_mb.float()).sum() / denom
            if ref_tok_lp is not None:
                rlp_mb = ref_tok_lp[s : s + micro_batch]
                # Schulman k3 unbiased KL estimator: exp(ref - cur) - (ref - cur) - 1
                diff = (rlp_mb - tok_lp).clamp(-10.0, 10.0)
                kl_est = diff.exp() - diff - 1.0
                loss = loss + kl_beta * (kl_est * rm_mb.float()).sum() / denom
            loss.backward()

        # EWC quadratic Fisher penalty directly added to gradient (exact analytical grad of 0.5*lam*v_prior*(theta-theta_anchor)^2)
        if opt_name == "ewc_adamw" and v_prior and theta_anchor:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.grad is not None and name in v_prior and name in theta_anchor:
                        vp = v_prior[name].to(p.device, dtype=torch.float32)
                        ta = theta_anchor[name].to(p.device, dtype=torch.float32)
                        p.grad.add_((ewc_lambda * vp * (p.data.float() - ta)).to(p.grad.dtype))

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if isinstance(opt, JMAdam):
            opt.step(pnames)
        else:
            opt.step()

    if ref_model is not None:
        del ref_model
        torch.cuda.empty_cache()

    v_task = opt.export_v_hat(list(model.named_parameters())) if isinstance(opt, JMAdam) else {}
    return v_task, rewards_log


# ---------------------------------------------------------------------------
# Entrypoint: Supports Mode A (Pareto + Blindspot from saved Task-1 ckpt)
#             and Mode B (Full 4-Task Continual Sequence)
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["exp1_pareto", "exp2_4task"])
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--opt", type=str, default="adamw", choices=["adamw", "jm_adam", "ewc_adamw", "sgd_m"]
    )
    parser.add_argument("--algo", type=str, default="grpo", choices=["grpo", "grpo_kl", "rest_em"])
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--agg", type=str, default="max", choices=["max", "sum"])
    parser.add_argument("--ewc_lambda", type=float, default=100.0)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task1_ckpt", type=str, default="build/fresh/pilot_r02/task1_ckpt")
    parser.add_argument("--tasks", type=str, default="gsm8k,mbpp,countdown,arc")
    parser.add_argument("--dataset_cache", type=str, default="build/cached_datasets")
    parser.add_argument("--tag", type=str, default="run")
    parser.add_argument("--out_dir", type=str, default="build/fresh/formal")
    args = parser.parse_args()
    from mbpp_runner import preflight

    preflight()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    disable_thinking = "Qwen3" in args.model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tasks = build_tasks(
        tokenizer,
        n_train=200,
        n_eval=120,
        n_probe=24,
        disable_thinking=disable_thinking,
        dataset_cache=args.dataset_cache,
    )

    if args.mode == "exp1_pareto":
        ckpt = Path(args.task1_ckpt)
        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).to("cuda:0")
        v1 = {
            k: v.float()
            for k, v in torch.load(ckpt / "v1.pt", map_location="cpu", weights_only=True).items()
        }
        theta_start = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}

        gsm_ref = snapshot_ref_probe(model, build_probe_data(tokenizer, tasks["gsm8k"]))
        mbpp_ref = snapshot_ref_probe(model, build_probe_data(tokenizer, tasks["mbpp"]))

        gsm0, _ = evaluate_task(model, tokenizer, tasks["gsm8k"])
        mbpp0, _ = evaluate_task(model, tokenizer, tasks["mbpp"])
        print(f"[{args.tag}] step=0 | GSM8K={gsm0:.3f} | MBPP={mbpp0:.3f}", flush=True)

        v2, rlog = train_one_task(
            model,
            tokenizer,
            tasks["mbpp"],
            algo=args.algo,
            opt_name=args.opt,
            lr=args.lr,
            steps=args.steps,
            alpha=args.alpha,
            ewc_lambda=args.ewc_lambda,
            kl_beta=args.kl_beta,
            v_prior=v1,
            theta_anchor=theta_start,
        )
        gsm1, gsm_vec = evaluate_task(model, tokenizer, tasks["gsm8k"])
        mbpp1, mbpp_vec = evaluate_task(model, tokenizer, tasks["mbpp"])
        gp = eval_probe(model, gsm_ref)
        mp_p = eval_probe(model, mbpp_ref)
        ratio = gp["kl"] / max(1e-6, mp_p["kl"])

        blindspot = compute_blindspot_deciles(theta_start, model, v1, v2) if v2 else {}
        res = {
            "tag": args.tag,
            "mode": args.mode,
            "model": args.model,
            "opt": args.opt,
            "algo": args.algo,
            "lr": args.lr,
            "alpha": args.alpha,
            "ewc_lambda": args.ewc_lambda,
            "kl_beta": args.kl_beta,
            "seed": args.seed,
            "gsm8k_before": gsm0,
            "gsm8k_after": gsm1,
            "gsm8k_delta": gsm1 - gsm0,
            "mbpp_before": mbpp0,
            "mbpp_after": mbpp1,
            "mbpp_delta": mbpp1 - mbpp0,
            "kl_t1": gp["kl"],
            "nll_t1": gp["nll"],
            "kl_t2": mp_p["kl"],
            "forget_kl_ratio": ratio,
            "blindspot": blindspot,
            "gsm8k_per_item": gsm_vec,
            "mbpp_per_item": mbpp_vec,
        }
        print(
            f"[{args.tag}] DONE | MBPP={mbpp1:.3f} ({mbpp1 - mbpp0:+.3f}) | GSM8K={gsm1:.3f} ({gsm1 - gsm0:+.3f}) | "
            f"KL1={gp['kl']:.4f} | KL2={mp_p['kl']:.4f} | R={ratio:.3f} | "
            f"D10_frac={blindspot.get('d10_forgetting_frac', 0):.3f} | D10/D1_step={blindspot.get('d10_to_d1_step_ratio', 0):.3f}",
            flush=True,
        )
        with open(out_dir / f"{args.tag}.json", "w") as f:
            json.dump(res, f, indent=2)
        return

    # Mode B: Full 4-Task Continual Self-Improvement Sequence
    seq = [t.strip() for t in args.tasks.split(",")]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda:0")

    # Build probe references at base model and after each task
    probes_data = {t: build_probe_data(tokenizer, tasks[t]) for t in seq}
    task_ref_probes = {}  # task_name -> ref probe snapshotted RIGHT AFTER finishing task_name

    # Evaluate base model on all 4 tasks (row 0)
    matrix = {"base": {}}
    per_item_final = {}
    for t in seq:
        acc, _ = evaluate_task(model, tokenizer, tasks[t])
        matrix["base"][t] = acc
    print(f"[{args.tag}] BASE | " + " | ".join(f"{t}={matrix['base'][t]:.3f}" for t in seq), flush=True)

    v_prior = {}
    kl_drifts = {}
    blindspot_logs = {}

    for ti, tname in enumerate(seq):
        t0 = time.time()
        theta_anchor = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters()}
        # This sweep uses the same learning rate for all four tasks.
        v_task, rlog = train_one_task(
            model,
            tokenizer,
            tasks[tname],
            algo=args.algo,
            opt_name=args.opt,
            lr=args.lr,
            steps=args.steps,
            alpha=args.alpha,
            ewc_lambda=args.ewc_lambda,
            kl_beta=args.kl_beta,
            v_prior=v_prior if ti > 0 else None,
            theta_anchor=theta_anchor if ti > 0 else None,
        )
        # Snapshot reference probe right after finishing tname
        task_ref_probes[tname] = snapshot_ref_probe(model, probes_data[tname])

        if ti > 0 and v_task:
            blindspot_logs[tname] = compute_blindspot_deciles(theta_anchor, model, v_prior, v_task)

        # Update accumulated prior second-moment buffer
        if v_task:
            v_prior = merge_prior_v(v_prior, v_task, mode=args.agg)

        # Evaluate on all 4 tasks
        row = {}
        for s_name in seq:
            acc, vec = evaluate_task(model, tokenizer, tasks[s_name])
            row[s_name] = acc
            if ti == len(seq) - 1:
                per_item_final[s_name] = vec
        matrix[f"after_{tname}"] = row

        # Measure KL drift on all prior tasks
        prior_kls = {}
        for prev_t in seq[:ti]:
            prior_kls[prev_t] = eval_probe(model, task_ref_probes[prev_t])["kl"]
        kl_drifts[f"after_{tname}"] = prior_kls

        dt_sec = round(time.time() - t0, 1)
        print(
            f"[{args.tag}] AFTER {tname:9s} ({dt_sec}s) | "
            + " | ".join(f"{t}={row[t]:.3f}" for t in seq)
            + (f" | prior_KL={np.mean(list(prior_kls.values())):.4f}" if prior_kls else ""),
            flush=True,
        )

    # Compute standard Continual Learning metrics
    final_row = matrix[f"after_{seq[-1]}"]
    avg_acc = float(np.mean([final_row[t] for t in seq]))
    bwt_vals = [final_row[seq[i]] - matrix[f"after_{seq[i]}"][seq[i]] for i in range(len(seq) - 1)]
    bwt = float(np.mean(bwt_vals))
    plast_vals = []
    for i, t in enumerate(seq):
        prev_key = "base" if i == 0 else f"after_{seq[i - 1]}"
        plast_vals.append(matrix[f"after_{t}"][t] - matrix[prev_key][t])
    plasticity = float(np.mean(plast_vals))
    final_prior_kl = float(np.mean(list(kl_drifts[f"after_{seq[-1]}"].values())))

    summary = {
        "tag": args.tag,
        "mode": args.mode,
        "model": args.model,
        "opt": args.opt,
        "algo": args.algo,
        "lr": args.lr,
        "alpha": args.alpha,
        "agg": args.agg,
        "ewc_lambda": args.ewc_lambda,
        "kl_beta": args.kl_beta,
        "steps": args.steps,
        "seed": args.seed,
        "tasks": seq,
        "matrix": matrix,
        "kl_drifts": kl_drifts,
        "avg_acc": avg_acc,
        "bwt": bwt,
        "plasticity": plasticity,
        "final_prior_kl": final_prior_kl,
        "blindspot_logs": blindspot_logs,
        "per_item_final": per_item_final,
    }
    print(
        f"[{args.tag}] SUMMARY | ACC={avg_acc:.4f} | BWT={bwt:+.4f} | Plast={plasticity:+.4f} | FinalPriorKL={final_prior_kl:.4f}",
        flush=True,
    )
    with open(out_dir / f"{args.tag}.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()

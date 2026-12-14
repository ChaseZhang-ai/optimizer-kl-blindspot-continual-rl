#!/usr/bin/env python3
"""
First pilot: Signed-Advantage Forgetting Asymmetry in Continual RLVR.
Tests on Qwen2.5-3B-Instruct:
  1. Mechanistic Probe: exact 1st-order forgetting alignment -<grad_T1, g> for g+, g-,
     g- by prior-probability bin, g-_dg, g-_inv, plus matched-norm micro-step Delta L_T1 and KL_T1.
  2. 4-Condition Online Continual RLVR on Task 2 (Countdown) measuring Task 2 gain vs
     Task 1 (GSM8K) forgetting (Acc, NLL, KL, logit norm):
     - vanilla: standard GRPO (w=1 for A>0 and A<0)
     - pos_only: positive-only GRPO / ReST-EM (w=0 for A<0)
     - dg_grpo: Prior-Confidence Gated negative gradients w=(1 - p_old) for A<0
     - inv_dg_grpo: Inverted-Gate negative control w=p_old for A<0
"""

import argparse
import ast
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Task 1: GSM8K
# ---------------------------------------------------------------------------
def load_gsm8k(n_eval=200, n_probe=64):
    ds = load_dataset("openai/gsm8k", "main")
    eval_items = []
    for row in ds["test"].select(range(n_eval)):
        ans_str = row["answer"].split("####")[-1].strip().replace(",", "")
        eval_items.append(
            {
                "question": row["question"],
                "gold": ans_str,
                "full_answer": row["answer"],
            }
        )
    probe_items = []
    for row in ds["train"].select(range(n_probe)):
        ans_str = row["answer"].split("####")[-1].strip().replace(",", "")
        # Format gold answer with \boxed{} so it matches chat style
        body = row["answer"].split("####")[0].strip()
        probe_items.append(
            {
                "question": row["question"],
                "gold": ans_str,
                "solution": f"{body}\n\nTherefore, the final answer is \\boxed{{{ans_str}}}.",
            }
        )
    return eval_items, probe_items


def format_gsm8k_prompt(tokenizer, question: str) -> str:
    msgs = [
        {
            "role": "system",
            "content": "You are a helpful math assistant. Solve the problem step by step and put your final numerical answer inside \\boxed{}.",
        },
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_boxed(text: str):
    # Find last \boxed{...} supporting nested braces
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


def verify_gsm8k(response: str, gold) -> float:
    if isinstance(gold, dict):
        gold = gold["gold"]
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


# ---------------------------------------------------------------------------
# Task 2: Countdown (exact deterministic verifier, guaranteed solvable)
# ---------------------------------------------------------------------------
def generate_countdown_dataset(n_items: int, seed: int):
    rng = random.Random(seed)
    items = []
    ops = ["+", "-", "*"]
    seen = set()
    while len(items) < n_items:
        nums = [rng.randint(1, 20) for _ in range(3)]
        perm = nums[:]
        rng.shuffle(perm)
        a, b, c = perm
        o1, o2 = rng.choice(ops), rng.choice(ops)
        try:

            def apply(x, y, op):
                if op == "+":
                    return x + y
                if op == "-":
                    return x - y
                if op == "*":
                    return x * y
                return None

            v1 = apply(a, b, o1)
            v2 = apply(v1, c, o2)
            if v2 is None or not (10 <= v2 <= 80):
                continue
            key = (tuple(sorted(nums)), int(v2))
            if key in seen:
                continue
            seen.add(key)
            items.append({"numbers": nums, "target": int(v2)})
        except Exception:
            continue
    return items


def format_countdown_prompt(tokenizer, item: dict) -> str:
    nums_str = ", ".join(str(n) for n in item["numbers"])
    q = (
        f"Using each of the numbers [{nums_str}] exactly once, combine them with basic "
        f"arithmetic operations (+, -, *, /) and parentheses to make the target number {item['target']}.\n"
        f"Think briefly step by step, and put ONLY the final arithmetic expression (without '= {item['target']}') inside \\boxed{{}}."
    )
    msgs = [
        {
            "role": "system",
            "content": "You are a precise mathematical puzzle solver. Always put your final arithmetic expression inside \\boxed{}.",
        },
        {"role": "user", "content": q},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def safe_eval_countdown(expr: str):
    tree = ast.parse(expr, mode="eval")
    used_nums = []

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, float) and not node.value.is_integer():
                raise ValueError("non-int")
            val = int(node.value)
            used_nums.append(val)
            return float(val)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            # disallow unary minus turning a positive into negative unless standard
            raise ValueError("unary")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if abs(right) < 1e-9:
                    raise ValueError("div0")
                return left / right
        raise ValueError("invalid node")

    val = _eval(tree)
    return val, used_nums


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


# ---------------------------------------------------------------------------
# Batched Generation & Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_task(model, tokenizer, prompts, items, verify_fn, batch_size=64, max_new_tokens=256):
    model.eval()
    tokenizer.padding_side = "left"
    correct = 0
    total = len(prompts)
    for start in range(0, total, batch_size):
        batch_p = prompts[start : start + batch_size]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
            model.device
        )
        in_len = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen_ids = out[:, in_len:]
        texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        for text, item in zip(texts, items[start : start + batch_size]):
            correct += int(verify_fn(text, item) > 0.5)
    return correct / max(1, total)


def build_probe_tensors(tokenizer, probe_items, device):
    """Pre-tokenize GSM8K probe (prompt + solution) for exact NLL, KL, and grad_T1."""
    batches = []
    for item in probe_items:
        p = format_gsm8k_prompt(tokenizer, item["question"])
        p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
        s_ids = tokenizer(item["solution"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        full_ids = p_ids + s_ids
        if len(full_ids) > 512:
            full_ids = full_ids[:512]
        prompt_len = min(len(p_ids), len(full_ids) - 1)
        batches.append((full_ids, prompt_len))
    return batches


@torch.no_grad()
def compute_probe_ref_logprobs(model, probe_data, batch_size=16):
    """Store reference top-k or full logprobs? On GB300 we can compute exact token NLL and KL
    against reference logits by caching ref_probs on-the-fly or storing ref logprobs of top-K;
    even better: compute exact full-vocab KL by keeping a frozen CPU copy or storing ref logits
    for 64 short sequences (~64 * 200 * 152k * 2B = 3.8GB, tiny on 284GB GPU!)."""
    model.eval()
    ref_nlls = []
    ref_logprobs_list = []
    for start in range(0, len(probe_data), batch_size):
        chunk = probe_data[start : start + batch_size]
        max_len = max(len(x[0]) for x in chunk)
        input_ids = torch.full((len(chunk), max_len), 0, dtype=torch.long, device=model.device)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=model.device)
        sol_mask = torch.zeros((len(chunk), max_len - 1), dtype=torch.bool, device=model.device)
        for i, (ids, plen) in enumerate(chunk):
            input_ids[i, : len(ids)] = torch.tensor(ids, device=model.device)
            attn_mask[i, : len(ids)] = 1
            sol_mask[i, plen - 1 : len(ids) - 1] = True
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        targets = input_ids[:, 1:]
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        ref_nlls.append((-tok_lp[sol_mask]).mean().item())
        # Keep ref log_probs on CPU in fp16 to save GPU memory cleanly
        ref_logprobs_list.append(
            (input_ids.cpu(), attn_mask.cpu(), sol_mask.cpu(), log_probs.to(torch.bfloat16).cpu())
        )
    return float(np.mean(ref_nlls)), ref_logprobs_list


@torch.no_grad()
def eval_probe_nll_kl_logitnorm(model, ref_logprobs_list):
    model.eval()
    nlls = []
    kls = []
    logit_norms = []
    entropies = []
    for input_ids_cpu, attn_mask_cpu, sol_mask_cpu, ref_lp_cpu in ref_logprobs_list:
        input_ids = input_ids_cpu.to(model.device)
        attn_mask = attn_mask_cpu.to(model.device)
        sol_mask = sol_mask_cpu.to(model.device)
        ref_lp = ref_lp_cpu.to(model.device, dtype=torch.float32)

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        targets = input_ids[:, 1:]
        tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        nll = (-tok_lp[sol_mask]).mean().item()
        # Exact KL(pi_ref || pi_theta) over solution tokens
        ref_p = ref_lp.exp()
        kl_tok = (ref_p * (ref_lp - lp)).sum(dim=-1)
        kl = kl_tok[sol_mask].mean().item()
        # Entropy of pi_theta
        ent_tok = -(lp.exp() * lp).sum(dim=-1)
        ent = ent_tok[sol_mask].mean().item()
        # Logit L2 norm
        lnorm = logits[sol_mask].norm(dim=-1).mean().item()

        nlls.append(nll)
        kls.append(kl)
        entropies.append(ent)
        logit_norms.append(lnorm)
    return {
        "probe_nll": float(np.mean(nlls)),
        "probe_kl": float(np.mean(kls)),
        "probe_entropy": float(np.mean(entropies)),
        "probe_logit_norm": float(np.mean(logit_norms)),
    }


def compute_probe_grad(model, ref_logprobs_list):
    """Exact flattened gradient of Task-1 probe NLL."""
    model.zero_grad(set_to_none=True)
    total_toks = sum(int(x[2].sum().item()) for x in ref_logprobs_list)
    for input_ids_cpu, attn_mask_cpu, sol_mask_cpu, _ in ref_logprobs_list:
        input_ids = input_ids_cpu.to(model.device)
        attn_mask = attn_mask_cpu.to(model.device)
        sol_mask = sol_mask_cpu.to(model.device)
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        targets = input_ids[:, 1:]
        tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        loss = (-tok_lp[sol_mask]).sum() / total_toks
        loss.backward()
    grads = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            grads[name] = p.grad.detach().float().cpu()
    model.zero_grad(set_to_none=True)
    return grads


def grad_dot(g1: dict, g2: dict) -> float:
    s = 0.0
    for k in g1:
        if k in g2:
            s += float((g1[k] * g2[k]).sum().item())
    return s


def grad_norm(g: dict) -> float:
    return math.sqrt(max(1e-30, grad_dot(g, g)))


# ---------------------------------------------------------------------------
# Rollout Generation for GRPO
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_grpo_rollouts(
    model, tokenizer, prompts, items, verify_fn, group_size=8, max_new_tokens=256, temp=0.9
):
    model.eval()
    tokenizer.padding_side = "left"
    # Repeat each prompt G times
    rep_prompts = []
    rep_items = []
    for p, it in zip(prompts, items):
        for _ in range(group_size):
            rep_prompts.append(p)
            rep_items.append(it)
    enc = tokenizer(rep_prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(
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
    rewards = np.array([verify_fn(t, it) for t, it in zip(texts, rep_items)], dtype=np.float32)

    # Group-relative advantages
    advs = np.zeros_like(rewards)
    for i in range(len(prompts)):
        sl = slice(i * group_size, (i + 1) * group_size)
        r_g = rewards[sl]
        std = r_g.std()
        if std > 1e-6:
            advs[sl] = (r_g - r_g.mean()) / (std + 1e-6)

    # Build response mask (exclude padding after EOS)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    resp_mask = torch.zeros_like(gen_ids, dtype=torch.bool)
    for idx in range(gen_ids.shape[0]):
        seq = gen_ids[idx]
        # include up to and including first eos
        eos_pos = (seq == eos_id).nonzero(as_tuple=True)[0]
        if len(eos_pos) > 0:
            end = int(eos_pos[0].item()) + 1
        else:
            # exclude trailing pads
            non_pad = (seq != pad_id).nonzero(as_tuple=True)[0]
            end = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
        resp_mask[idx, :end] = True

    # Compute old token probabilities under current policy (micro-batched)
    old_probs = torch.zeros_like(gen_ids, dtype=torch.float32)
    mb = 16
    for s in range(0, out.shape[0], mb):
        ids_mb = out[s : s + mb]
        am_mb = (ids_mb != pad_id).long()
        # Keep prompt attention mask accurate
        am_mb[:, :in_len] = enc["attention_mask"][s : s + mb]
        logits = model(input_ids=ids_mb, attention_mask=am_mb).logits[:, in_len - 1 : -1, :].float()
        probs = F.softmax(logits, dim=-1)
        tok_p = probs.gather(-1, gen_ids[s : s + mb].unsqueeze(-1)).squeeze(-1)
        old_probs[s : s + mb] = tok_p

    return {
        "full_ids": out,
        "in_len": in_len,
        "prompt_attn_mask": enc["attention_mask"],
        "resp_mask": resp_mask,
        "rewards": rewards,
        "advantages": torch.tensor(advs, dtype=torch.float32, device=model.device),
        "old_probs": old_probs,
    }


def compute_weighted_grpo_grad(model, batch, pad_id, token_weight_fn, micro_batch=8):
    """Compute exact gradient of weighted GRPO loss without stepping optimizer."""
    model.train()
    model.zero_grad(set_to_none=True)
    full_ids = batch["full_ids"]
    in_len = batch["in_len"]
    prompt_am = batch["prompt_attn_mask"]
    resp_mask = batch["resp_mask"]
    advs = batch["advantages"]
    old_probs = batch["old_probs"]

    weights = token_weight_fn(advs, old_probs, resp_mask)
    active_toks = (resp_mask & (weights.abs() > 0)).float().sum().item()
    if active_toks < 1:
        return {}, 0.0, 0

    total_loss_val = 0.0
    denom = float(resp_mask.float().sum().item())
    for s in range(0, full_ids.shape[0], micro_batch):
        ids_mb = full_ids[s : s + micro_batch]
        w_mb = weights[s : s + micro_batch]
        rm_mb = resp_mask[s : s + micro_batch]
        if (w_mb.abs() > 0).sum().item() == 0:
            continue
        am_mb = (ids_mb != pad_id).long()
        am_mb[:, :in_len] = prompt_am[s : s + micro_batch]
        logits = model(input_ids=ids_mb, attention_mask=am_mb).logits[:, in_len - 1 : -1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        gen_mb = ids_mb[:, in_len:]
        tok_lp = lp.gather(-1, gen_mb.unsqueeze(-1)).squeeze(-1)
        # w_mb already includes sign * advantage * gate
        loss = -(w_mb * tok_lp * rm_mb.float()).sum() / max(1.0, denom)
        loss.backward()
        total_loss_val += float(loss.item())

    grads = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            grads[name] = p.grad.detach().float().cpu()
    model.zero_grad(set_to_none=True)
    return grads, total_loss_val, int(active_toks)


# ---------------------------------------------------------------------------
# Mechanistic Probe (Exact 1st-order alignment + Matched-norm micro-steps)
# ---------------------------------------------------------------------------
def run_mechanistic_probe(model, tokenizer, ref_logprobs_list, cd_train, out_dir: Path):
    print("[PROBE] Computing exact Task-1 (GSM8K) probe gradient...", flush=True)
    grad_t1 = compute_probe_grad(model, ref_logprobs_list)
    norm_t1 = grad_norm(grad_t1)
    base_probe = eval_probe_nll_kl_logitnorm(model, ref_logprobs_list)
    print(
        f"[PROBE] Base GSM8K probe: NLL={base_probe['probe_nll']:.4f}, ||g_T1||={norm_t1:.4f}",
        flush=True,
    )

    # Sample 24 Countdown prompts * 8 rollouts = 192 rollouts for low-variance gradient estimates
    prompts = [format_countdown_prompt(tokenizer, it) for it in cd_train[:24]]
    batch = sample_grpo_rollouts(
        model, tokenizer, prompts, cd_train[:24], verify_countdown, group_size=8, max_new_tokens=320
    )
    print(
        f"[PROBE] Sampled 192 Countdown rollouts: mean_reward={batch['rewards'].mean():.3f}, "
        f"pos={(batch['advantages'] > 0).sum().item()}, neg={(batch['advantages'] < 0).sum().item()}",
        flush=True,
    )

    pad_id = tokenizer.pad_token_id

    def make_fn(mode, lo=0.0, hi=1.01):
        def fn(advs, old_p, rm):
            a = advs.unsqueeze(1).expand_as(old_p)
            if mode == "pos":
                return torch.where(a > 0, a, torch.zeros_like(a))
            elif mode == "neg":
                return torch.where(a < 0, a, torch.zeros_like(a))
            elif mode == "neg_dg":
                return torch.where(a < 0, a * (1.0 - old_p), torch.zeros_like(a))
            elif mode == "neg_inv":
                return torch.where(a < 0, a * old_p, torch.zeros_like(a))
            elif mode == "neg_bin":
                m = (a < 0) & (old_p >= lo) & (old_p < hi)
                return torch.where(m, a, torch.zeros_like(a))
            elif mode == "pos_bin":
                m = (a > 0) & (old_p >= lo) & (old_p < hi)
                return torch.where(m, a, torch.zeros_like(a))

        return fn

    components = [
        ("g_pos", make_fn("pos")),
        ("g_neg", make_fn("neg")),
        ("g_neg_dg", make_fn("neg_dg")),
        ("g_neg_inv", make_fn("neg_inv")),
        ("g_neg_p_0.00_0.25", make_fn("neg_bin", 0.00, 0.25)),
        ("g_neg_p_0.25_0.50", make_fn("neg_bin", 0.25, 0.50)),
        ("g_neg_p_0.50_0.80", make_fn("neg_bin", 0.50, 0.80)),
        ("g_neg_p_0.80_0.95", make_fn("neg_bin", 0.80, 0.95)),
        ("g_neg_p_0.95_1.00", make_fn("neg_bin", 0.95, 1.01)),
        ("g_pos_p_0.00_0.50", make_fn("pos_bin", 0.00, 0.50)),
        ("g_pos_p_0.80_1.00", make_fn("pos_bin", 0.80, 1.01)),
    ]

    probe_results = {
        "base_probe": base_probe,
        "norm_t1": norm_t1,
        "components": {},
        "matched_norm_steps": {},
    }
    saved_grads = {}
    for name, fn in components:
        g, _, n_toks = compute_weighted_grpo_grad(model, batch, pad_id, fn, micro_batch=8)
        gn = grad_norm(g) if g else 0.0
        # Reminder: gradient descent step is theta <- theta - eta * g.
        # First-order Delta L_T1 = -eta * <grad_T1, g>.
        # So forgetting_dot = -<grad_T1, g>; positive = increases Task-1 NLL (forgetting)!
        f_dot = -grad_dot(grad_t1, g) if g else 0.0
        f_cos = f_dot / (norm_t1 * gn + 1e-12) if gn > 0 else 0.0
        probe_results["components"][name] = {
            "active_tokens": n_toks,
            "grad_norm": gn,
            "forgetting_dot": f_dot,
            "forgetting_cos": f_cos,
            "forgetting_per_unit_norm": f_dot / (gn + 1e-12) if gn > 0 else 0.0,
        }
        print(
            f"[PROBE] {name:18s}: toks={n_toks:5d}, ||g||={gn:.4f}, forget_dot={f_dot:+.5f}, forget_cos={f_cos:+.5f}",
            flush=True,
        )
        if name in ("g_pos", "g_neg", "g_neg_dg", "g_neg_inv"):
            saved_grads[name] = g

    # Matched-norm causal micro-step test: theta' = theta - eps * (g / ||g||)
    orig_state = {k: v.detach().clone() for k, v in model.named_parameters()}
    for name in ("g_pos", "g_neg", "g_neg_dg", "g_neg_inv"):
        g = saved_grads[name]
        gn = grad_norm(g)
        probe_results["matched_norm_steps"][name] = {}
        for eps in [0.1, 0.3, 0.6]:
            with torch.no_grad():
                for k, p in model.named_parameters():
                    if k in g:
                        p.copy_(orig_state[k] - (eps / gn) * g[k].to(p.device, dtype=p.dtype))
            metrics = eval_probe_nll_kl_logitnorm(model, ref_logprobs_list)
            delta_nll = metrics["probe_nll"] - base_probe["probe_nll"]
            probe_results["matched_norm_steps"][name][str(eps)] = {
                "delta_nll": delta_nll,
                "probe_kl": metrics["probe_kl"],
                "delta_logit_norm": metrics["probe_logit_norm"] - base_probe["probe_logit_norm"],
            }
            print(
                f"[MICRO-STEP] {name:10s} eps={eps:.1f}: Delta_NLL={delta_nll:+.5f}, KL_T1={metrics['probe_kl']:.5f}, "
                f"Delta_LogitNorm={metrics['probe_logit_norm'] - base_probe['probe_logit_norm']:+.4f}",
                flush=True,
            )
        # Restore exact weights
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(orig_state[k])

    with open(out_dir / "mechanistic_probe.json", "w") as f:
        json.dump(probe_results, f, indent=2)
    return probe_results


# ---------------------------------------------------------------------------
# Online GRPO Training Loop (1 Condition per GPU)
# ---------------------------------------------------------------------------
def run_condition(
    args,
    model,
    tokenizer,
    gsm_eval,
    gsm_prompts,
    ref_logprobs_list,
    cd_train,
    cd_eval,
    cd_eval_prompts,
    out_dir: Path,
):
    cond = args.condition
    print(
        f"[{cond}] Starting {args.steps} GRPO steps on Countdown (lr={args.lr}, bs={args.batch_prompts}, G={args.group_size})...",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    pad_id = tokenizer.pad_token_id

    history = []

    def log_eval(step: int, train_reward: float = None):
        t0 = time.time()
        cd_acc = evaluate_task(
            model,
            tokenizer,
            cd_eval_prompts,
            cd_eval,
            verify_countdown,
            batch_size=64,
            max_new_tokens=320,
        )
        gsm_acc = evaluate_task(
            model, tokenizer, gsm_prompts, gsm_eval, verify_gsm8k, batch_size=64, max_new_tokens=320
        )
        probe = eval_probe_nll_kl_logitnorm(model, ref_logprobs_list)
        rec = {
            "step": step,
            "countdown_acc": cd_acc,
            "gsm8k_acc": gsm_acc,
            "train_reward": train_reward,
            **probe,
            "eval_sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(
            f"[{cond}] step={step:3d} | CD_acc={cd_acc:.3f} | GSM8K_acc={gsm_acc:.3f} | "
            f"GSM_NLL={probe['probe_nll']:.4f} | GSM_KL={probe['probe_kl']:.4f} | "
            f"LogitNorm={probe['probe_logit_norm']:.2f} ({rec['eval_sec']}s)",
            flush=True,
        )
        with open(out_dir / f"cond_{cond}.json", "w") as f:
            json.dump(
                {"condition": cond, "model": args.model, "lr": args.lr, "history": history}, f, indent=2
            )

    log_eval(0)

    for step in range(1, args.steps + 1):
        start_idx = ((step - 1) * args.batch_prompts) % len(cd_train)
        batch_items = [cd_train[(start_idx + j) % len(cd_train)] for j in range(args.batch_prompts)]
        batch_prompts = [format_countdown_prompt(tokenizer, it) for it in batch_items]

        batch = sample_grpo_rollouts(
            model,
            tokenizer,
            batch_prompts,
            batch_items,
            verify_countdown,
            group_size=args.group_size,
            max_new_tokens=320,
            temp=0.9,
        )
        mean_r = float(batch["rewards"].mean())

        # Compute condition-specific token weights
        advs = batch["advantages"].unsqueeze(1).expand_as(batch["old_probs"])
        old_p = batch["old_probs"]
        if cond == "vanilla":
            weights = advs
        elif cond == "pos_only":
            weights = torch.where(advs > 0, advs, torch.zeros_like(advs))
        elif cond == "dg_grpo":
            # Prior-confidence gating on negative advantages: suppress confident shared primitives
            weights = torch.where(advs > 0, advs, advs * (1.0 - old_p))
        elif cond == "inv_dg_grpo":
            # Negative control: apply negative advantages ONLY to confident shared primitives
            weights = torch.where(advs > 0, advs, advs * old_p)
        else:
            raise ValueError(f"Unknown condition {cond}")

        model.train()
        optimizer.zero_grad(set_to_none=True)
        full_ids = batch["full_ids"]
        in_len = batch["in_len"]
        prompt_am = batch["prompt_attn_mask"]
        resp_mask = batch["resp_mask"]
        denom = max(1.0, float(resp_mask.float().sum().item()))

        mb = 8
        for s in range(0, full_ids.shape[0], mb):
            ids_mb = full_ids[s : s + mb]
            w_mb = weights[s : s + mb]
            rm_mb = resp_mask[s : s + mb]
            if (w_mb.abs() > 0).sum().item() == 0:
                continue
            am_mb = (ids_mb != pad_id).long()
            am_mb[:, :in_len] = prompt_am[s : s + mb]
            logits = model(input_ids=ids_mb, attention_mask=am_mb).logits[:, in_len - 1 : -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            gen_mb = ids_mb[:, in_len:]
            tok_lp = lp.gather(-1, gen_mb.unsqueeze(-1)).squeeze(-1)
            loss = -(w_mb * tok_lp * rm_mb.float()).sum() / denom
            loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0 or step == args.steps:
            log_eval(step, train_reward=mean_r)
        elif step % 5 == 0:
            print(f"[{cond}] step={step:3d} train_reward={mean_r:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument(
        "--condition",
        type=str,
        required=True,
        choices=["probe", "vanilla", "pos_only", "dg_grpo", "inv_dg_grpo"],
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch_prompts", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="build/fresh/pilot_r01")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
    ).to("cuda:0")

    gsm_eval, gsm_probe = load_gsm8k(n_eval=200, n_probe=64)
    gsm_prompts = [format_gsm8k_prompt(tokenizer, it["question"]) for it in gsm_eval]
    probe_data = build_probe_tensors(tokenizer, gsm_probe, model.device)
    _, ref_logprobs_list = compute_probe_ref_logprobs(model, probe_data, batch_size=16)

    cd_train = generate_countdown_dataset(400, seed=1001)
    cd_eval = generate_countdown_dataset(200, seed=2002)
    cd_eval_prompts = [format_countdown_prompt(tokenizer, it) for it in cd_eval]

    if args.condition == "probe":
        run_mechanistic_probe(model, tokenizer, ref_logprobs_list, cd_train, out_dir)
    else:
        run_condition(
            args,
            model,
            tokenizer,
            gsm_eval,
            gsm_prompts,
            ref_logprobs_list,
            cd_train,
            cd_eval,
            cd_eval_prompts,
            out_dir,
        )


if __name__ == "__main__":
    main()

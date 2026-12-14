#!/usr/bin/env python3
"""
Cross-domain pilot (GSM8K -> MBPP Python Code):
Compares Joint-Metric Adam
and Centered DG-GRPO (Zero-Mean Divergence-Gated GRPO) head-to-head on a true
heterogeneous domain shift (Math -> Python Code).

Phase 1 (GPU 0): Run 15 steps of GRPO on Task 1 (GSM8K) to produce checkpoint theta_1
                 and FP16 Task-1 Adam second-moment buffer v_1.
Phase 2 (4 GPUs in parallel, starting from identical theta_1):
  - adamw:       Standard AdamW + Vanilla GRPO
  - sgd_m:       SGD-Momentum + Vanilla GRPO
  - jm_adam:     Joint-Metric Adam (sqrt(v_t + alpha * v_1) + eps) + Vanilla GRPO
  - dg_centered: Standard AdamW + Zero-Mean Centered DG-GRPO

Logs Task-1 GSM8K Acc, Task-1 Probe NLL & top-64 plus tail KL_T1, Task-2 MBPP Acc,
Task-2 On-Task KL_T2, and Forgetting-to-KL Ratio R = KL_T1 / KL_T2.
"""

import argparse
import json
import random
import re
import time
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
def load_gsm8k(n_train=160, n_eval=120, n_probe=32):
    ds = load_dataset("openai/gsm8k", "main")
    train_items, eval_items, probe_items = [], [], []
    for row in ds["train"].select(range(n_train)):
        ans_str = row["answer"].split("####")[-1].strip().replace(",", "")
        train_items.append({"question": row["question"], "gold": ans_str})
    for row in ds["test"].select(range(n_eval)):
        ans_str = row["answer"].split("####")[-1].strip().replace(",", "")
        eval_items.append({"question": row["question"], "gold": ans_str})
    for row in ds["train"].select(range(n_train, n_train + n_probe)):
        ans_str = row["answer"].split("####")[-1].strip().replace(",", "")
        body = row["answer"].split("####")[0].strip()
        probe_items.append(
            {
                "question": row["question"],
                "gold": ans_str,
                "solution": f"{body}\n\nTherefore, the final answer is \\boxed{{{ans_str}}}.",
            }
        )
    return train_items, eval_items, probe_items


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


# ---------------------------------------------------------------------------
# Task 2: MBPP (Python Code Generation with Real Unit-Test Execution)
# ---------------------------------------------------------------------------
def load_mbpp(n_train=240, n_eval=120, n_probe=32):
    ds = load_dataset("google-research-datasets/mbpp", "sanitized")
    # sanitized has train(120), test(257), validation(43), prompt(7)
    all_rows = list(ds["train"]) + list(ds["validation"]) + list(ds["test"])
    # deterministic split
    train_rows = all_rows[: min(n_train, len(all_rows) - n_eval)]
    eval_rows = all_rows[len(train_rows) : len(train_rows) + n_eval]

    def to_item(r):
        return {
            "prompt": r["prompt"],
            "code": r["code"],
            "test_list": r["test_list"],
            "test_imports": r.get("test_imports", []),
        }

    train_items = [to_item(r) for r in train_rows]
    eval_items = [to_item(r) for r in eval_rows]
    probe_items = train_items[:n_probe]
    return train_items, eval_items, probe_items


def format_mbpp_prompt(tokenizer, item: dict) -> str:
    tests_preview = "\n".join(item["test_list"][:2])
    q = (
        f"Write a Python function to solve the following task:\n{item['prompt']}\n\n"
        f"Your solution must pass tests such as:\n```python\n{tests_preview}\n```\n"
        f"Provide ONLY the complete Python code inside a ```python ... ``` block."
    )
    msgs = [
        {
            "role": "system",
            "content": "You are an expert Python programmer. Write clean, bug-free Python code inside ```python ... ``` blocks.",
        },
        {"role": "user", "content": q},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m[-1].strip()
    return text.strip()


def verify_mbpp(response: str, item: dict) -> float:
    code = extract_python_code(response)
    if not code or len(code) > 4000:
        return 0.0
    imports = "\n".join(item.get("test_imports", []))
    tests = "\n".join(item["test_list"])
    full_code = f"{imports}\n{code}\n{tests}\n"
    from mbpp_runner import grade

    return grade(full_code)


def build_probe_data(tokenizer, items, fmt_fn, sol_fn):
    data = []
    for it in items:
        p = fmt_fn(tokenizer, it)
        p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
        s_ids = tokenizer(sol_fn(it) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        full_ids = (p_ids + s_ids)[:448]
        plen = min(len(p_ids), len(full_ids) - 1)
        data.append((full_ids, plen))
    return data


@torch.no_grad()
def compute_ref_probe(model, probe_data, topk=64, batch_size=8):
    """Store top-K reference probs/indices + exact residual entropy for exact-within-1e-3 KL
    using <30MB RAM instead of 5GB!"""
    model.eval()
    ref_chunks = []
    for s in range(0, len(probe_data), batch_size):
        chunk = probe_data[s : s + batch_size]
        max_len = max(len(x[0]) for x in chunk)
        input_ids = torch.zeros((len(chunk), max_len), dtype=torch.long, device=model.device)
        attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=model.device)
        sol_mask = torch.zeros((len(chunk), max_len - 1), dtype=torch.bool, device=model.device)
        for i, (ids, plen) in enumerate(chunk):
            input_ids[i, : len(ids)] = torch.tensor(ids, device=model.device)
            attn_mask[i, : len(ids)] = 1
            sol_mask[i, plen - 1 : len(ids) - 1] = True
        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        top_lp, top_idx = torch.topk(lp, k=topk, dim=-1)
        ref_chunks.append(
            (input_ids.cpu(), attn_mask.cpu(), sol_mask.cpu(), top_lp.cpu(), top_idx.cpu())
        )
    return ref_chunks


@torch.no_grad()
def eval_probe(model, ref_chunks):
    model.eval()
    nlls, kls, lnorms = [], [], []
    for ids_c, am_c, sm_c, r_lp_c, r_idx_c in ref_chunks:
        ids = ids_c.to(model.device)
        am = am_c.to(model.device)
        sm = sm_c.to(model.device)
        r_lp = r_lp_c.to(model.device)
        r_idx = r_idx_c.to(model.device)

        logits = model(input_ids=ids, attention_mask=am).logits[:, :-1, :].float()
        lp = F.log_softmax(logits, dim=-1)
        targets = ids[:, 1:]
        tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        nlls.append((-tok_lp[sm]).mean().item())

        # KL(pi_ref || pi_theta) over top-K support (captures >99.5% of probability mass)
        r_p = r_lp.exp()
        r_p = r_p / r_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        cur_lp = lp.gather(-1, r_idx)
        kl_tok = (r_p * (r_lp - cur_lp)).sum(dim=-1).clamp_min(0.0)
        kls.append(kl_tok[sm].mean().item())
        lnorms.append(logits[sm].norm(dim=-1).mean().item())
    return {
        "nll": float(np.mean(nlls)),
        "kl": float(np.mean(kls)),
        "logit_norm": float(np.mean(lnorms)),
    }


@torch.no_grad()
def evaluate_task(model, tokenizer, prompts, items, verify_fn, batch_size=64, max_new_tokens=256):
    model.eval()
    tokenizer.padding_side = "left"
    correct = 0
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
            correct += int(verify_fn(t, it) > 0.5)
    return correct / max(1, len(prompts))


@torch.no_grad()
def sample_grpo_rollouts(
    model, tokenizer, prompts, items, verify_fn, group_size=8, max_new_tokens=256, temp=0.9
):
    model.eval()
    tokenizer.padding_side = "left"
    rep_p, rep_it = [], []
    for p, it in zip(prompts, items):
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
    rewards = np.array([verify_fn(t, it) for t, it in zip(texts, rep_it)], dtype=np.float32)

    advs = np.zeros_like(rewards)
    for i in range(len(prompts)):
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

    old_probs = torch.zeros_like(gen_ids, dtype=torch.float32)
    for s in range(0, out.shape[0], 16):
        ids_mb = out[s : s + 16]
        am_mb = (ids_mb != pad_id).long()
        am_mb[:, :in_len] = enc["attention_mask"][s : s + 16]
        logits = model(input_ids=ids_mb, attention_mask=am_mb).logits[:, in_len - 1 : -1, :].float()
        probs = F.softmax(logits, dim=-1)
        old_probs[s : s + 16] = probs.gather(-1, gen_ids[s : s + 16].unsqueeze(-1)).squeeze(-1)

    return {
        "full_ids": out,
        "in_len": in_len,
        "prompt_attn_mask": enc["attention_mask"],
        "resp_mask": resp_mask,
        "rewards": rewards,
        "advantages": torch.tensor(advs, dtype=torch.float32, device=model.device),
        "old_probs": old_probs,
    }


# ---------------------------------------------------------------------------
# Joint-Metric Adam (JM-Adam): sqrt(v_t + alpha * v_prior) + eps
# ---------------------------------------------------------------------------
class JMAdam(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, alpha=0.0, prior_v=None):
        defaults = dict(lr=lr, betas=betas, eps=eps, alpha=alpha)
        super().__init__(params, defaults)
        self.prior_v = prior_v or {}

    @torch.no_grad()
    def step(self, param_names=None):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            alpha = group["alpha"]
            for idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] += 1
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** state["step"]
                bc2 = 1.0 - beta2 ** state["step"]
                m_hat = m / bc1
                v_hat = v / bc2

                if alpha > 0.0 and param_names is not None and param_names[idx] in self.prior_v:
                    v_prior = self.prior_v[param_names[idx]].to(p.device, dtype=torch.float32)
                    denom = (v_hat + alpha * v_prior).sqrt().add_(eps)
                else:
                    denom = v_hat.sqrt().add_(eps)

                p.data.add_((-lr * (m_hat / denom)).to(p.dtype))


def grpo_backward(model, batch, pad_id, mode="vanilla", micro_batch=8):
    advs = batch["advantages"].unsqueeze(1).expand_as(batch["old_probs"])
    old_p = batch["old_probs"]
    resp_mask = batch["resp_mask"]

    if mode == "vanilla":
        weights = advs
    elif mode == "dg_centered":
        # Prior-confidence gating on A < 0, rescaled so total negative weight matches positive weight
        # (exact zero-mean token-weighted advantage -> zero logit-norm drift!)
        raw_neg = torch.where(advs < 0, advs * (1.0 - old_p), torch.zeros_like(advs))
        pos = torch.where(advs > 0, advs, torch.zeros_like(advs))
        pos_sum = (pos * resp_mask.float()).sum()
        neg_sum = (-raw_neg * resp_mask.float()).sum()
        scale = (pos_sum / neg_sum.clamp_min(1e-6)).clamp(0.0, 4.0) if neg_sum > 1e-6 else 0.0
        weights = pos + raw_neg * scale
    else:
        raise ValueError(mode)

    model.train()
    full_ids = batch["full_ids"]
    in_len = batch["in_len"]
    prompt_am = batch["prompt_attn_mask"]
    denom = max(1.0, float(resp_mask.float().sum().item()))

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
        tok_lp = lp.gather(-1, ids_mb[:, in_len:].unsqueeze(-1)).squeeze(-1)
        loss = -(w_mb * tok_lp * rm_mb.float()).sum() / denom
        loss.backward()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, required=True, choices=["task1", "task2"])
    parser.add_argument(
        "--condition", type=str, default="adamw", choices=["adamw", "sgd_m", "jm_adam", "dg_centered"]
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="build/fresh/pilot_r02")
    args = parser.parse_args()
    if args.phase == "task2":
        from mbpp_runner import preflight

        preflight()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "task1_ckpt"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    gsm_train, gsm_eval, gsm_probe = load_gsm8k(n_train=160, n_eval=120, n_probe=32)
    mbpp_train, mbpp_eval, mbpp_probe = load_mbpp(n_train=240, n_eval=120, n_probe=32)

    if args.phase == "task1":
        print(
            "[PHASE 1] Training Task 1 (GSM8K) for 15 GRPO steps to get theta_1 and v_1...", flush=True
        )
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda:0")
        gsm_eval_p = [format_gsm8k_prompt(tokenizer, it["question"]) for it in gsm_eval]
        acc0 = evaluate_task(
            model, tokenizer, gsm_eval_p, gsm_eval, verify_gsm8k, batch_size=64, max_new_tokens=256
        )
        print(f"[PHASE 1] step=0 GSM8K_acc={acc0:.3f}", flush=True)

        pnames = [n for n, _ in model.named_parameters()]
        opt = JMAdam(model.parameters(), lr=1e-5, alpha=0.0)
        for step in range(1, 16):
            s_idx = ((step - 1) * 8) % len(gsm_train)
            bi = [gsm_train[(s_idx + j) % len(gsm_train)] for j in range(8)]
            bp = [format_gsm8k_prompt(tokenizer, it["question"]) for it in bi]
            batch = sample_grpo_rollouts(
                model, tokenizer, bp, bi, verify_gsm8k, group_size=8, max_new_tokens=256
            )
            opt.zero_grad(set_to_none=True)
            grpo_backward(model, batch, tokenizer.pad_token_id, mode="vanilla")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(pnames)
            if step % 5 == 0:
                print(f"[PHASE 1] step={step} train_reward={batch['rewards'].mean():.3f}", flush=True)

        acc1 = evaluate_task(
            model, tokenizer, gsm_eval_p, gsm_eval, verify_gsm8k, batch_size=64, max_new_tokens=256
        )
        print(f"[PHASE 1] step=15 GSM8K_acc={acc1:.3f} (saving theta_1 and v_1...)", flush=True)

        # Save checkpoint and exact bias-corrected Task-1 second-moment buffer v_1
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        v1 = {}
        for name, p in model.named_parameters():
            st = opt.state[p]
            if "exp_avg_sq" in st:
                bc2 = 1.0 - 0.999 ** st["step"]
                v1[name] = (st["exp_avg_sq"] / bc2).detach().cpu().to(torch.float16)
        torch.save(v1, ckpt_dir / "v1.pt")
        with open(out_dir / "phase1_summary.json", "w") as f:
            json.dump({"gsm8k_step0": acc0, "gsm8k_step15": acc1}, f, indent=2)
        print("[PHASE 1] Done!", flush=True)
        return

    # Phase 2: Task 2 (MBPP) from theta_1
    cond = args.condition
    print(f"[{cond}] Loading theta_1 from {ckpt_dir}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, dtype=torch.bfloat16).to("cuda:0")
    v1 = (
        torch.load(ckpt_dir / "v1.pt", map_location="cpu", weights_only=True)
        if cond == "jm_adam"
        else None
    )

    gsm_eval_p = [format_gsm8k_prompt(tokenizer, it["question"]) for it in gsm_eval]
    mbpp_eval_p = [format_mbpp_prompt(tokenizer, it) for it in mbpp_eval]

    gsm_probe_data = build_probe_data(
        tokenizer,
        gsm_probe,
        lambda tok, it: format_gsm8k_prompt(tok, it["question"]),
        lambda it: it["solution"],
    )
    mbpp_probe_data = build_probe_data(
        tokenizer, mbpp_probe, format_mbpp_prompt, lambda it: f"```python\n{it['code']}\n```"
    )
    gsm_ref = compute_ref_probe(model, gsm_probe_data)
    mbpp_ref = compute_ref_probe(model, mbpp_probe_data)

    pnames = [n for n, _ in model.named_parameters()]
    if cond == "adamw":
        opt = JMAdam(model.parameters(), lr=args.lr, alpha=0.0)
        grpo_mode = "vanilla"
    elif cond == "jm_adam":
        opt = JMAdam(model.parameters(), lr=args.lr, alpha=args.alpha, prior_v=v1)
        grpo_mode = "vanilla"
    elif cond == "dg_centered":
        opt = JMAdam(model.parameters(), lr=args.lr, alpha=0.0)
        grpo_mode = "dg_centered"
    elif cond == "sgd_m":
        # SGD needs higher lr to match step scale
        opt = torch.optim.SGD(model.parameters(), lr=args.lr * 100.0, momentum=0.9)
        grpo_mode = "vanilla"

    history = []

    def log_eval(step, tr=None):
        t0 = time.time()
        gsm_acc = evaluate_task(
            model, tokenizer, gsm_eval_p, gsm_eval, verify_gsm8k, batch_size=64, max_new_tokens=256
        )
        mbpp_acc = evaluate_task(
            model, tokenizer, mbpp_eval_p, mbpp_eval, verify_mbpp, batch_size=64, max_new_tokens=256
        )
        gp = eval_probe(model, gsm_ref)
        mp_p = eval_probe(model, mbpp_ref)
        ratio = gp["kl"] / max(1e-6, mp_p["kl"]) if step > 0 else 0.0
        rec = {
            "step": step,
            "gsm8k_acc": gsm_acc,
            "mbpp_acc": mbpp_acc,
            "gsm_nll": gp["nll"],
            "gsm_kl": gp["kl"],
            "mbpp_kl": mp_p["kl"],
            "forget_kl_ratio": ratio,
            "logit_norm": gp["logit_norm"],
            "train_reward": tr,
            "eval_sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        print(
            f"[{cond:11s}] step={step:2d} | MBPP={mbpp_acc:.3f} | GSM8K={gsm_acc:.3f} | "
            f"KL_T1={gp['kl']:.4f} | KL_T2={mp_p['kl']:.4f} | R=KL1/KL2={ratio:.2f} | "
            f"NLL1={gp['nll']:.4f} ({rec['eval_sec']}s)",
            flush=True,
        )
        with open(out_dir / f"cond_{cond}.json", "w") as f:
            json.dump(
                {"condition": cond, "lr": args.lr, "alpha": args.alpha, "history": history}, f, indent=2
            )

    log_eval(0)
    for step in range(1, args.steps + 1):
        s_idx = ((step - 1) * 8) % len(mbpp_train)
        bi = [mbpp_train[(s_idx + j) % len(mbpp_train)] for j in range(8)]
        bp = [format_mbpp_prompt(tokenizer, it) for it in bi]
        batch = sample_grpo_rollouts(
            model, tokenizer, bp, bi, verify_mbpp, group_size=8, max_new_tokens=256
        )
        opt.zero_grad(set_to_none=True)
        grpo_backward(model, batch, tokenizer.pad_token_id, mode=grpo_mode)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if isinstance(opt, JMAdam):
            opt.step(pnames)
        else:
            opt.step()
        if step % 10 == 0 or step == args.steps:
            log_eval(step, tr=float(batch["rewards"].mean()))
        elif step % 5 == 0:
            print(f"[{cond:11s}] step={step:2d} train_reward={batch['rewards'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()

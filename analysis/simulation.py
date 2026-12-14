#!/usr/bin/env python3
"""
Controlled Multi-Task (T=5) Continual Self-Training & Numerical theory checks.
Evaluates consequences of Theorems 1-3 (Adaptive-Optimizer Blindspot, JM-Adam O(1/alpha) Selective Suppression,
and EWC-under-AdamW Preconditioning Instability) across:
  1. Exact analytical blindspot-coordinate suppression & EWC stability phase diagram.
  2. T=5 sequential heterogeneous linear-softmax policy tasks (d=800 parameters,
     disjoint + overlapping task subspaces, 10 random seeds) under online self-training
     (policy gradient with verifiable binary reward), comparing:
     AdamW, AdamW (0.3x LR), SGD-m, EWC-AdamW (lam=10, 100, 1000), JM-Adam (max, sum; alpha=1, 5, 20).
"""

import json
import os
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("JM_OUTPUT", Path(__file__).resolve().parents[1] / "build"))
OUT.mkdir(parents=True, exist_ok=True)


def run_analytical_verification():
    """Exact closed-form curves for Theorem 1, Theorem 2, and Theorem 3."""
    kappas = np.logspace(0, 6, 49)  # kappa = f_prior / f_curr
    alphas = [1.0, 5.0, 20.0]

    # Single blindspot coordinate relative quadratic forgetting vs AdamW:
    # E[D_KL_prior(JM)] / E[D_KL_prior(AdamW)] = f_curr / (f_curr + alpha * f_prior) = 1 / (1 + alpha * kappa)
    suppression = {f"a{a}": (1.0 / (1.0 + a * kappas)).tolist() for a in alphas}

    # Global forgetting-to-KL ratio R(P) under heavy-tailed sparse Fisher overlap:
    # 5% blindspot coords (f_prior=1, f_curr=1/kappa), 5% novel coords (f_prior=1/kappa, f_curr=1),
    # 90% background low-curvature coords (f_prior=0.01, f_curr=0.01).
    d = 2000
    n_b = int(0.05 * d)
    global_R = {"kappa": kappas.tolist(), "adamw": [], "sgd": []}
    for a in alphas:
        global_R[f"jm_a{a}"] = []

    for k in kappas:
        fc = np.full(d, 0.01)
        fp = np.full(d, 0.01)
        fc[:n_b] = 1.0 / k
        fp[:n_b] = 1.0
        fc[n_b : 2 * n_b] = 1.0
        fp[n_b : 2 * n_b] = 1.0 / k
        # Make blindspot have higher total trace as k grows? No, keep fp[:n_b]=1, fc[:n_b]=1/k.
        # Compute R(P) = sum(fc * fp / P^2) / sum(fc^2 / P^2)
        eps = 1e-12
        for name, P in [("adamw", np.sqrt(fc + eps)), ("sgd", np.ones(d))] + [
            (f"jm_a{a}", np.sqrt(fc + a * fp + eps)) for a in alphas
        ]:
            val = float(np.sum((fc * fp) / (P**2)) / np.sum((fc**2) / (P**2)))
            global_R[name].append(val)

    # Theorem 3: EWC-under-AdamW discrete-time stability multiplier |1 - eta * lam * f_prior / sqrt(f_curr + eps)|
    eta = 2e-5
    f_prior_ref = 1e-2
    ewc_instability = {"kappa": kappas.tolist()}
    for lam in [10.0, 100.0, 1000.0]:
        f_curr_arr = f_prior_ref / kappas
        gain = eta * lam * f_prior_ref / np.sqrt(f_curr_arr + 1e-16)
        ewc_instability[f"lam{int(lam)}_gain"] = gain.tolist()
        ewc_instability[f"lam{int(lam)}_unstable_kappa"] = float(
            (2.0 / (eta * lam * np.sqrt(f_prior_ref))) ** 2
        )

    return {
        "kappas": kappas.tolist(),
        "suppression": suppression,
        "global_R": global_R,
        "ewc_instability": ewc_instability,
    }


def run_multitask_t5(n_seeds=10):
    """T=5 sequential heterogeneous binary-reward policy tasks (softmax over K=4 actions,
    d_in=200 features, sparse task-specific + shared feature blocks -> true blindspot coordinates!)."""
    T = 5
    K = 4
    d_in = 200
    block = 32  # each task primarily uses a 32-dim subspace + 40 shared dims
    n_train = 128
    n_eval = 200
    steps_per_task = 60
    G = 8  # GRPO group size

    methods = [
        ("adamw", {"opt": "adamw", "lr": 0.05}),
        ("adamw_lowlr", {"opt": "adamw", "lr": 0.015}),
        ("sgd_m", {"opt": "sgd_m", "lr": 0.5}),
        ("ewc_lam10", {"opt": "ewc", "lr": 0.05, "ewc_lam": 10.0}),
        ("ewc_lam100", {"opt": "ewc", "lr": 0.05, "ewc_lam": 100.0}),
        ("ewc_lam1000", {"opt": "ewc", "lr": 0.05, "ewc_lam": 1000.0}),
        ("jm_max_a1", {"opt": "jm_adam", "lr": 0.05, "alpha": 1.0, "agg": "max"}),
        ("jm_max_a5", {"opt": "jm_adam", "lr": 0.05, "alpha": 5.0, "agg": "max"}),
        ("jm_max_a20", {"opt": "jm_adam", "lr": 0.05, "alpha": 20.0, "agg": "max"}),
        ("jm_sum_a5", {"opt": "jm_adam", "lr": 0.05, "alpha": 5.0, "agg": "sum"}),
    ]

    all_res = {m[0]: {"acc": [], "bwt": [], "plast": [], "d10_qf": []} for m in methods}

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        # Generate T=5 heterogeneous tasks with sparse feature supports + tiny background noise
        tasks = []
        for t in range(T):
            W_star = np.zeros((d_in, K))
            # Task-specific block + shared block (last 40 dims)
            s0 = t * block
            W_star[s0 : s0 + block, :] = rng.normal(0, 1.5, size=(block, K))
            W_star[T * block :, :] = rng.normal(0, 0.5, size=(d_in - T * block, K))

            def make_split(n):
                X = rng.normal(0, 0.02, size=(n, d_in))  # tiny background variance -> real blindspot!
                X[:, s0 : s0 + block] = rng.normal(0, 1.0, size=(n, block))
                X[:, T * block :] = rng.normal(0, 0.5, size=(n, d_in - T * block))
                y = np.argmax(X @ W_star, axis=1)
                return X, y

            X_tr, y_tr = make_split(n_train)
            X_ev, y_ev = make_split(n_eval)
            tasks.append((X_tr, y_tr, X_ev, y_ev))

        def softmax(z):
            z = z - z.max(axis=-1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=-1, keepdims=True)

        def eval_acc(W, X, y):
            return float((np.argmax(X @ W, axis=1) == y).mean())

        for mname, cfg in methods:
            mrng = np.random.default_rng(2000 + seed)
            W = np.zeros((d_in, K), dtype=np.float64)
            v_prior = np.zeros_like(W)
            mat = np.zeros((T + 1, T))
            for s in range(T):
                mat[0, s] = eval_acc(W, tasks[s][2], tasks[s][3])

            d10_qfs = []
            for t in range(T):
                X_tr, y_tr = tasks[t][0], tasks[t][1]
                W_anchor = W.copy()
                m_buf = np.zeros_like(W)
                v_buf = np.zeros_like(W)
                b1, b2, eps = 0.9, 0.999, 1e-8

                for step in range(1, steps_per_task + 1):
                    idx = mrng.integers(0, n_train, size=16)
                    Xb, yb = X_tr[idx], y_tr[idx]
                    probs = softmax(Xb @ W)  # [B, K]
                    # Sample G rollouts per prompt
                    grad = np.zeros_like(W)
                    for i in range(len(idx)):
                        acts = mrng.choice(K, size=G, p=probs[i])
                        rews = (acts == yb[i]).astype(np.float64)
                        std = rews.std()
                        if std < 1e-6:
                            continue
                        adv = (rews - rews.mean()) / (std + 1e-6)
                        # Policy gradient of -mean(adv * log pi(a|x)):
                        # d(-log pi(a))/dz = pi - e_a
                        for g_i in range(G):
                            e_a = np.zeros(K)
                            e_a[acts[g_i]] = 1.0
                            dz = adv[g_i] * (probs[i] - e_a)
                            grad += np.outer(Xb[i], dz)
                    grad /= len(idx) * G

                    if cfg["opt"] == "ewc" and t > 0:
                        grad = grad + cfg["ewc_lam"] * v_prior * (W - W_anchor)

                    if cfg["opt"] == "sgd_m":
                        m_buf = 0.9 * m_buf + grad
                        W -= cfg["lr"] * m_buf
                    else:
                        m_buf = b1 * m_buf + (1.0 - b1) * grad
                        v_buf = b2 * v_buf + (1.0 - b2) * (grad**2)
                        m_hat = m_buf / (1.0 - b1**step)
                        v_hat = v_buf / (1.0 - b2**step)
                        if cfg["opt"] == "jm_adam" and t > 0:
                            denom = np.sqrt(v_hat + cfg["alpha"] * v_prior) + eps
                        else:
                            denom = np.sqrt(v_hat) + eps
                        W -= cfg["lr"] * (m_hat / denom)

                v_task = (
                    v_buf / (1.0 - b2**steps_per_task) if cfg["opt"] != "sgd_m" else np.zeros_like(W)
                )
                if t > 0 and cfg["opt"] != "sgd_m":
                    r = (v_prior / (v_task + 1e-12)).ravel()
                    qf = (0.5 * v_prior * ((W - W_anchor) ** 2)).ravel()
                    q90 = np.quantile(r, 0.9)
                    d10_qfs.append(float(qf[r >= q90].sum()))

                if cfg["opt"] != "sgd_m":
                    if t == 0:
                        v_prior = v_task.copy()
                    elif cfg.get("agg", "max") == "sum":
                        v_prior = v_prior + v_task
                    else:
                        v_prior = np.maximum(v_prior, v_task)

                for s in range(T):
                    mat[t + 1, s] = eval_acc(W, tasks[s][2], tasks[s][3])

            acc = float(mat[T, :].mean())
            bwt = float(np.mean([mat[T, s] - mat[s + 1, s] for s in range(T - 1)]))
            plast = float(np.mean([mat[s + 1, s] - mat[s, s] for s in range(T)]))
            all_res[mname]["acc"].append(acc)
            all_res[mname]["bwt"].append(bwt)
            all_res[mname]["plast"].append(plast)
            all_res[mname]["d10_qf"].append(float(np.mean(d10_qfs)) if d10_qfs else 0.0)

    with open(OUT / "t5_per_seed.json", "w") as f:
        json.dump(all_res, f, indent=2)
    summary = {}
    print(f"{'METHOD':14s} {'ACC (%)':14s} {'BWT (pp)':14s} {'PLAST (pp)':14s} {'D10_QF':12s}")
    for mname, d in all_res.items():
        summary[mname] = {
            "acc_mean": float(np.mean(d["acc"])),
            "acc_std": float(np.std(d["acc"])),
            "bwt_mean": float(np.mean(d["bwt"])),
            "bwt_std": float(np.std(d["bwt"])),
            "plast_mean": float(np.mean(d["plast"])),
            "plast_std": float(np.std(d["plast"])),
            "d10_qf_mean": float(np.mean(d["d10_qf"])),
        }
        s = summary[mname]
        print(
            f"{mname:14s} {s['acc_mean'] * 100:5.1f} +- {s['acc_std'] * 100:4.1f}  "
            f"{s['bwt_mean'] * 100:+5.1f} +- {s['bwt_std'] * 100:4.1f}  "
            f"{s['plast_mean'] * 100:+5.1f} +- {s['plast_std'] * 100:4.1f}  "
            f"{s['d10_qf_mean']:10.2e}"
        )
    return summary


if __name__ == "__main__":
    th = run_analytical_verification()
    t5 = run_multitask_t5(n_seeds=10)
    with open(OUT / "controlled_t5_and_theory.json", "w") as f:
        json.dump({"theory": th, "multitask_t5": t5}, f, indent=2)
    print("Saved controlled_t5_and_theory.json")

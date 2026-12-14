"""Joint-Metric Adam and task-boundary second-moment aggregation."""

import torch


class JMAdam(torch.optim.Optimizer):
    def __init__(self, params, lr=2e-5, betas=(0.9, 0.999), eps=1e-8, alpha=0.0, prior_v=None):
        defaults = dict(lr=lr, betas=betas, eps=eps, alpha=alpha)
        super().__init__(params, defaults)
        self.prior_v = prior_v or {}

    @torch.no_grad()
    def step(self, param_names=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, alpha = group["lr"], group["betas"], group["eps"], group["alpha"]
            for idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                st["step"] += 1
                m, v = st["exp_avg"], st["exp_avg_sq"]
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                m_hat = m / (1.0 - b1 ** st["step"])
                v_hat = v / (1.0 - b2 ** st["step"])
                if alpha > 0.0 and param_names is not None and param_names[idx] in self.prior_v:
                    vp = self.prior_v[param_names[idx]].to(p.device, dtype=torch.float32)
                    denom = (v_hat + alpha * vp).sqrt().add_(eps)
                else:
                    denom = v_hat.sqrt().add_(eps)
                p.data.add_((-lr * (m_hat / denom)).to(p.dtype))

    def export_v_hat(self, named_params):
        out = {}
        b2 = self.param_groups[0]["betas"][1]
        for name, p in named_params:
            st = self.state.get(p, None)
            if st and "exp_avg_sq" in st:
                bc2 = 1.0 - b2 ** st["step"]
                out[name] = (st["exp_avg_sq"] / bc2).detach().cpu().to(torch.float32)
        return out


def merge_prior_v(v_prev: dict, v_new: dict, mode="max"):
    if not v_prev:
        return {k: v.clone() for k, v in v_new.items()}
    merged = {}
    for k in v_new:
        if k in v_prev:
            if mode == "max":
                merged[k] = torch.maximum(v_prev[k], v_new[k])
            elif mode == "sum":
                merged[k] = v_prev[k] + v_new[k]
            else:
                raise ValueError(mode)
        else:
            merged[k] = v_new[k].clone()
    return merged

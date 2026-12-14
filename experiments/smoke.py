"""Offline optimizer and training-loop smoke test. No weights, datasets or generated programs."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
import argparse
import sys
from unittest.mock import patch

import torch
from run import catalogue, command
from transformers import BatchEncoding, Qwen2Config, Qwen2ForCausalLM

torch.manual_seed(42)
torch.set_num_threads(1)


class TinyBatch:
    """Fixed pairs of distinct continuations with one success per group."""

    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, texts, **kwargs):
        ids = torch.tensor([[1, 3, 4]] * len(texts))
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def apply_chat_template(self, *args, **kwargs):
        return "fixture"

    def batch_decode(self, ids, **kwargs):
        return [r"\boxed{7}" if t[0].item() == 5 else r"\boxed{9}" for t in ids]


class Fixture(Qwen2ForCausalLM):
    def generate(self, input_ids, **kwargs):
        n = len(input_ids)
        y = torch.tensor([[5, 6, 2], [8, 7, 2]] * (n // 2), device=input_ids.device)
        return torch.cat([input_ids, y], dim=1)


def model():
    return Fixture(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )


def check_updated(before, net):
    params = list(net.parameters())
    if not all(torch.isfinite(p).all() for p in params):
        raise ValueError("Nonfinite parameter")
    if not any(not torch.equal(p, q) for p, q in zip(before, params)):
        raise ValueError("No update")


def check_commands():
    # Run each real argparse parser, then stop before loading a dataset, model or checkpoint.
    class Parsed(Exception):
        pass

    original = argparse.ArgumentParser.parse_args

    def parse(parser, *args, **kwargs):
        original(parser, *args, **kwargs)
        raise Parsed

    for row in catalogue().values():
        module = __import__(row["script"].removesuffix(".py"))
        with (
            patch.object(sys, "argv", command(row)[2:]),
            patch.object(argparse.ArgumentParser, "parse_args", parse),
        ):
            try:
                module.main()
            except Parsed:
                continue
            raise AssertionError("No CLI parser found")


def exercise():
    from continual_rlvr_engine import train_one_task, verify_gsm8k
    from jm_adam import JMAdam, merge_prior_v

    p = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    old = p.detach().clone()
    p.grad = torch.tensor([2.0, -3.0])
    v = {"p": torch.tensor([3.0, 1.0])}
    opt = JMAdam([p], lr=0.01, alpha=2.0, prior_v=v)
    opt.step(["p"])
    expected = old - 0.01 * p.grad / ((p.grad.square() + 2 * v["p"]).sqrt() + 1e-8)
    torch.testing.assert_close(p, expected)
    second = opt.export_v_hat([("p", p)])
    torch.testing.assert_close(second["p"], p.grad.square())
    for key, fn in (("max", torch.maximum), ("sum", torch.add)):
        torch.testing.assert_close(merge_prior_v(v, second, key)["p"], fn(v["p"], second["p"]))
    example = {"train": [{"gold": "7"}], "fmt": lambda x: "fixture", "verify": verify_gsm8k}
    for optimizer, algo in (
        ("jm_adam", "grpo"),
        ("adamw", "grpo"),
        ("ewc_adamw", "grpo"),
        ("sgd_m", "grpo"),
        ("jm_adam", "grpo_kl"),
        ("adamw", "rest_em"),
    ):
        net = model()
        theta = {n: p.detach().clone() for n, p in net.named_parameters()}
        priors = {n: torch.ones_like(p) * 1e-4 for n, p in theta.items()}
        second, rewards = train_one_task(
            net,
            TinyBatch(),
            example,
            algo=algo,
            opt_name=optimizer,
            lr=2e-5,
            steps=1,
            batch_prompts=2,
            group_size=2,
            micro_batch=2,
            v_prior=priors,
            theta_anchor=theta,
        )
        check_updated(list(theta.values()), net)
        if optimizer != "sgd_m":
            assert second and all(torch.all(v >= 0) for v in second.values())


if __name__ == "__main__":
    check_commands()
    exercise()
    print("Offline method tests and all command parsers passed.")

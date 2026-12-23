"""Independent Causal Prefix Baseline Model (PyTorch) + Unit Tests.

Matches H0-B requirements:
  - Same public input [B, T, 16] and output (op[B,T,5], tgt[B,T,4,2], value[B,T])
    as controller.py.
  - Compatible with controller.distribution() and controller.objective().
  - Can read ALL prior steps via strict causal self-attention (no peeking at future steps).
  - Includes forward, gradient, and future-masking invariance tests plus param count & timing.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def distribution(op: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Identical action distribution formula to H0-B/controller.py."""
    logp = op.log_softmax(-1)
    cond = logp[..., :4, None] + tgt.log_softmax(-1)
    return torch.cat((cond.flatten(-2), logp[..., 4:]), -1)


def objective(
    model: nn.Module,
    x: torch.Tensor,
    actions: torch.Tensor,
    success: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Identical terminal actor-critic objective to H0-B/controller.py."""
    op, tgt, value = model(x)
    logp = distribution(op, tgt)
    chosen = logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    residual = success[:, None] - value
    loss = (-chosen * residual.detach() + 0.5 * residual.square()) * mask
    return loss.sum(dim=1).mean(), logp


class CausalSelfAttentionBlock(nn.Module):
    """Minimal deterministic causal attention block (no dropout, explicit mask)."""

    def __init__(self, width: int, num_heads: int = 4) -> None:
        super().__init__()
        if width % num_heads != 0:
            raise ValueError("width must be divisible by num_heads")
        self.width = width
        self.num_heads = num_heads
        self.head_dim = width // num_heads

        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, c = h.shape
        x = self.ln1(h)
        qkv = self.qkv(x).reshape(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, T, H, D]
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones((t, t), dtype=torch.bool, device=h.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)

        h = h + self.proj(out)
        h = h + self.mlp(self.ln2(h))
        return h


class PrefixController(nn.Module):
    """Causal full-prefix baseline controller reading all elapsed steps in the task."""

    def __init__(
        self,
        width: int = 48,
        num_layers: int = 2,
        num_heads: int = 4,
        max_steps: int = 64,
    ) -> None:
        super().__init__()
        self.width = width
        self.max_steps = max_steps
        self.enc = nn.Linear(16, width)
        self.pos = nn.Embedding(max_steps, width)
        self.blocks = nn.ModuleList(
            [CausalSelfAttentionBlock(width, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(width)
        self.operation = nn.Linear(width, 5)
        self.target = nn.Linear(width, 8)
        self.value = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        if d != 16:
            raise ValueError(f"Expected input feature dim 16, got {d}")
        if t > self.max_steps:
            raise ValueError(f"Sequence length {t} exceeds max_steps {self.max_steps}")
        positions = torch.arange(t, device=x.device)
        h = self.enc(x) + self.pos(positions)[None, :, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        return (
            self.operation(h),
            self.target(h).reshape(b, t, 4, 2),
            self.value(h).squeeze(-1),
        )


def run_prefix_unit_tests(device: str = "cpu", width: int = 48, num_layers: int = 2) -> Dict[str, object]:
    """Run forward, backward gradient, future-masking invariance, and timing checks."""
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False

    torch.manual_seed(21508)
    model = PrefixController(width=width, num_layers=num_layers, num_heads=4).to(device)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())

    # 1. Forward & Objective test
    g = torch.Generator().manual_seed(2026)
    b, t = 16, 8
    x = torch.randn(b, t, 16, generator=g).to(device)
    actions = torch.randint(9, (b, t), generator=g).to(device)
    success = torch.randint(2, (b,), generator=g).float().to(device)
    mask = torch.ones_like(actions, dtype=torch.float32)

    op, tgt, val = model(x)
    assert op.shape == (b, t, 5), f"Unexpected op shape: {op.shape}"
    assert tgt.shape == (b, t, 4, 2), f"Unexpected tgt shape: {tgt.shape}"
    assert val.shape == (b, t), f"Unexpected val shape: {val.shape}"
    logp = distribution(op, tgt)
    assert logp.shape == (b, t, 9), f"Unexpected logp shape: {logp.shape}"

    # 2. Gradient test
    model.train()
    model.zero_grad(set_to_none=True)
    loss, _ = objective(model, x, actions, success, mask)
    loss.backward()

    grad_missing: List[str] = []
    grad_nonfinite: List[str] = []
    grad_norms: Dict[str, float] = {}
    for name, p in model.named_parameters():
        # Unused positional embeddings beyond t naturally have zero grad (still non-None)
        if p.grad is None:
            grad_missing.append(name)
        elif not torch.isfinite(p.grad).all():
            grad_nonfinite.append(name)
        else:
            grad_norms[name] = float(p.grad.detach().norm().item())

    # 3. Strict future-information masking test:
    # Keep prefix x[:, :k, :] identical and completely replace suffix x[:, k:, :].
    # Earlier logits (op, tgt, value, and action logp) for indices < k MUST be invariant.
    model.eval()
    mask_results: List[Dict[str, object]] = []
    with torch.no_grad():
        for k in [1, 2, 4, 6]:
            x_alt = x.clone()
            x_alt[:, k:, :] = torch.randn(b, t - k, 16, generator=g).to(device) * 10.0 + 3.0

            op1, tgt1, val1 = model(x)
            op2, tgt2, val2 = model(x_alt)
            logp1 = distribution(op1, tgt1)
            logp2 = distribution(op2, tgt2)

            max_op_diff = float((op1[:, :k] - op2[:, :k]).abs().max().item())
            max_tgt_diff = float((tgt1[:, :k] - tgt2[:, :k]).abs().max().item())
            max_val_diff = float((val1[:, :k] - val2[:, :k]).abs().max().item())
            max_logp_diff = float((logp1[:, :k] - logp2[:, :k]).abs().max().item())
            suffix_changed = float((logp1[:, k:] - logp2[:, k:]).abs().max().item())

            passed_k = (
                max_op_diff <= 1e-6
                and max_tgt_diff <= 1e-6
                and max_val_diff <= 1e-6
                and max_logp_diff <= 1e-6
                and suffix_changed > 1e-4
            )
            mask_results.append(
                {
                    "prefix_k": k,
                    "max_op_diff": max_op_diff,
                    "max_tgt_diff": max_tgt_diff,
                    "max_val_diff": max_val_diff,
                    "max_logp_diff": max_logp_diff,
                    "suffix_logp_max_diff": suffix_changed,
                    "passed": passed_k,
                }
            )

    # 4. Timing benchmark (forward + backward, 20 steps after 3 warmup steps)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        l, _ = objective(model, x, actions, success, mask)
        l.backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        l, _ = objective(model, x, actions, success, mask)
        l.backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    all_pass = (
        len(grad_missing) == 0
        and len(grad_nonfinite) == 0
        and all(bool(r["passed"]) for r in mask_results)
    )
    return {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "width": width,
        "num_layers": num_layers,
        "param_count": param_count,
        "initial_loss": float(loss.detach().item()),
        "grad_missing": grad_missing,
        "grad_nonfinite": grad_nonfinite,
        "future_mask_tests": mask_results,
        "timing_20_steps_sec": round(dt, 4),
        "sequences_per_sec_b16": round(20 * b / dt, 2),
        "all_passed": all_pass,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = run_prefix_unit_tests(device=args.device)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    if not report["all_passed"]:
        raise SystemExit("PrefixController unit tests FAILED")

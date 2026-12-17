"""The models the explorer can load, and how each is trained.

A model entry says which dataset kinds it accepts and builds an nn.Module for a dataset. Every
model is written so torch.fx.symbolic_trace can trace it (no data-dependent control flow), and
the transformer mirrors the module names of a Qwen3 decoder layer (input_layernorm, self_attn
with q/k/v/o_proj, post_attention_layernorm, mlp with gate/up/down_proj), so the graph view
looks like the real thing at a tiny size.

To add a model: write the nn.Module, then register it:

    @register("my_model", kinds=("points2d",), description="...")
    def build_my_model(ds: Dataset) -> nn.Module:
        return MyModel(num_classes=ds.num_classes)

Training is plain Adam on cross-entropy; the defaults per entry keep it to a few seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .datasets import Dataset

# ---------------------------------------------------------------------------- models


class LogisticRegression(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(2, num_classes)

    def forward(self, x):
        return self.linear(x)


class MLP(nn.Module):
    def __init__(self, num_classes: int, hidden: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(2, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.head(h)


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)

    def forward(self, x):
        return F.max_pool2d(F.relu(self.conv(x)), 2)


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.block1 = ConvBlock(1, 6)
        self.block2 = ConvBlock(6, 12)
        self.classifier = nn.Linear(12 * 3 * 3, num_classes)

    def forward(self, x):
        h = self.block2(self.block1(x))
        return self.classifier(h.flatten(1))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.input_layernorm = RMSNorm(dim)
        self.self_attn = Attention(dim, heads)
        self.post_attention_layernorm = RMSNorm(dim)
        self.mlp = SwiGLU(dim, hidden)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class TinyTransformer(nn.Module):
    """Bidirectional (no causal mask): every output position sees the whole input row."""

    def __init__(self, vocab: int, length: int, dim: int = 32, heads: int = 2, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.pos_embed = nn.Parameter(torch.randn(length, dim) * 0.1)
        self.layers = nn.ModuleList([DecoderLayer(dim, heads, hidden) for _ in range(layers)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens):
        x = self.embed_tokens(tokens) + self.pos_embed
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


# ---------------------------------------------------------------------------- registry


@dataclass
class ModelEntry:
    name: str
    kinds: tuple[str, ...]
    description: str
    build: Callable[[Dataset], nn.Module]
    steps: int
    lr: float
    batch: int | None  # None = full batch

    def info(self) -> dict:
        return {"name": self.name, "kinds": list(self.kinds), "description": self.description, "trainSteps": self.steps}


MODELS: dict[str, ModelEntry] = {}


def register(name: str, kinds: tuple[str, ...], description: str, steps: int = 500, lr: float = 0.01, batch: int | None = None):
    def deco(fn: Callable[[Dataset], nn.Module]):
        MODELS[name] = ModelEntry(name, kinds, description, fn, steps, lr, batch)
        return fn

    return deco


@register("logreg", ("points2d",), "Logistic regression: one Linear(2, C). Few enough weights to see every one.", steps=300, lr=0.05)
def _logreg(ds: Dataset) -> nn.Module:
    return LogisticRegression(ds.num_classes)


@register("mlp", ("points2d",), "MLP 2 → 16 → 16 → C with tanh.", steps=3000, lr=0.01)
def _mlp(ds: Dataset) -> nn.Module:
    return MLP(ds.num_classes)


@register("cnn", ("image",), "Two conv blocks (3 × 3 conv, ReLU, 2 × 2 max-pool) and a linear classifier.", steps=400, lr=0.01, batch=64)
def _cnn(ds: Dataset) -> nn.Module:
    return SmallCNN(ds.num_classes)


@register(
    "transformer",
    ("sequence",),
    "2 Qwen-style decoder layers (RMSNorm, 2-head attention, SwiGLU MLP), d = 32, no causal mask.",
    steps=1500,
    lr=0.003,
    batch=128,
)
def _transformer(ds: Dataset) -> nn.Module:
    return TinyTransformer(ds.extra["vocab"], ds.extra["length"])


# ---------------------------------------------------------------------------- loss and training


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy; sequence outputs [B, T, V] are averaged over every position."""
    if logits.dim() == 3:
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    return F.cross_entropy(logits, y)


def per_sample_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 3:
        return F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
    return F.cross_entropy(logits, y, reduction="none")


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float((logits.argmax(-1) == y).float().mean())


def train(model: nn.Module, ds: Dataset, entry: ModelEntry, seed: int, steps: int | None = None) -> list[float]:
    steps = entry.steps if steps is None else steps
    g = torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.Adam(model.parameters(), lr=entry.lr)
    x, y = ds.train.x, ds.train.y
    history = []
    model.train()
    for step in range(steps):
        if entry.batch:
            idx = torch.randint(0, len(y), (entry.batch,), generator=g)
            xb, yb = x[idx], y[idx]
        else:
            xb, yb = x, y
        loss = loss_fn(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, steps // 50) == 0 or step == steps - 1:
            history.append(float(loss.detach()))
    model.eval()
    return history

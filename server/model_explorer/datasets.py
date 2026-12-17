"""Small datasets generated in code (no downloads), so every model trains in seconds on a CPU.

Each dataset has a `kind` that tells the browser how to draw a sample:
  points2d  x is a point (x1, x2), y a class           (moons, circles, spirals, xor)
  image     x is a 1 × H × W image in [0, 1], y a class (shapes)
  sequence  x is a row of tokens, y the target tokens   (sort, reverse)

All generators are seeded, so a (dataset, seed) pair always gives the same samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch


@dataclass
class Split:
    x: torch.Tensor
    y: torch.Tensor


@dataclass
class Dataset:
    name: str
    kind: str  # points2d | image | sequence
    description: str
    num_classes: int
    class_names: list[str]
    train: Split
    test: Split
    extra: dict = field(default_factory=dict)

    def split(self, name: str) -> Split:
        if name not in ("train", "test"):
            raise KeyError(f"unknown split {name!r}")
        return self.train if name == "train" else self.test

    def info(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "numClasses": self.num_classes,
            "classNames": self.class_names,
            "inputShape": list(self.train.x.shape[1:]),
            "sizes": {"train": len(self.train.y), "test": len(self.test.y)},
            **self.extra,
        }


def _split(x: torch.Tensor, y: torch.Tensor, n_test: int) -> tuple[Split, Split]:
    return Split(x[n_test:], y[n_test:]), Split(x[:n_test], y[:n_test])


def _standardise(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(0)) / x.std(0)


# ---------------------------------------------------------------------------- 2-D points


def moons(seed: int = 0, n: int = 600, noise: float = 0.15) -> Dataset:
    g = torch.Generator().manual_seed(seed)
    half = n // 2
    t = torch.rand(n, generator=g) * math.pi
    outer = torch.stack([torch.cos(t[:half]), torch.sin(t[:half])], 1)
    inner = torch.stack([1 - torch.cos(t[half:]), 0.5 - torch.sin(t[half:])], 1)
    x = torch.cat([outer, inner]) + noise * torch.randn(n, 2, generator=g)
    y = torch.cat([torch.zeros(half), torch.ones(n - half)]).long()
    perm = torch.randperm(n, generator=g)
    tr, te = _split(_standardise(x[perm]), y[perm], n // 4)
    return Dataset("moons", "points2d", "Two interleaved half circles with Gaussian noise (σ = 0.15).", 2, ["upper", "lower"], tr, te)


def circles(seed: int = 0, n: int = 600, noise: float = 0.08) -> Dataset:
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(n, generator=g) * 2 * math.pi
    y = (torch.rand(n, generator=g) < 0.5).long()
    r = torch.where(y == 1, 0.5, 1.0)
    x = torch.stack([r * torch.cos(t), r * torch.sin(t)], 1) + noise * torch.randn(n, 2, generator=g)
    tr, te = _split(_standardise(x), y, n // 4)
    return Dataset("circles", "points2d", "An inner and an outer circle (radii 0.5 and 1, noise σ = 0.08).", 2, ["outer", "inner"], tr, te)


def spirals(seed: int = 0, n: int = 750, noise: float = 0.12) -> Dataset:
    g = torch.Generator().manual_seed(seed)
    k = 3
    y = torch.arange(n) % k
    t = torch.rand(n, generator=g) * 1.0 + 0.15
    ang = t * 2.6 * math.pi + y * (2 * math.pi / k)
    x = torch.stack([t * torch.cos(ang), t * torch.sin(ang)], 1) + noise * t[:, None] * torch.randn(n, 2, generator=g)
    perm = torch.randperm(n, generator=g)
    tr, te = _split(_standardise(x[perm]), y[perm].long(), n // 4)
    return Dataset("spirals", "points2d", "Three interleaved spiral arms.", 3, ["arm 0", "arm 1", "arm 2"], tr, te)


def xor(seed: int = 0, n: int = 600, noise: float = 0.35) -> Dataset:
    g = torch.Generator().manual_seed(seed)
    c = torch.randint(0, 4, (n,), generator=g)
    centres = torch.tensor([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]])
    x = centres[c] + noise * torch.randn(n, 2, generator=g)
    y = (c >= 2).long()
    tr, te = _split(_standardise(x), y, n // 4)
    return Dataset("xor", "points2d", "Four Gaussian blobs; opposite corners share a class.", 2, ["same sign", "opposite sign"], tr, te)


# ---------------------------------------------------------------------------- images

SHAPES = ["h-bar", "v-bar", "cross", "square"]


def shapes(seed: int = 0, n: int = 1600, size: int = 12, noise: float = 0.15) -> Dataset:
    """12 × 12 grey images of one of four shapes at a random place and size, plus pixel noise."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(n, 1, size, size)
    y = torch.randint(0, len(SHAPES), (n,), generator=g)
    for i in range(n):
        s = int(torch.randint(4, 8, (1,), generator=g))
        r0 = int(torch.randint(0, size - s + 1, (1,), generator=g))
        c0 = int(torch.randint(0, size - s + 1, (1,), generator=g))
        img = x[i, 0]
        mid_r, mid_c = r0 + s // 2, c0 + s // 2
        k = int(y[i])
        if k == 0:
            img[mid_r, c0 : c0 + s] = 1
        elif k == 1:
            img[r0 : r0 + s, mid_c] = 1
        elif k == 2:
            img[mid_r, c0 : c0 + s] = 1
            img[r0 : r0 + s, mid_c] = 1
        else:
            img[r0, c0 : c0 + s] = 1
            img[r0 + s - 1, c0 : c0 + s] = 1
            img[r0 : r0 + s, c0] = 1
            img[r0 : r0 + s, c0 + s - 1] = 1
    x = (x + noise * torch.randn(x.shape, generator=g)).clamp(0, 1)
    tr, te = _split(x, y, n // 5)
    return Dataset("shapes", "image", "12 × 12 images of a horizontal bar, vertical bar, cross or square, with noise.", 4, SHAPES, tr, te)


# ---------------------------------------------------------------------------- sequences


def _sequence(name: str, desc: str, target: Callable[[torch.Tensor], torch.Tensor], seed: int, n: int, length: int, vocab: int) -> Dataset:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (n, length), generator=g)
    y = target(x)
    tr, te = _split(x, y, n // 8)
    return Dataset(name, "sequence", desc, vocab, [str(i) for i in range(vocab)], tr, te, {"length": length, "vocab": vocab})


def sort(seed: int = 0, n: int = 8000, length: int = 6, vocab: int = 10) -> Dataset:
    return _sequence("sort", "Rows of 6 digits; the target is the same digits in ascending order.", lambda x: x.sort(1).values, seed, n, length, vocab)


def reverse(seed: int = 0, n: int = 8000, length: int = 6, vocab: int = 10) -> Dataset:
    return _sequence("reverse", "Rows of 6 digits; the target is the row reversed.", lambda x: x.flip(1), seed, n, length, vocab)


DATASETS: dict[str, Callable[..., Dataset]] = {
    "moons": moons,
    "circles": circles,
    "spirals": spirals,
    "xor": xor,
    "shapes": shapes,
    "sort": sort,
    "reverse": reverse,
}

KINDS = {"moons": "points2d", "circles": "points2d", "spirals": "points2d", "xor": "points2d", "shapes": "image", "sort": "sequence", "reverse": "sequence"}

_cache: dict[tuple[str, int], Dataset] = {}


def load(name: str, seed: int = 0) -> Dataset:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    key = (name, seed)
    if key not in _cache:
        _cache[key] = DATASETS[name](seed=seed)
    return _cache[key]

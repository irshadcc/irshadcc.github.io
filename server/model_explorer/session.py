"""A loaded model: the network trained on one dataset, its FX trace, and what the browser asks of it.

A session never changes its weights after training. Every request that moves a parameter
passes the new values as overrides; they are written into the weights under the session's lock
and restored before the lock is released, so concurrent requests see the trained model.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.fx
import torch.nn as nn
from torch.func import functional_call, vmap

from . import datasets, zoo
from .fx_graph import graph_json, trace


def cache_dir() -> Path:
    d = Path(os.environ.get("MODEL_EXPLORER_CACHE", Path.home() / ".cache" / "model-explorer"))
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Override:
    param: str
    index: int  # flat index into the parameter
    value: float


@dataclass
class Session:
    id: str
    entry: zoo.ModelEntry
    ds: datasets.Dataset
    model: nn.Module
    gm: torch.fx.GraphModule
    seed: int
    steps: int
    history: list[float]
    lock: threading.Lock = field(default_factory=threading.Lock)
    _graph: dict | None = None

    # ------------------------------------------------------------------ info

    def metrics(self) -> dict:
        out = {}
        with torch.inference_mode():
            for split in ("train", "test"):
                s = self.ds.split(split)
                logits = self.model(s.x)
                out[split] = {"loss": float(zoo.loss_fn(logits, s.y)), "accuracy": zoo.accuracy(logits, s.y)}
        return out

    def info(self) -> dict:
        return {
            "id": self.id,
            "model": self.entry.info(),
            "dataset": self.ds.info(),
            "seed": self.seed,
            "trainSteps": self.steps,
            "trainHistory": self.history,
            "metrics": self.metrics(),
            "numParams": sum(p.numel() for p in self.model.parameters()),
        }

    def graph(self) -> dict:
        if self._graph is None:
            self._graph = graph_json(self.model, self.gm, self.ds.train.x[:1])
        return self._graph

    def param(self, name: str) -> torch.nn.Parameter:
        params = dict(self.model.named_parameters())
        if name not in params:
            raise KeyError(f"no parameter {name!r}")
        return params[name]

    def param_view(self, name: str) -> dict:
        """The parameter as a 2-D matrix: rows = first dim, columns = the rest flattened."""
        p = self.param(name).detach()
        shape = list(p.shape)
        if p.dim() == 0:
            view = p.reshape(1, 1)
        elif p.dim() == 1:
            view = p.reshape(1, -1)
        else:
            view = p.reshape(p.shape[0], -1)
        return {
            "name": name,
            "shape": shape,
            "rows": view.shape[0],
            "cols": view.shape[1],
            "values": [round(v, 6) for v in view.reshape(-1).tolist()],
            "std": float(p.std()) if p.numel() > 1 else 0.0,
            "min": float(p.min()),
            "max": float(p.max()),
        }

    def samples(self, split: str, offset: int, limit: int) -> dict:
        s = self.ds.split(split)
        n = len(s.y)
        sl = slice(offset, min(n, offset + limit))
        with torch.inference_mode():
            logits = self.model(s.x[sl])
            losses = zoo.per_sample_loss(logits, s.y[sl])
        pred = logits.argmax(-1)
        return {
            "split": split,
            "total": n,
            "offset": offset,
            "items": [
                {
                    "index": offset + i,
                    "x": _round(s.x[offset + i]),
                    "y": s.y[offset + i].tolist(),
                    "pred": pred[i].tolist(),
                    "loss": round(float(losses[i]), 5),
                }
                for i in range(sl.stop - sl.start)
            ],
        }

    # ------------------------------------------------------------------ overrides

    @contextlib.contextmanager
    def overridden(self, overrides: list[Override]):
        """Write the override values into the weights; restore them on exit. Hold self.lock."""
        saved = []
        try:
            with torch.no_grad():
                for o in overrides:
                    flat = self.param(o.param).view(-1)
                    if not 0 <= o.index < flat.numel():
                        raise IndexError(f"index {o.index} out of range for {o.param} ({flat.numel()} values)")
                    saved.append((flat, o.index, float(flat[o.index])))
                    flat[o.index] = o.value
            yield
        finally:
            with torch.no_grad():
                for flat, i, v in reversed(saved):
                    flat[i] = v

    # ------------------------------------------------------------------ loss surface

    def surface(
        self,
        x: Override,
        y: Override,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        steps: int,
        split: str,
        sample: int | None,
        max_samples: int,
    ) -> dict:
        """Loss on a steps × steps grid of values of two scalar parameters, all others fixed.

        z[j][i] is the loss with parameter x at xs[i] and parameter y at ys[j]. The loss is the
        mean cross-entropy over the split (its first max_samples) or over one sample.
        """
        if x.param == y.param and x.index == y.index:
            raise ValueError("the two axes must be different parameters")
        s = self.ds.split(split)
        if sample is not None:
            X, Y = s.x[sample : sample + 1], s.y[sample : sample + 1]
        else:
            X, Y = s.x[:max_samples], s.y[:max_samples]
        xs = torch.linspace(x_range[0], x_range[1], steps)
        ys = torch.linspace(y_range[0], y_range[1], steps)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        a, b = gx.reshape(-1), gy.reshape(-1)
        t0 = time.perf_counter()
        with self.lock:
            try:
                z = self._surface_vmap(x, y, a, b, X, Y)
                method = "vmap"
            except Exception:  # noqa: BLE001 - some ops have no batching rule; loop instead
                z = self._surface_loop(x, y, a, b, X, Y)
                method = "loop"
            px = float(self.param(x.param).view(-1)[x.index])
            py = float(self.param(y.param).view(-1)[y.index])
            with torch.inference_mode():
                centre = float(zoo.loss_fn(self.model(X), Y))
        z = z.reshape(steps, steps)
        return {
            "xs": xs.tolist(),
            "ys": ys.tolist(),
            "z": [[round(v, 6) for v in row] for row in z.tolist()],
            "trained": {"x": px, "y": py, "loss": centre},
            "samples": int(len(Y)),
            "method": method,
            "ms": round(1000 * (time.perf_counter() - t0), 1),
        }

    def _surface_vmap(self, x: Override, y: Override, a, b, X, Y, chunk: int = 256) -> torch.Tensor:
        params = {k: v.detach() for k, v in self.model.named_parameters()}
        buffers = {k: v.detach() for k, v in self.model.named_buffers()}
        ex = torch.zeros_like(params[x.param]).view(-1)
        ex[x.index] = 1
        ex = ex.view_as(params[x.param])
        ey = torch.zeros_like(params[y.param]).view(-1)
        ey[y.index] = 1
        ey = ey.view_as(params[y.param])
        x0 = params[x.param].view(-1)[x.index]
        y0 = params[y.param].view(-1)[y.index]

        def loss_at(va, vb):
            p = dict(params)
            p[x.param] = p[x.param] + (va - x0) * ex
            p[y.param] = p[y.param] + (vb - y0) * ey
            return zoo.loss_fn(functional_call(self.model, (p, buffers), (X,)), Y)

        f = vmap(loss_at)
        with torch.no_grad():
            return torch.cat([f(a[i : i + chunk], b[i : i + chunk]) for i in range(0, len(a), chunk)])

    def _surface_loop(self, x: Override, y: Override, a, b, X, Y) -> torch.Tensor:
        fx = self.param(x.param).view(-1)
        fy = self.param(y.param).view(-1)
        x0, y0 = float(fx[x.index]), float(fy[y.index])
        out = torch.empty(len(a))
        try:
            with torch.no_grad():
                for k in range(len(a)):
                    fx[x.index] = a[k]
                    fy[y.index] = b[k]
                    out[k] = zoo.loss_fn(self.model(X), Y)
        finally:
            with torch.no_grad():
                fx[x.index] = x0
                fy[y.index] = y0
        return out

    # ------------------------------------------------------------------ one input

    def evaluate(self, split: str, sample: int, overrides: list[Override], nodes: list[str], field: bool) -> dict:
        """The model's output and loss on one input, trained and with overrides, plus the values
        of the requested graph nodes (an Interpreter run), the split's loss and accuracy with
        the overrides, and, for 2-D points, the class probabilities over the input plane."""
        s = self.ds.split(split)
        X, Y = s.x[sample : sample + 1], s.y[sample : sample + 1]
        with self.lock:
            base = self._run(X, Y, nodes)
            with self.overridden(overrides):
                cur = self._run(X, Y, nodes)
                with torch.inference_mode():
                    logits = self.model(s.x)
                    split_metrics = {"loss": float(zoo.loss_fn(logits, s.y)), "accuracy": zoo.accuracy(logits, s.y)}
                    fld = self._field() if field and self.ds.kind == "points2d" else None
        return {
            "sample": {"index": sample, "x": _round(X[0]), "y": Y[0].tolist()},
            "base": base,
            "current": cur,
            "split": split_metrics,
            "field": fld,
        }

    def _run(self, X, Y, nodes: list[str]) -> dict:
        want = set(nodes)
        captured: dict[str, torch.Tensor] = {}

        class Capture(torch.fx.Interpreter):
            def run_node(self, n):
                out = super().run_node(n)
                if n.name in want and isinstance(out, torch.Tensor):
                    captured[n.name] = out.detach()
                return out

        with torch.inference_mode():
            logits = Capture(self.gm).run(X)
            probs = torch.softmax(logits, -1)[0]
            loss = float(zoo.loss_fn(logits, Y))
        return {
            "loss": loss,
            "probs": _round(probs, 5),
            "pred": logits.argmax(-1)[0].tolist(),
            "activations": {k: _matrix(v) for k, v in captured.items()},
        }

    def _field(self, n: int = 64) -> dict:
        x = self.ds.train.x
        lo, hi = x.min(0).values - 0.3, x.max(0).values + 0.3
        xs = torch.linspace(float(lo[0]), float(hi[0]), n)
        ys = torch.linspace(float(lo[1]), float(hi[1]), n)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)
        probs = torch.softmax(self.model(pts), -1)
        return {
            "n": n,
            "xRange": [float(xs[0]), float(xs[-1])],
            "yRange": [float(ys[0]), float(ys[-1])],
            "probs": _round(probs.reshape(-1), 4),
        }


def _round(t: torch.Tensor, nd: int = 4):
    if t.dtype in (torch.int64, torch.int32, torch.bool):
        return t.tolist()
    return torch.round(t.float(), decimals=nd).tolist()


def _matrix(t: torch.Tensor, max_rows: int = 64, max_cols: int = 64) -> dict:
    """An activation (batch of one) as a 2-D matrix: the last dim as columns, the rest as rows."""
    shape = list(t.shape)
    v = t[0] if t.dim() >= 1 and t.shape[0] == 1 else t
    if v.dim() == 0:
        v = v.reshape(1, 1)
    elif v.dim() == 1:
        v = v.reshape(1, -1)
    else:
        v = v.reshape(-1, v.shape[-1])
    rows, cols = v.shape
    v = v[:max_rows, :max_cols].float()
    return {
        "shape": shape,
        "rows": rows,
        "cols": cols,
        "values": _round(v, 5),
        "min": float(v.min()),
        "max": float(v.max()),
    }


# ---------------------------------------------------------------------------- loading

_sessions: dict[str, Session] = {}
_load_lock = threading.Lock()


def load(model: str, dataset: str, seed: int = 0, steps: int | None = None, checkpoint: str | None = None) -> Session:
    if model not in zoo.MODELS:
        raise KeyError(f"unknown model {model!r}; choose from {sorted(zoo.MODELS)}")
    entry = zoo.MODELS[model]
    ds = datasets.load(dataset, seed)
    if ds.kind not in entry.kinds:
        raise ValueError(f"{model} takes {'/'.join(entry.kinds)} data; {dataset} is {ds.kind}")
    steps = entry.steps if steps is None else steps
    sid = f"{model}-{dataset}-s{seed}-t{steps}" + ("-ckpt" if checkpoint else "")
    with _load_lock:
        if sid in _sessions:
            return _sessions[sid]
        torch.manual_seed(seed)
        net = entry.build(ds)
        history: list[float] = []
        cached = cache_dir() / f"{sid}.pt"
        if checkpoint:
            net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        elif cached.exists():
            blob = torch.load(cached, map_location="cpu")
            net.load_state_dict(blob["state"])
            history = blob["history"]
        else:
            history = zoo.train(net, ds, entry, seed, steps)
            torch.save({"state": net.state_dict(), "history": history}, cached)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        sess = Session(sid, entry, ds, net, trace(net), seed, steps, history)
        _sessions[sid] = sess
        return sess


def get(sid: str) -> Session:
    if sid not in _sessions:
        raise KeyError(f"no session {sid!r}; POST /api/sessions first")
    return _sessions[sid]

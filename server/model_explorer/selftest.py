"""Checks for the model explorer server, run without HTTP:  python -m model_explorer.selftest

For every model × dataset pair it loads the session and checks that
  - training reached a sensible test accuracy,
  - the FX graph has every parameter's reader and each node's scope is a known module,
  - the vmap surface equals the loop surface and, at the trained values, the plain loss,
  - overrides change the output and are restored afterwards.
"""

from __future__ import annotations

import time

import torch

from . import session, zoo
from .session import Override

PAIRS = [
    ("logreg", "moons", 0.80),
    ("mlp", "moons", 0.95),
    ("mlp", "circles", 0.95),
    ("mlp", "spirals", 0.80),
    ("mlp", "xor", 0.90),
    ("cnn", "shapes", 0.90),
    ("transformer", "reverse", 0.95),
    ("transformer", "sort", 0.80),
]


def check(model: str, dataset: str, min_acc: float) -> None:
    t0 = time.perf_counter()
    s = session.load(model, dataset)
    info = s.info()
    acc = info["metrics"]["test"]["accuracy"]
    assert acc >= min_acc, f"{model}/{dataset}: test accuracy {acc:.3f} < {min_acc}"

    g = s.graph()
    paths = {m["path"] for m in g["modules"]}
    for n in g["nodes"]:
        assert n["scope"] in paths, f"scope {n['scope']!r} of {n['name']} not a module"
    read = {p for n in g["nodes"] for p in n["params"]}
    missing = {p["name"] for p in g["parameters"]} - read
    assert not missing, f"parameters read by no node: {missing}"

    # Two weights of the largest matrix, then compare vmap vs loop on a small grid.
    big = max(g["parameters"], key=lambda p: p["numel"])
    x = Override(big["name"], 0, 0.0)
    y = Override(big["name"], big["numel"] - 1, 0.0)
    xv = float(s.param(x.param).view(-1)[x.index])
    yv = float(s.param(y.param).view(-1)[y.index])
    X, Y = s.ds.train.x[:256], s.ds.train.y[:256]
    a = torch.tensor([xv, xv + 0.5, xv - 1.0])
    b = torch.tensor([yv, yv - 0.5, yv + 1.0])
    with s.lock:
        zv = s._surface_vmap(x, y, a, b, X, Y)
        zl = s._surface_loop(x, y, a, b, X, Y)
        with torch.inference_mode():
            plain = float(zoo.loss_fn(s.model(X), Y))
    assert torch.allclose(zv, zl, atol=1e-5), f"vmap {zv} vs loop {zl}"
    assert abs(float(zl[0]) - plain) < 1e-5, f"surface at trained values {float(zl[0])} vs loss {plain}"
    assert float(s.param(x.param).view(-1)[x.index]) == xv, "loop did not restore the weight"

    surf = s.surface(x, y, (xv - 1, xv + 1), (yv - 1, yv + 1), 9, "train", None, 256)
    assert surf["method"] == "vmap", f"{model}: surface fell back to {surf['method']}"
    assert abs(surf["z"][4][4] - plain) < 1e-4, "grid centre is not the trained loss"

    node = next(n["name"] for n in g["nodes"] if n["op"] == "call_module")
    ev = s.evaluate("test", 0, [Override(x.param, x.index, xv + 3.0)], [node], True)
    split_loss = info["metrics"]["test"]["loss"]
    assert abs(ev["split"]["loss"] - split_loss) > 1e-6, "override did not change the split loss"
    assert node in ev["current"]["activations"]
    assert float(s.param(x.param).view(-1)[x.index]) == xv, "override was not restored"
    print(
        f"ok  {model:12s} {dataset:8s} test acc {acc:.3f}  nodes {len(g['nodes']):3d}  "
        f"params {info['numParams']:6d}  surface 9×9 {surf['ms']:7.1f} ms  ({time.perf_counter() - t0:.1f} s)"
    )


if __name__ == "__main__":
    for m, d, a in PAIRS:
        check(m, d, a)
    print("all checks passed")

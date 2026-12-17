"""A torch.fx graph as JSON for the browser.

symbolic_trace gives a flat list of nodes. For the graph view each node also needs:
  scope   the module it runs inside ("layers.0.self_attn"), from node.meta["nn_module_stack"];
          a call_module node (a leaf module such as a Linear) sits in its parent's scope
  module  for call_module, the leaf module it calls ("layers.0.self_attn.q_proj")
  shape   the shape of its output, from ShapeProp on one example batch
  params  the parameters it reads: the leaf module's own parameters, or a get_attr target
and the module tree with classes and parameter counts, so boxes can be drawn and labelled.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.fx
import torch.nn as nn
from torch.fx.passes.shape_prop import ShapeProp


def trace(model: nn.Module) -> torch.fx.GraphModule:
    return torch.fx.symbolic_trace(model)


def _target_name(node: torch.fx.Node) -> str:
    t = node.target
    if isinstance(t, str):
        return t
    name = getattr(t, "__name__", str(t))
    module = getattr(t, "__module__", None) or ""
    if module in ("_operator", "operator"):
        return f"operator.{name}"
    if module.startswith("torch.nn.functional"):
        return f"F.{name}"
    if module.startswith("torch"):
        return f"torch.{name}"
    if not module:
        return f"torch.{name}"
    return f"{module}.{name}"


_OP_LABELS = {"add": "+", "iadd": "+", "mul": "×", "imul": "×", "sub": "−", "truediv": "÷", "matmul": "@", "getitem": "[ ]"}


def _label(node: torch.fx.Node, modules: dict[str, nn.Module]) -> str:
    if node.op == "call_module":
        return type(modules[node.target]).__name__
    if node.op in ("call_function", "call_method"):
        name = node.target if isinstance(node.target, str) else getattr(node.target, "__name__", str(node.target))
        return _OP_LABELS.get(name, name)
    return str(node.target)


def _flat_inputs(args: Any) -> list[str]:
    out: list[str] = []

    def visit(a):
        if isinstance(a, torch.fx.Node):
            out.append(a.name)
        elif isinstance(a, (list, tuple)):
            for b in a:
                visit(b)
        elif isinstance(a, dict):
            for b in a.values():
                visit(b)

    visit(args)
    return out


def _const_args(node: torch.fx.Node) -> str:
    """The non-tensor arguments, as short text (dims, scales), for the card subtitle."""

    def fmt(a):
        if isinstance(a, torch.fx.Node):
            return a.name
        if isinstance(a, float):
            return f"{a:.4g}"
        if isinstance(a, (list, tuple)):
            return "(" + ", ".join(fmt(b) for b in a) + ")"
        return repr(a)

    parts = [fmt(a) for a in node.args]
    parts += [f"{k}={fmt(v)}" for k, v in node.kwargs.items()]
    s = ", ".join(parts)
    return s if len(s) <= 60 else s[:57] + "…"


def _shape(meta: Any) -> Any:
    if meta is None:
        return None
    if hasattr(meta, "shape"):
        return list(meta.shape)
    if isinstance(meta, (list, tuple)):
        return [_shape(m) for m in meta]
    return None


def graph_json(model: nn.Module, gm: torch.fx.GraphModule, example: torch.Tensor) -> dict:
    ShapeProp(gm).propagate(example)
    modules = dict(model.named_modules())
    param_names = {n for n, _ in model.named_parameters()}

    nodes = []
    used_modules: set[str] = set()
    for node in gm.graph.nodes:
        stack = node.meta.get("nn_module_stack") or {}
        paths = [v[0] for v in stack.values()]
        module = None
        params: list[str] = []
        if node.op == "call_module":
            module = node.target
            scope = paths[-2] if len(paths) >= 2 else ""
            params = [f"{module}.{n}" for n, _ in modules[module].named_parameters(recurse=True)]
        else:
            scope = paths[-1] if paths else ""
            if node.op == "get_attr" and node.target in param_names:
                params = [node.target]
        for p in paths:
            used_modules.add(p)
        tm = node.meta.get("tensor_meta")
        nodes.append(
            {
                "name": node.name,
                "op": node.op,
                "target": _target_name(node),
                "label": _label(node, modules),
                "scope": scope,
                "module": module,
                "inputs": _flat_inputs((node.args, node.kwargs)),
                "args": _const_args(node) if node.op in ("call_function", "call_method") else "",
                "shape": _shape(tm),
                "dtype": str(tm.dtype).replace("torch.", "") if hasattr(tm, "dtype") else None,
                "params": params,
            }
        )

    # Every ancestor of a used module is a box too ("layers" around "layers.0").
    for p in list(used_modules):
        parts = p.split(".")
        for i in range(1, len(parts)):
            used_modules.add(".".join(parts[:i]))
    mod_list = [
        {
            "path": "",
            "cls": type(model).__name__,
            "parent": None,
            "numParams": sum(p.numel() for p in model.parameters()),
        }
    ]
    for path in sorted(used_modules, key=lambda s: (s.count("."), s)):
        if path not in modules:
            continue
        m = modules[path]
        mod_list.append(
            {
                "path": path,
                "cls": type(m).__name__,
                "parent": path.rsplit(".", 1)[0] if "." in path else "",
                "numParams": sum(p.numel() for p in m.parameters()),
            }
        )

    parameters = [
        {
            "name": n,
            "shape": list(p.shape),
            "numel": p.numel(),
            "mean": float(p.mean()),
            "std": float(p.std()) if p.numel() > 1 else 0.0,
            "min": float(p.min()),
            "max": float(p.max()),
        }
        for n, p in model.named_parameters()
    ]
    return {"nodes": nodes, "modules": mod_list, "parameters": parameters, "code": gm.code.strip()}

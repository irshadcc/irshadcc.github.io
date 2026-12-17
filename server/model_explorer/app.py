"""FastAPI server for the model explorer (src/lib/model-explorer).

Run from the server/ folder:
    uvicorn model_explorer.app:app --port 8000

Endpoints (all JSON):
  GET  /api/catalog                         models and datasets, and which go together
  POST /api/sessions                        load (train or read from cache) a model on a dataset
  GET  /api/sessions/{id}                   metrics, training curve
  GET  /api/sessions/{id}/graph             the FX graph: nodes, module tree, parameters, code
  GET  /api/sessions/{id}/parameters/{name} one parameter as a 2-D matrix of values
  GET  /api/sessions/{id}/samples           inputs of a split, with target, prediction and loss
  POST /api/sessions/{id}/surface           loss over a grid of two scalar parameters
  POST /api/sessions/{id}/evaluate          one input's output with parameter overrides
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import datasets, session, zoo

app = FastAPI(title="Model explorer", version="0.1.0")
# The Astro dev server (localhost:4321) and the built site call this from the browser.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class LoadRequest(BaseModel):
    model: str
    dataset: str
    seed: int = 0
    steps: int | None = Field(None, ge=0, le=20000, description="training steps; 0 = untrained")
    checkpoint: str | None = Field(None, description="path to a state_dict to load instead of training")


class ParamRef(BaseModel):
    param: str
    index: int = Field(ge=0, description="flat index into the parameter")


class OverrideIn(ParamRef):
    value: float


class SurfaceRequest(BaseModel):
    x: ParamRef
    y: ParamRef
    xRange: tuple[float, float] | None = None
    yRange: tuple[float, float] | None = None
    span: float = Field(2.0, gt=0, description="half-width around the trained value when a range is not given")
    steps: int = Field(41, ge=3, le=121)
    split: str = "train"
    sample: int | None = Field(None, description="one input's loss instead of the split's mean")
    maxSamples: int = Field(512, ge=1, le=20000)


class EvaluateRequest(BaseModel):
    split: str = "test"
    sample: int = Field(0, ge=0)
    overrides: list[OverrideIn] = []
    nodes: list[str] = []
    field: bool = True


def _sess(sid: str) -> session.Session:
    try:
        return session.get(sid)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/api/catalog")
def catalog():
    return {
        "models": [m.info() for m in zoo.MODELS.values()],
        "datasets": [{"name": n, "kind": datasets.KINDS[n]} for n in datasets.DATASETS],
    }


@app.post("/api/sessions")
def load(req: LoadRequest):
    try:
        s = session.load(req.model, req.dataset, req.seed, req.steps, req.checkpoint)
    except (KeyError, ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e)) from e
    return s.info()


@app.get("/api/sessions/{sid}")
def info(sid: str):
    return _sess(sid).info()


@app.get("/api/sessions/{sid}/graph")
def graph(sid: str):
    return _sess(sid).graph()


@app.get("/api/sessions/{sid}/parameters/{name}")
def parameter(sid: str, name: str):
    try:
        return _sess(sid).param_view(name)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/api/sessions/{sid}/samples")
def samples(sid: str, split: str = "test", offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=2000)):
    try:
        return _sess(sid).samples(split, offset, limit)
    except KeyError as e:
        raise HTTPException(400, str(e)) from e


def _range(s: session.Session, ref: ParamRef, given, span: float) -> tuple[float, float]:
    if given is not None:
        return given
    v = float(s.param(ref.param).view(-1)[ref.index])
    return (v - span, v + span)


@app.post("/api/sessions/{sid}/surface")
def surface(sid: str, req: SurfaceRequest):
    s = _sess(sid)
    try:
        xr = _range(s, req.x, req.xRange, req.span)
        yr = _range(s, req.y, req.yRange, req.span)
        return s.surface(
            session.Override(req.x.param, req.x.index, 0.0),
            session.Override(req.y.param, req.y.index, 0.0),
            xr,
            yr,
            req.steps,
            req.split,
            req.sample,
            req.maxSamples,
        )
    except (KeyError, IndexError, ValueError) as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/sessions/{sid}/evaluate")
def evaluate(sid: str, req: EvaluateRequest):
    s = _sess(sid)
    try:
        return s.evaluate(
            req.split,
            req.sample,
            [session.Override(o.param, o.index, o.value) for o in req.overrides],
            req.nodes,
            req.field,
        )
    except (KeyError, IndexError, ValueError) as e:
        raise HTTPException(400, str(e)) from e

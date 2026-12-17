# Model explorer server

A FastAPI server for the model explorer (`src/lib/model-explorer`, demo at `/demo/model-explorer`).
It loads a small PyTorch model trained on a dataset, returns the model's `torch.fx` graph, and
computes the loss over a grid of values of two scalar weights. It also runs one input through the
model with weights moved.

## Run

```sh
./server/run.sh            # creates server/.venv, installs requirements, starts on 127.0.0.1:8000
```

`run.sh` passes extra arguments to uvicorn (`./server/run.sh --reload`), reads `HOST`, `PORT`
and `PYTHON` from the environment, and runs the self-test with `./server/run.sh selftest`. Set
`USE_SYSTEM_PYTHON=1` to use an existing env with torch instead of the venv. To do it by hand:

```sh
cd server
python -m venv .venv && . .venv/bin/activate   # or use an existing env with torch
pip install -r requirements.txt
uvicorn model_explorer.app:app --port 8000
```

Then open the dev site (`npm run dev`) at `/demo/model-explorer`. The page talks to
`http://127.0.0.1:8000` by default; you can change this in the page's Server field.

The first load of a model trains it (from under a second to about 8 s on a laptop CPU). The
weights are then cached in `~/.cache/model-explorer` (set `MODEL_EXPLORER_CACHE` to change this).
Delete that folder after changing a model or its training settings.

Check everything without HTTP:

```sh
python -m model_explorer.selftest
```

For every model and dataset pair, this checks test accuracy, that every parameter has a reader
in the FX graph, that the batched (`vmap`) surface equals a plain loop and the plain loss at the
trained values, and that overrides change the loss and are restored afterwards.

## Models and datasets

| Model | Data | What it is |
| --- | --- | --- |
| `logreg` | 2-D points | `Linear(2, C)` |
| `mlp` | 2-D points | 2 → 16 → 16 → C, tanh |
| `cnn` | images | two 3 × 3 conv + ReLU + max-pool blocks, linear classifier |
| `transformer` | sequences | 2 Qwen-style decoder layers (RMSNorm, 2-head attention, SwiGLU), d = 32, no causal mask |

Datasets (all generated in code, seeded): `moons`, `circles`, `spirals` (3 classes), `xor`;
`shapes` (12 × 12 images of four shapes); `sort` and `reverse` (rows of 6 digits).

To add a model, register it in `model_explorer/zoo.py`. To add a dataset, add it to
`model_explorer/datasets.py`. To load your own weights for a registered model, POST
`{"model": ..., "dataset": ..., "checkpoint": "/path/state_dict.pt"}` to `/api/sessions`.

## API

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/api/catalog` | models, datasets and which kinds go together |
| POST | `/api/sessions` | `{model, dataset, seed?, steps?, checkpoint?}`: load or train; metrics and training curve |
| GET | `/api/sessions/{id}/graph` | FX nodes (op, target, scope module, inputs, shape, parameters read), module tree, parameter stats, generated code |
| GET | `/api/sessions/{id}/parameters/{name}` | one parameter as a rows × cols matrix (first dim × the rest) |
| GET | `/api/sessions/{id}/samples?split=&offset=&limit=` | inputs with target, prediction and loss |
| POST | `/api/sessions/{id}/surface` | `{x: {param, index}, y: {param, index}, span \| xRange/yRange, steps, split, sample?, maxSamples}` → `z[j][i]` = loss with x = `xs[i]`, y = `ys[j]` |
| POST | `/api/sessions/{id}/evaluate` | `{split, sample, overrides: [{param, index, value}], nodes, field}` → output and loss with trained weights and with the overrides, the split's loss and accuracy, the named nodes' outputs, and for 2-D points the class probabilities over the plane |

`index` is a flat index into the parameter, in row-major order. The server never keeps an
override. It writes the values into the weights under the session's lock and restores them
before the lock is released.

The surface is computed with `torch.func.functional_call` under `vmap`, in chunks of 256 grid
points: each weight becomes `W + (v − W[i]) · eᵢ`. If an op has no batching rule, the server falls
back to a loop. A 31 × 31 grid over 256 inputs takes about 2 s for the transformer on a laptop
CPU, and milliseconds for the others.

The server is for local use: it allows any origin (CORS), so bind it to 127.0.0.1 as above.

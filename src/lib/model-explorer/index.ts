// model-explorer: look inside a PyTorch model served by server/model_explorer (FastAPI).
//
// The server loads a small model trained on a chosen dataset and returns its torch.fx graph;
// the browser draws the graph (module boxes, op cards, tensor wires), lets the reader pick two
// scalar weights anywhere in the model, and shows the loss as a 3-D surface over those two
// weights (WebGL, src/lib/3d-chart). Moving the pair (click the surface, drag the sliders,
// roll the ball downhill) re-runs the model on one input the reader chose, showing its output,
// its loss and the activation of the clicked node.
//
// Files:
//   api.ts        typed client for the server's /api endpoints
//   graph.ts      FX graph → visible items, module boxes and wires, laid out with dagre (pure)
//   graphView.ts  Canvas2D drawing of the layout: pan, zoom, hover, select, collapse
//   panels.ts     heat maps (weights, activations), 2-D point plots, images
//   explorer.ts   ModelExplorer: the app wiring all of the above
//   explorer.css  styles (site CSS variables, dark mode)
//
// Usage:
//   import { ModelExplorer } from "../lib/model-explorer";
//   import "../lib/model-explorer/explorer.css";
//   new ModelExplorer(div, { server: "http://127.0.0.1:8000", model: "transformer", dataset: "sort" });
// Start the server first:  cd server && uvicorn model_explorer.app:app --port 8000

export * from "./api";
export * from "./graph";
export { GraphView, ROLE_COLOURS, readTheme, type Theme } from "./graphView";
export * from "./panels";
export { ModelExplorer, type ModelExplorerOptions } from "./explorer";

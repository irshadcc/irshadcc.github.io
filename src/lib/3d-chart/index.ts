// 3d-chart: interactive WebGL2 surface charts, in the style of loss-landscape renders: a
// surface coloured by height (viridis by default) with a light wireframe over it, that the
// reader can orbit, zoom, hover to read values, and walk across with a ball that follows the
// surface (keys or click), or roll downhill by gradient descent.
//
// Files:
//   chart.ts       SurfaceChart: GL setup, drawing, input, walker and descent
//   heightfield.ts Heightfield: z on a regular grid, bilinear sample(), gradient()
//   mesh.ts        data ↔ world mapping, vertex / normal / index arrays
//   camera.ts      orbit camera and ray picking against the height field
//   colormap.ts    matplotlib colour maps as stops
//   shaders.ts     GLSL ES 3.00 shaders
//   terrain.ts     seeded noise and a loss-landscape-like test surface
//   math.ts        vectors and 4×4 matrices
//
// Usage:
//   import { Heightfield, SurfaceChart, lossLandscape } from "../lib/3d-chart";
//   const hf = Heightfield.fromFunction(lossLandscape({ seed: 3 }), [-1, 1], [-1, 1], 180);
//   const chart = new SurfaceChart(canvas, hf, {
//     background: "#162d31",
//     walker: { x: 0.6, y: -0.7 },
//     onWalk: (w) => (readout.textContent = `loss ${w.z.toFixed(3)}`),
//   });
//   chart.descend({ lr: 0.2, momentum: 0.9 });
// The canvas sets the size (style it with CSS); the chart re-renders when it resizes.

export * from "./chart";
export * from "./heightfield";
export * from "./colormap";
export * from "./terrain";
export {
	OrbitCamera,
	pickSurface,
	rayFromNdc,
	type View,
	type Ray,
} from "./camera";
export { worldMap, buildMesh, type WorldMap, type SurfaceMesh } from "./mesh";
export * from "./math";

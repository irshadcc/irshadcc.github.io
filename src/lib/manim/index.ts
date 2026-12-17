// A TypeScript port of the core of manim (3b1b/manim, MIT licence, see LICENSE) for drawing
// explanatory animations in the browser.
//
// What is ported: mobjects (Mobject, VMobject, VGroup, shapes, curves, number lines, axes,
// number planes, ValueTracker), the animation system (Animation with lag ratios and rate
// functions, AnimationGroup / Succession / LaggedStart, ShowCreation, Write, FadeIn / FadeOut,
// Transform and its relatives, `.animate`, Indicate, Flash, MoveAlongPath, Rotate, updaters)
// and Scene with play() / wait().
//
// What differs from manim:
// - Names are camelCase and keyword arguments are an options object:
//   `dot.nextTo(circle, UP, { buff: 0.2 })` for `dot.next_to(circle, UP, buff=0.2)`.
// - Paths are cubic Bezier curves (4 points per curve), drawn on a 2D canvas; there is no 3D.
// - Tex and Text are typeset by KaTeX / the browser as HTML over the canvas, so they have no
//   glyph submobjects, Write reveals them left to right and Transform cross-fades them.
// - construct() is re-run to jump to any time (see scene/scene.ts), so it must be
//   deterministic; use scene.random().
//
// Usage:
//   import { Axes, ScenePlayer, ShowCreation, Tex, Write, BLUE, UP } from "../lib/manim";
//   new ScenePlayer(el, {
//     construct(scene) {
//       const axes = new Axes({ xRange: [-3, 3, 1], yRange: [-2, 2, 1], width: 10, height: 6 });
//       const graph = axes.getGraph(Math.sin, { color: BLUE });
//       scene.play(new ShowCreation(axes));
//       scene.play(new ShowCreation(graph), { label: "Draw sin x" });
//       scene.play(new Write(new Tex("y = \\sin x").toEdge(UP)));
//     },
//   });

export * from "./constants";
export * from "./utils/vec";
export * from "./utils/bezier";
export * from "./utils/color";
export * from "./utils/paths";
export * from "./utils/rateFunctions";

export * from "./mobject/mobject";
export * from "./mobject/vmobject";
export * from "./mobject/geometry";
export * from "./mobject/functions";
export * from "./mobject/tex";
export * from "./mobject/coordinateSystems";
export * from "./mobject/valueTracker";

export * from "./animation/animation";
export * from "./animation/composition";
export * from "./animation/creation";
export * from "./animation/fading";
export * from "./animation/transform";
export * from "./animation/indication";
export * from "./animation/movement";

export * from "./scene/scene";
export * from "./scene/renderer";
export * from "./scene/player";

// Boxes and arrows for the "family of transforms" diagram in the Fourier / Laplace / z-transform
// post (drawn with BoxDiagram).
import type { BoxEdge, BoxNode } from "../payments/boxDiagram";

export const familyNodes: BoxNode[] = [
	{
		id: "laplace",
		label: "Laplace",
		sub: "f(t) → F(s)",
		col: 0,
		row: 0,
		group: 0,
		note: "Continuous time, tested against e<sup>−st</sup> for every complex s = σ + iω in a half-plane. Handles growing signals and initial conditions.",
	},
	{
		id: "fourier",
		label: "Fourier",
		sub: "f(t) → F(iω)",
		col: 0,
		row: 1,
		group: 1,
		note: "The Laplace transform read along the imaginary axis s = iω, when that axis is inside the region of convergence.",
	},
	{
		id: "z",
		label: "z-transform",
		sub: "x[n] → X(z)",
		col: 1,
		row: 0,
		group: 0,
		note: "Discrete time, tested against z<sup>−n</sup>. It is the Laplace transform of a sampled signal with e<sup>sT</sup> renamed z.",
	},
	{
		id: "dtft",
		label: "DTFT",
		sub: "x[n] → X(e^iω)",
		col: 1,
		row: 1,
		group: 1,
		note: "The discrete-time Fourier transform: X(z) read around the unit circle, so it repeats every 2π.",
	},
	{
		id: "dft",
		label: "DFT / FFT",
		sub: "N samples → N numbers",
		col: 2,
		row: 1,
		group: 2,
		note: "X(z) of a length-N signal at N equally spaced points on the unit circle. This is the one a computer evaluates.",
	},
];

export const familyEdges: BoxEdge[] = [
	{ from: "laplace", to: "fourier", label: "s = iω" },
	{ from: "z", to: "dtft", label: "|z| = 1" },
	{ from: "laplace", to: "z", label: "sample, z = e^sT" },
	{ from: "fourier", to: "dtft", label: "sample" },
	{ from: "dtft", to: "dft", label: "N points" },
];

// Plain data for static figures of the diffusion post (src/content/posts/diffusion-models.mdx).
import type { PlotSpec } from "../charts/dataPlot";
import type { GraphSpec } from "../deeplearning/graphDraw";

const chain = (reverse: boolean): GraphSpec => {
	const ids = ["x0", "x1", "dots", "xT"];
	const nodes: GraphSpec["nodes"] = [
		{ id: "x0", label: "x_0", x: 30, y: 36, kind: "observed" },
		{ id: "x1", label: "x_1", x: 115, y: 36 },
		{ id: "dots", label: "…", x: 200, y: 36, kind: "dots" },
		{ id: "xT", label: "x_T", x: 285, y: 36 },
	];
	const edges = ids
		.slice(1)
		.map((id, i) =>
			reverse ? { from: id, to: ids[i] } : { from: ids[i], to: id },
		);
	return { w: 315, h: 72, nodes, edges };
};

export const chainPanels = [
	{ graph: chain(false), note: "Forward: add noise. Fixed, nothing to learn." },
	{
		graph: chain(true),
		note: "Reverse: remove noise. This is learned.",
	},
];

/**
 * Langevin sampling of 0.2 N(-2, 0.3²) + 0.8 N(2, 0.3²) with the exact score: histograms of 20,000
 * chains. Plain: 1,200 steps of size 0.005 from N(0, 1). Annealed: 12 noise levels from 4 down to
 * 0.05, 100 steps at each, size 0.05 (σ² + 0.09). Computed with NumPy.
 */
export const langevinPlot: PlotSpec = {
	x: { min: -3.5, max: 3.5, ticks: [-3, -2, -1, 0, 1, 2, 3], label: "x" },
	y: { min: 0, max: 1.15, ticks: [0, 0.5, 1], label: "density" },
	height: 240,
	series: [
		{
			name: "wanted",
			tone: "muted",
			dashed: true,
			points: [
				[-3.4, 4.96e-6],
				[-3.2, 8.92e-5],
				[-3.0, 0.00103],
				[-2.8, 0.0076],
				[-2.6, 0.036],
				[-2.4, 0.109],
				[-2.2, 0.213],
				[-2.0, 0.266],
				[-1.8, 0.213],
				[-1.6, 0.109],
				[-1.4, 0.036],
				[-1.2, 0.0076],
				[-1.0, 0.00103],
				[-0.8, 8.92e-5],
				[-0.6, 4.96e-6],
				[-0.4, 1.77e-7],
				[-0.2, 4.05e-9],
				[0.0, 2.97e-10],
				[0.2, 1.62e-8],
				[0.4, 7.08e-7],
				[0.6, 1.99e-5],
				[0.8, 0.000357],
				[1.0, 0.00411],
				[1.2, 0.0304],
				[1.4, 0.144],
				[1.6, 0.437],
				[1.8, 0.852],
				[2.0, 1.06],
				[2.2, 0.852],
				[2.4, 0.437],
				[2.6, 0.144],
				[2.8, 0.0304],
				[3.0, 0.00411],
				[3.2, 0.000357],
				[3.4, 1.99e-5],
			],
		},
		{
			name: "plain Langevin",
			tone: 2,
			points: [
				[-3.4, 0],
				[-3.2, 0.00075],
				[-3.0, 0.00225],
				[-2.8, 0.0203],
				[-2.6, 0.0967],
				[-2.4, 0.28],
				[-2.2, 0.529],
				[-2.0, 0.611],
				[-1.8, 0.516],
				[-1.6, 0.271],
				[-1.4, 0.0935],
				[-1.2, 0.0255],
				[-1.0, 0.00375],
				[-0.8, 0],
				[-0.6, 0],
				[-0.4, 0],
				[-0.2, 0],
				[0.0, 0],
				[0.2, 0],
				[0.4, 0],
				[0.6, 0],
				[0.8, 0.0005],
				[1.0, 0.00225],
				[1.2, 0.0217],
				[1.4, 0.0968],
				[1.6, 0.292],
				[1.8, 0.525],
				[2.0, 0.664],
				[2.2, 0.535],
				[2.4, 0.289],
				[2.6, 0.0942],
				[2.8, 0.0237],
				[3.0, 0.00425],
				[3.2, 0.001],
				[3.4, 0.00025],
			],
		},
		{
			name: "annealed Langevin",
			tone: 1,
			points: [
				[-3.4, 0],
				[-3.2, 0.00025],
				[-3.0, 0.002],
				[-2.8, 0.0108],
				[-2.6, 0.0447],
				[-2.4, 0.118],
				[-2.2, 0.227],
				[-2.0, 0.27],
				[-1.8, 0.237],
				[-1.6, 0.128],
				[-1.4, 0.045],
				[-1.2, 0.0105],
				[-1.0, 0.001],
				[-0.8, 0],
				[-0.6, 0],
				[-0.4, 0],
				[-0.2, 0],
				[0.0, 0],
				[0.2, 0],
				[0.4, 0],
				[0.6, 0],
				[0.8, 0.00125],
				[1.0, 0.0075],
				[1.2, 0.0375],
				[1.4, 0.168],
				[1.6, 0.44],
				[1.8, 0.819],
				[2.0, 0.986],
				[2.2, 0.821],
				[2.4, 0.426],
				[2.6, 0.155],
				[2.8, 0.037],
				[3.0, 0.008],
				[3.2, 0.0005],
				[3.4, 0],
			],
		},
	],
};

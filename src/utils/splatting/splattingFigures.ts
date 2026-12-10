// Figure data for the 3D Gaussian Splatting post (src/content/posts/3d-gaussian-splatting.mdx).
// Numbers in compositeExample are checked in the post's worked example (compositeSteps in
// splatting.ts reproduces renderCUDA's loop).

import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import type { CompositeInput } from "./splatting";

/** From a phone video to a trained .ply: the stages and the files between them. */
export const pipelineNodes: BoxNode[] = [
	{
		id: "mp4",
		label: "video.mp4",
		sub: "30 s at 30 fps",
		col: 0,
		row: 0,
		group: 0,
		note: "A walk-around video of a static scene. It is only a container of frames: 3DGS never decodes video itself, and motion blur and rolling shutter in the frames hurt every later stage.",
	},
	{
		id: "frames",
		label: "input/*.jpg",
		sub: "ffmpeg, ~2–3 fps",
		col: 1,
		row: 0,
		group: 0,
		note: "<code>ffmpeg -i video.mp4 -vf fps=3 -qscale:v 1 input/%04d.jpg</code> keeps every 10th frame. Neighbouring frames at 30 fps are nearly identical, so sampling cuts matching cost (quadratic in the number of images) without losing viewpoints.",
	},
	{
		id: "feat",
		label: "features",
		sub: "feature_extractor (SIFT)",
		col: 2,
		row: 0,
		group: 1,
		note: "COLMAP finds SIFT keypoints and 128-D descriptors in every image, assuming one shared <code>OPENCV</code> camera (<code>--ImageReader.single_camera 1</code>), and writes them to <code>distorted/database.db</code>.",
	},
	{
		id: "match",
		label: "matcher",
		sub: "exhaustive: all pairs",
		col: 3,
		row: 0,
		group: 1,
		note: "Matches descriptors between every pair of images (n(n−1)/2 pairs) and keeps the matches consistent with a two-view geometry (RANSAC on the fundamental / essential matrix).",
	},
	{
		id: "mapper",
		label: "mapper",
		sub: "SfM + bundle adjustment",
		col: 4,
		row: 0,
		group: 1,
		note: "Incremental structure from motion: register images one by one, triangulate matched keypoints into 3D points, and refine all poses, intrinsics and points with bundle adjustment. Output: <code>distorted/sparse/0</code>.",
	},
	{
		id: "undist",
		label: "undistort",
		sub: "OPENCV → PINHOLE",
		col: 4,
		row: 1,
		group: 1,
		note: "Removes lens distortion so every image fits an ideal pinhole camera, the only model the rasteriser supports (<code>readColmapCameras</code> asserts PINHOLE or SIMPLE_PINHOLE).",
	},
	{
		id: "sparse",
		label: "COLMAP dataset",
		sub: "images/ + sparse/0",
		col: 3,
		row: 1,
		group: 0,
		note: "<code>cameras.bin</code> (intrinsics), <code>images.bin</code> (one rotation quaternion and translation per image) and <code>points3D.bin</code> (the sparse cloud, with colours). This is the whole dataset: images are the labels, poses say where each label was taken.",
	},
	{
		id: "init",
		label: "initialise",
		sub: "create_from_pcd",
		col: 2,
		row: 1,
		group: 2,
		note: "<code>Scene</code> reads the COLMAP files, holds out every 8th image if <code>--eval</code>, and turns each SfM point into a Gaussian: position = point, colour = point colour (as SH DC), scale from the 3 nearest neighbours, identity rotation, opacity 0.1.",
	},
	{
		id: "train",
		label: "train.py loop",
		sub: "30,000 steps",
		col: 1,
		row: 1,
		group: 2,
		note: "Per step: pick a training camera, rasterise the Gaussians, compare with that photo (0.8 L1 + 0.2 D-SSIM), backpropagate through the CUDA rasteriser, Adam step. Every 100 steps between 500 and 15,000: clone, split and prune.",
	},
	{
		id: "ply",
		label: "point_cloud.ply",
		sub: "62 floats per Gaussian",
		col: 0,
		row: 1,
		group: 0,
		note: "<code>output/&lt;run&gt;/point_cloud/iteration_30000/point_cloud.ply</code>, plus <code>cameras.json</code>, <code>cfg_args</code> and <code>input.ply</code>. Any splat viewer renders it in real time.",
	},
];

export const pipelineEdges: BoxEdge[] = [
	{ from: "mp4", to: "frames" },
	{ from: "frames", to: "feat" },
	{ from: "feat", to: "match" },
	{ from: "match", to: "mapper" },
	{ from: "mapper", to: "undist" },
	{ from: "undist", to: "sparse" },
	{ from: "sparse", to: "init" },
	{ from: "init", to: "train" },
	{ from: "train", to: "ply" },
];

/** Five Gaussians overlapping one pixel (depth in camera z, d² = squared Mahalanobis distance). */
export const compositeExample: CompositeInput[] = [
	{ name: "A", depth: 2.1, opacity: 0.6, d2: 0.5, color: [0.9, 0.2, 0.1] },
	{ name: "B", depth: 2.8, opacity: 0.9, d2: 1.2, color: [0.1, 0.6, 0.2] },
	{ name: "C", depth: 3.5, opacity: 0.3, d2: 14, color: [1, 1, 0] },
	{ name: "D", depth: 4.0, opacity: 0.95, d2: 0.1, color: [0.2, 0.3, 0.9] },
	{ name: "E", depth: 5.2, opacity: 0.99, d2: 0, color: [1, 1, 1] },
];

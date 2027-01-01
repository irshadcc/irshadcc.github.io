// Data of the Ch. 10 figures, written by scripts that trained the networks in the post.
import type { Detection } from "./chapter10";

/** What the sliding-window detector reports on scene.png (48 × 48 pixels), probability above 0.7. */
export const sceneDetections: Detection[] = [
	{ cls: "disc", p: 0.7822, box: [30.0, 5.0, 39.7, 14.4] },
	{ cls: "disc", p: 0.9896, box: [29.9, 5.0, 40.0, 14.8] },
	{ cls: "disc", p: 0.9995, box: [30.2, 5.1, 40.0, 14.9] },
	{ cls: "disc", p: 0.9511, box: [30.1, 5.3, 39.7, 15.0] },
	{ cls: "disc", p: 0.9306, box: [30.7, 5.3, 40.0, 14.6] },
	{ cls: "square", p: 0.9951, box: [8.8, 32.9, 17.9, 42.0] },
	{ cls: "square", p: 0.9969, box: [8.9, 32.7, 18.1, 42.2] },
	{ cls: "square", p: 0.9979, box: [9.0, 33.2, 18.1, 42.2] },
	{ cls: "square", p: 0.9996, box: [8.8, 32.7, 17.9, 42.0] },
	{ cls: "square", p: 0.8773, box: [9.0, 33.5, 17.2, 42.4] },
	{ cls: "triangle", p: 0.9999, box: [8.1, 14.0, 18.7, 23.9] },
	{ cls: "triangle", p: 0.9999, box: [8.2, 13.9, 19.0, 23.7] },
	{ cls: "triangle", p: 0.9998, box: [8.0, 14.2, 18.6, 23.8] },
	{ cls: "triangle", p: 0.9999, box: [8.1, 14.0, 19.0, 23.5] },
	{ cls: "triangle", p: 0.7903, box: [25.5, 20.8, 33.8, 30.0] },
	{ cls: "triangle", p: 0.9886, box: [25.4, 22.1, 33.8, 30.0] },
	{ cls: "triangle", p: 0.9994, box: [25.8, 21.4, 33.9, 29.7] },
	{ cls: "triangle", p: 0.9998, box: [25.5, 22.0, 33.9, 30.0] },
	{ cls: "triangle", p: 0.8844, box: [26.0, 22.1, 33.2, 30.1] },
	{ cls: "triangle", p: 0.9971, box: [26.1, 22.3, 33.7, 29.4] },
];

// Constants of the manim port: frame size, buffers, directions, angles and the manim colour
// palette. Values follow manimlib/constants.py and default_config.yml (see LICENSE).

import type { Vec3 } from "./utils/vec";

/** Frame height in scene units; the width follows from the canvas aspect ratio. */
export const FRAME_HEIGHT = 8;
/** Width of a 16:9 frame, the manim default. */
export const FRAME_WIDTH = (FRAME_HEIGHT * 16) / 9;
export const FRAME_X_RADIUS = FRAME_WIDTH / 2;
export const FRAME_Y_RADIUS = FRAME_HEIGHT / 2;

export const SMALL_BUFF = 0.1;
export const MED_SMALL_BUFF = 0.25;
export const MED_LARGE_BUFF = 0.5;
export const LARGE_BUFF = 1;
export const DEFAULT_MOBJECT_TO_EDGE_BUFF = 0.5;
export const DEFAULT_MOBJECT_TO_MOBJECT_BUFF = 0.25;

export const ORIGIN: Vec3 = [0, 0, 0];
export const UP: Vec3 = [0, 1, 0];
export const DOWN: Vec3 = [0, -1, 0];
export const RIGHT: Vec3 = [1, 0, 0];
export const LEFT: Vec3 = [-1, 0, 0];
export const IN: Vec3 = [0, 0, -1];
export const OUT: Vec3 = [0, 0, 1];
export const UL: Vec3 = [-1, 1, 0];
export const UR: Vec3 = [1, 1, 0];
export const DL: Vec3 = [-1, -1, 0];
export const DR: Vec3 = [1, -1, 0];
export const X_AXIS: Vec3 = [1, 0, 0];
export const Y_AXIS: Vec3 = [0, 1, 0];
export const Z_AXIS: Vec3 = [0, 0, 1];

export const PI = Math.PI;
export const TAU = 2 * Math.PI;
export const DEG = TAU / 360;
export const DEGREES = DEG;

/** Stroke width of lines and curves; 1 unit of width is 0.01 scene units. */
export const DEFAULT_STROKE_WIDTH = 4;

export const BLUE_E = "#1C758A";
export const BLUE_D = "#29ABCA";
export const BLUE_C = "#58C4DD";
export const BLUE_B = "#9CDCEB";
export const BLUE_A = "#C7E9F1";
export const TEAL_E = "#49A88F";
export const TEAL_D = "#55C1A7";
export const TEAL_C = "#5CD0B3";
export const TEAL_B = "#76DDC0";
export const TEAL_A = "#ACEAD7";
export const GREEN_E = "#699C52";
export const GREEN_D = "#77B05D";
export const GREEN_C = "#83C167";
export const GREEN_B = "#A6CF8C";
export const GREEN_A = "#C9E2AE";
export const YELLOW_E = "#E8C11C";
export const YELLOW_D = "#F4D345";
export const YELLOW_C = "#FFFF00";
export const YELLOW_B = "#FFEA94";
export const YELLOW_A = "#FFF1B6";
export const GOLD_E = "#C78D46";
export const GOLD_D = "#E1A158";
export const GOLD_C = "#F0AC5F";
export const GOLD_B = "#F9B775";
export const GOLD_A = "#F7C797";
export const RED_E = "#CF5044";
export const RED_D = "#E65A4C";
export const RED_C = "#FC6255";
export const RED_B = "#FF8080";
export const RED_A = "#F7A1A3";
export const MAROON_E = "#94424F";
export const MAROON_D = "#A24D61";
export const MAROON_C = "#C55F73";
export const MAROON_B = "#EC92AB";
export const MAROON_A = "#ECABC1";
export const PURPLE_E = "#644172";
export const PURPLE_D = "#715582";
export const PURPLE_C = "#9A72AC";
export const PURPLE_B = "#B189C6";
export const PURPLE_A = "#CAA3E8";
export const GREY_E = "#222222";
export const GREY_D = "#444444";
export const GREY_C = "#888888";
export const GREY_B = "#BBBBBB";
export const GREY_A = "#DDDDDD";
export const WHITE = "#FFFFFF";
export const BLACK = "#000000";
export const GREY_BROWN = "#736357";
export const PINK = "#D147BD";
export const LIGHT_PINK = "#DC75CD";
export const ORANGE = "#FF862F";

export const BLUE = BLUE_C;
export const TEAL = TEAL_C;
export const GREEN = GREEN_C;
export const YELLOW = YELLOW_C;
export const GOLD = GOLD_C;
export const RED = RED_C;
export const MAROON = MAROON_C;
export const PURPLE = PURPLE_C;
export const GREY = GREY_C;

/** Default colour of text, tex and lines. */
export const DEFAULT_MOBJECT_COLOR = WHITE;
/** Default colour of axes, arrows and other light parts. */
export const DEFAULT_LIGHT_COLOR = GREY_B;

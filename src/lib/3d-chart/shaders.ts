// GLSL ES 3.00 shaders for the chart (WebGL2).

/** Shaded surface: colour map by height, diffuse + specular light, contours, hover ring. */
export const SURFACE_VS = `#version 300 es
in vec3 aPos;
in vec3 aNormal;
in float aT;
uniform mat4 uViewProj;
out vec3 vWorld;
out vec3 vNormal;
out float vT;
void main() {
	vWorld = aPos;
	vNormal = aNormal;
	vT = aT;
	gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

export const SURFACE_FS = `#version 300 es
precision highp float;
in vec3 vWorld;
in vec3 vNormal;
in float vT;
uniform sampler2D uCmap;
uniform vec3 uEye;
uniform vec3 uLight;
uniform float uOpacity;
uniform float uContours;
uniform vec4 uHover; // xyz = point, w = radius (0 = off)
uniform vec3 uRingColor;
out vec4 outColor;
void main() {
	vec3 base = texture(uCmap, vec2(clamp(vT, 0.0, 1.0), 0.5)).rgb;
	vec3 n = normalize(vNormal);
	if (!gl_FrontFacing) n = -n;
	vec3 v = normalize(uEye - vWorld);
	vec3 l = normalize(uLight);
	float diff = max(dot(n, l), 0.0);
	float wrap = 0.5 + 0.5 * dot(n, l);
	float spec = pow(max(dot(n, normalize(l + v)), 0.0), 40.0);
	float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
	vec3 col = base * (0.38 + 0.45 * wrap + 0.3 * diff) + vec3(0.22) * spec + base * rim * 0.35;
	if (uContours > 0.0) {
		float f = vT * uContours;
		float d = abs(fract(f - 0.5) - 0.5) / max(fwidth(f), 1e-5);
		col = mix(col, vec3(1.0), (1.0 - min(d, 1.0)) * 0.45);
	}
	if (uHover.w > 0.0) {
		float r = length(vWorld.xz - uHover.xz);
		float w = max(fwidth(r), 1e-5) * 1.2;
		float ring = 1.0 - smoothstep(0.0, w, abs(r - uHover.w));
		float disc = 1.0 - smoothstep(uHover.w - w, uHover.w, r);
		col = mix(col, uRingColor, ring * 0.95 + disc * 0.18);
	}
	outColor = vec4(col, uOpacity);
}`;

/** Wireframe lines: a lighter tint of the colour map, nudged up the normal to beat z-fighting. */
export const LINES_VS = `#version 300 es
in vec3 aPos;
in vec3 aNormal;
in float aT;
uniform mat4 uViewProj;
uniform float uLift;
out float vT;
void main() {
	vT = aT;
	gl_Position = uViewProj * vec4(aPos + aNormal * uLift, 1.0);
}`;

export const LINES_FS = `#version 300 es
precision highp float;
in float vT;
uniform sampler2D uCmap;
uniform vec3 uTint;
uniform float uMix;
uniform float uAlpha;
out vec4 outColor;
void main() {
	vec3 base = texture(uCmap, vec2(clamp(vT, 0.0, 1.0), 0.5)).rgb;
	outColor = vec4(mix(base, uTint, uMix), uAlpha);
}`;

/** Flat-coloured lines (bounding box, axes). */
export const FLAT_VS = `#version 300 es
in vec3 aPos;
uniform mat4 uViewProj;
void main() { gl_Position = uViewProj * vec4(aPos, 1.0); }`;

export const FLAT_FS = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 outColor;
void main() { outColor = uColor; }`;

/**
 * Points drawn as shaded spheres (walker, trail). Size is a world radius turned into pixels
 * with uPixelsPerUnit / w, so points shrink with distance.
 */
export const POINTS_VS = `#version 300 es
in vec3 aPos;
in float aFade;
uniform mat4 uViewProj;
uniform float uRadius;
uniform float uPixelsPerUnit;
out float vFade;
void main() {
	vFade = aFade;
	gl_Position = uViewProj * vec4(aPos, 1.0);
	gl_PointSize = max(2.0, 2.0 * uRadius * uPixelsPerUnit / gl_Position.w);
}`;

export const POINTS_FS = `#version 300 es
precision highp float;
in float vFade;
uniform vec3 uColor;
uniform float uShade;
out vec4 outColor;
void main() {
	vec2 p = gl_PointCoord * 2.0 - 1.0;
	float r2 = dot(p, p);
	if (r2 > 1.0) discard;
	vec3 n = vec3(p.x, -p.y, sqrt(1.0 - r2));
	float d = max(dot(n, normalize(vec3(-0.4, 0.6, 0.7))), 0.0);
	vec3 shaded = uColor * (0.35 + 0.75 * d) + vec3(pow(d, 24.0) * 0.5);
	vec3 col = mix(uColor, shaded, uShade);
	float edge = smoothstep(0.75, 1.0, r2) * uShade;
	outColor = vec4(mix(col, col * 0.45, edge), vFade);
}`;

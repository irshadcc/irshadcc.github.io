// The running example of the browser-rendering post: one small page that every figure uses.
// Chrome 158 loaded exactly this source (served over http) at a 320 × 240 viewport, device scale
// factor 1; the measured values in browserFigures.ts come from that run.

export const EXAMPLE_CSS = `body { margin: 0; font: 16px/20px sans-serif; }
.card { width: 200px; margin: 16px; padding: 12px; border: 2px solid #345; }
.card h1 { font-size: 20px; margin: 0 0 8px; }
#total { color: #b00; font-weight: bold; }
.hidden { display: none; }
.badge { width: 24px; height: 24px; background: #fc0; will-change: transform; }
`;

export const EXAMPLE_SCRIPT = `const cart = [{ name: "pen", price: 3 }, { name: "ink", price: 4 }];
document.getElementById("total").textContent = cart[0].price + cart[1].price;
`;

export const EXAMPLE_HTML = `<!DOCTYPE html>
<html>
<head>
<title>Cart</title>
<style>
${EXAMPLE_CSS}</style>
</head>
<body>
<div class="card">
<h1>Cart</h1>
<p>Total: <span id="total">0</span></p>
<p class="hidden">Empty</p>
<div class="badge"></div>
</div>
<script>
${EXAMPLE_SCRIPT}</script>
</body>
</html>
`;

export const VIEWPORT = { width: 320, height: 240 };

/**
 * Text-run sizes Chrome measured for this page (DOMSnapshot text boxes): the advance width after
 * HarfBuzz shaping with the system sans-serif font, and the text box height (ascent + descent).
 */
export const TEXT_METRICS: Record<string, { w: number; h: number }> = {
	Cart: { w: 40.015625, h: 23 },
	"Total: ": { w: 42.6875, h: 18 },
	"7": { w: 8.90625, h: 18 },
};

// Figure data for the browser-rendering post (Chromium 158.0.8127.108, V8 15.8.62).
// Measured values come from loading examplePage.ts in headless Chrome 158 at 320 × 240, device
// scale factor 1, on an Apple-silicon Mac, through the DevTools protocol (DOMSnapshot,
// LayerTree.snapshotCommandLog, Tracing); V8 values come from Node 26.11.1 (V8 14.6.202).
// 1. Process and thread architecture (BoxDiagram)
// 2. A navigation, from URL to first frame (SequenceSteps)
// 3. First-frame trace (TraceTimeline)
// 4. Paint output: Skia commands, layers, tiles (PaintSteps)
// 5. Hidden classes and inline caches (MapSteps)
// 6. Codebase map (BoxDiagram)

import type { BoxEdge, BoxNode } from "../payments/boxDiagram";
import type { Message, Participant } from "../payments/sequence";

const CR =
	"https://source.chromium.org/chromium/chromium/src/+/5ff9b21a37fbc784561076fb23670ae4694bb605:";
const code = (path: string) =>
	`<a href="${CR}${path}"><code>${path}</code></a>`;

/* ── 1. Processes and threads ─────────────────────────────────────────────────────────── */

export const archNodes: BoxNode[] = [
	{
		id: "browserProc",
		label: "Browser process",
		col: 0,
		row: 0,
		w: 1,
		h: 2,
		group: -1,
	},
	{
		id: "ui",
		label: "UI thread",
		sub: "tabs · NavigationRequest",
		col: 0,
		row: 0,
		group: 0,
		note: `The browser's main thread owns windows, tabs and the address bar. A navigation is a <code>NavigationRequest</code> (${code("content/browser/renderer_host/navigation_request.h")}): it asks the network service for the page, picks a renderer process for the site and tells that process to commit.`,
	},
	{
		id: "io",
		label: "IO thread",
		sub: "Mojo IPC · input routing",
		col: 0,
		row: 1,
		group: 0,
		note: "Receives inter-process messages (Mojo) and routes input events. Scrolls and taps are sent straight to the renderer's compositor thread, so they do not wait for the renderer's busy main thread.",
	},
	{
		id: "net",
		label: "Network service",
		sub: "DNS · TLS · HTTP · cache",
		col: 1,
		row: 0,
		group: 1,
		note: "A separate utility process (<code>services/network</code>). A <code>URLLoader</code> resolves the host, opens the connection, sends the request and streams the response body back through a Mojo data pipe, which the browser hands to the renderer.",
	},
	{
		id: "rendererProc",
		label: "Renderer process (one per site)",
		col: 2,
		row: 0,
		w: 1,
		h: 3,
		group: -1,
	},
	{
		id: "main",
		label: "Main thread",
		sub: "Blink + V8",
		col: 2,
		row: 0,
		group: 2,
		note: "Runs the HTML parser, the style engine, layout, paint and every JavaScript task (V8). One thread does all of it, so a long script delays the next frame. Sandboxed: it cannot open files or sockets itself.",
	},
	{
		id: "comp",
		label: "Compositor thread",
		sub: "cc · LayerTreeHostImpl",
		col: 2,
		row: 1,
		group: 2,
		note: `Owns the committed copy of the layer list and property trees (${code("cc/trees/layer_tree_host_impl.cc")}). It schedules raster, builds compositor frames, and runs scrolling and transform / opacity animations without the main thread.`,
	},
	{
		id: "raster",
		label: "Raster workers",
		sub: "tile tasks · image decode",
		col: 2,
		row: 2,
		group: 2,
		note: "A thread pool that turns tiles into pixels. With GPU raster (the default on desktop) a worker serialises the tile's paint operations into the GPU command buffer, and the GPU process does the drawing (out-of-process raster).",
	},
	{
		id: "gpuProc",
		label: "GPU process",
		col: 3,
		row: 0,
		w: 1,
		h: 3,
		group: -1,
	},
	{
		id: "viz",
		label: "Viz compositor thread",
		sub: "Display · SurfaceAggregator",
		col: 3,
		row: 0,
		group: 3,
		note: `The display compositor (${code("components/viz/service/display/display.cc")}). Every frame producer (each renderer, the browser UI) submits compositor frames to it; it stitches them into one frame per display refresh and asks the renderer to draw it.`,
	},
	{
		id: "gpuMain",
		label: "GPU main thread",
		sub: "command buffer · Skia",
		col: 3,
		row: 1,
		group: 3,
		note: "Executes the command buffers that renderers and Viz send: raster tiles with Skia, draw the aggregated frame, then hand the finished buffer to the OS. On this Mac the trace shows Skia Graphite running on Dawn (Metal).",
	},
	{
		id: "os",
		label: "OS compositor",
		sub: "Core Animation · DWM · …",
		col: 3,
		row: 2,
		group: 4,
		note: "The operating system's window compositor puts Chrome's buffer on screen at the next display refresh (on macOS the trace shows <code>CommitPresentedFrameToCA</code>, Core Animation).",
	},
];

export const archEdges: BoxEdge[] = [
	{ from: "ui", to: "net", label: "request" },
	{ from: "ui", to: "main", label: "CommitNavigation" },
	{ from: "io", to: "comp", label: "input" },
	{ from: "main", to: "comp", label: "commit" },
	{ from: "comp", to: "raster", label: "tile tasks" },
	{ from: "raster", to: "gpuMain", label: "paint ops" },
	{ from: "comp", to: "viz", label: "CompositorFrame" },
	{ from: "viz", to: "gpuMain", label: "draw" },
	{ from: "gpuMain", to: "os", label: "present" },
];

/* ── 2. A navigation ──────────────────────────────────────────────────────────────────── */

export const navParticipants: Participant[] = [
	{ id: "ui", label: "Browser UI", sub: "browser process" },
	{ id: "net", label: "Network", sub: "network service" },
	{ id: "main", label: "Renderer main", sub: "Blink + V8" },
	{ id: "comp", label: "Compositor", sub: "renderer cc" },
	{ id: "gpu", label: "GPU process", sub: "Viz + Skia" },
];

export const navMessages: Message[] = [
	{
		phase: "Navigation (browser process)",
		from: "ui",
		to: "ui",
		label: "BeginNavigation()",
		step: "Start",
		note: "Typing a URL and pressing Enter creates a <code>NavigationRequest</code>. It runs the navigation throttles (<code>WillStartRequest</code>: policies, extensions, safe browsing) and then starts a <code>NavigationURLLoader</code>.",
	},
	{
		from: "ui",
		to: "net",
		label: "CreateLoaderAndStart(request)",
		step: "Fetch",
		note: "The request goes to the network service: DNS lookup, TCP + TLS (or QUIC), HTTP request, cache lookup. Nothing has been parsed yet; the renderer may not even exist.",
	},
	{
		from: "net",
		to: "ui",
		label: "OnReceiveResponse(headers, body pipe)",
		step: "Response",
		reply: true,
		note: "Headers arrive with <code>Content-Type: text/html</code> and the body as a Mojo data pipe. <code>NavigationRequest::OnResponseStarted</code> picks the renderer process for the response's site (site isolation) and runs the <code>WillProcessResponse</code> throttles.",
	},
	{
		phase: "Commit (renderer process)",
		from: "ui",
		to: "main",
		label: "CommitNavigation(response, body pipe)",
		step: "Commit",
		note: "<code>RenderFrameImpl::CommitNavigation</code> → <code>DocumentLoader::CommitNavigation</code> creates the new <code>Document</code> and a fresh V8 context for the window; <code>CreateParserPostCommit</code> creates the <code>HTMLDocumentParser</code>.",
	},
	{
		from: "main",
		to: "ui",
		label: "DidCommitNavigation",
		step: "Committed",
		reply: true,
		note: "The browser updates the address bar and history. From here on, bytes flow straight from the network pipe into the renderer.",
	},
	{
		phase: "Building the page (renderer main thread)",
		from: "main",
		to: "main",
		label: "decode → tokenize → tree build → run script",
		step: "Parse",
		note: "<code>TextResourceDecoder</code> turns bytes into characters, <code>HTMLTokenizer</code> into tokens and <code>HTMLTreeBuilder</code> into DOM nodes. A <code>&lt;script&gt;</code> without async/defer pauses the parser while V8 compiles and runs it.",
	},
	{
		from: "main",
		to: "main",
		label: "style → layout",
		step: "Style+Layout",
		note: "<code>Document::UpdateStyleAndLayout</code>: the style engine computes a <code>ComputedStyle</code> per element and builds the layout tree; LayoutNG computes the fragment tree (positions and sizes).",
	},
	{
		phase: "First frame",
		from: "gpu",
		to: "comp",
		label: "BeginFrame (vsync)",
		step: "BeginFrame",
		note: "Viz's begin-frame source ticks once per display refresh. The compositor's <code>cc::Scheduler</code> decides that the main thread should produce a new frame.",
	},
	{
		from: "comp",
		to: "main",
		label: "BeginMainFrame",
		step: "BeginMainFrame",
		note: "The main thread runs <code>requestAnimationFrame</code> callbacks and the remaining lifecycle phases: pre-paint (property trees), paint (display lists) and layerize (<code>PaintArtifactCompositor</code>).",
	},
	{
		from: "main",
		to: "comp",
		label: "Commit (layers + property trees)",
		step: "Commit",
		note: "The main thread blocks while the compositor thread copies its layer list, property trees and display lists into the pending tree (<code>ProxyImpl::Commit</code>). Then the main thread is free again.",
	},
	{
		from: "comp",
		to: "gpu",
		label: "raster tiles (paint ops)",
		step: "Raster",
		note: "The tile manager picks the tiles needed for the viewport; raster workers serialise their paint ops, and the GPU process rasterises them with Skia (<code>RasterDecoderImpl::DoRasterCHROMIUM</code>).",
	},
	{
		from: "comp",
		to: "gpu",
		label: "SubmitCompositorFrame(quads)",
		step: "Draw",
		note: "Once the tiles are ready the pending tree activates, and the compositor 'draws': it builds a <code>CompositorFrame</code> of render passes and quads that point at tile textures, and submits it to Viz.",
	},
	{
		from: "gpu",
		to: "gpu",
		label: "aggregate → draw → present",
		step: "Present",
		note: "At the next refresh Viz aggregates the renderer's frame with the browser UI's, <code>SkiaRenderer</code> draws the quads into the output buffer, and the buffer is presented by the OS compositor. That is the first paint.",
	},
];

/* ── 3. First-frame trace ─────────────────────────────────────────────────────────────── */

export interface TraceLane {
	id: string;
	label: string;
}

export interface TraceEvent {
	lane: string;
	/** Milliseconds after the HTTP request was sent. */
	start: number;
	dur: number;
	label: string;
	depth?: number;
	group?: number;
	note: string;
}

export const traceLanes: TraceLane[] = [
	{ id: "main", label: "Renderer main" },
	{ id: "comp", label: "Renderer compositor" },
	{ id: "raster", label: "Raster worker" },
	{ id: "viz", label: "GPU · Viz thread" },
	{ id: "gpu", label: "GPU · main thread" },
];

// Event names, start times and durations are from one trace of the example page (see above).
export const traceEvents: TraceEvent[] = [
	{
		lane: "main",
		start: 0.027,
		dur: 1.193,
		label: "CommitNavigation",
		group: 0,
		note: "<code>DocumentLoader::CommitNavigation</code>: new Document, parser created; includes creating the V8 context for the window (<code>LocalWindowProxy::Initialize</code>, 0.39 ms).",
	},
	{
		lane: "main",
		start: 1.486,
		dur: 0.661,
		label: "ParseHTML",
		group: 1,
		note: "<code>HTMLDocumentParser::PumpTokenizer</code>: tokenizes and builds the DOM for the whole page. It contains the style sheet parse and the script run.",
	},
	{
		lane: "main",
		start: 1.608,
		dur: 0.035,
		label: "parse CSS",
		depth: 1,
		group: 1,
		note: "<code>CSSParserImpl::parseStyleSheet</code> on the inline <code>&lt;style&gt;</code> (0.035 ms).",
	},
	{
		lane: "main",
		start: 1.748,
		dur: 0.386,
		label: "EvaluateScript",
		depth: 1,
		group: 4,
		note: "The inline <code>&lt;script&gt;</code>: <code>v8.compile</code> 0.120 ms, <code>v8.run</code> 0.255 ms. The parser is paused meanwhile.",
	},
	{
		lane: "main",
		start: 2.316,
		dur: 0.201,
		label: "UpdateLayoutTree",
		group: 2,
		note: "Style recalc (<code>Document::recalcStyle</code>, 0.093 ms) and layout-tree rebuild (<code>Document::rebuildLayoutTree</code>, 0.063 ms), right after parsing finished.",
	},
	{
		lane: "main",
		start: 2.799,
		dur: 3.189,
		label: "Layout",
		group: 2,
		note: "<code>LocalFrameView::performLayout</code>, 11 dirty objects. Most of its 3.2 ms is the first use of the system sans-serif font; text shaping (<code>InlineNode::ShapeText…</code>) itself takes 0.05 ms.",
	},
	{
		lane: "main",
		start: 6.229,
		dur: 0.091,
		label: "PrePaint",
		group: 3,
		note: "Compositing inputs + pre-paint: paint invalidation and the paint property trees.",
	},
	{
		lane: "main",
		start: 6.342,
		dur: 0.183,
		label: "Paint",
		group: 3,
		note: "<code>LocalFrameView::RunPaintLifecyclePhase</code>: records display items into the paint artifact.",
	},
	{
		lane: "main",
		start: 6.481,
		dur: 0.04,
		label: "Layerize",
		group: 3,
		note: "<code>PaintArtifactCompositor::Update</code>: paint chunks → <code>cc::Layer</code>s and cc property trees.",
	},
	{
		lane: "main",
		start: 6.583,
		dur: 0.05,
		label: "Commit",
		group: 3,
		note: "The main thread's side of the commit; it is blocked while the compositor copies its state.",
	},
	{
		lane: "comp",
		start: 6.616,
		dur: 0.07,
		label: "Commit",
		group: 3,
		note: "<code>ProxyImpl::Commit</code>: layers and property trees pushed to the pending tree.",
	},
	{
		lane: "comp",
		start: 6.715,
		dur: 0.035,
		label: "PrepareTiles",
		group: 3,
		note: "<code>TileManager::PrepareTiles</code>: decide which tiles to raster, schedule the task graph.",
	},
	{
		lane: "comp",
		start: 7.155,
		dur: 0.019,
		label: "Activate",
		group: 3,
		note: "<code>LayerTreeHostImpl::ActivateSyncTree</code>: all tiles needed for activation are ready; the pending tree becomes the active tree.",
	},
	{
		lane: "comp",
		start: 7.181,
		dur: 0.108,
		label: "Draw",
		group: 3,
		note: "<code>ProxyImpl::ScheduledActionDraw</code>: build the compositor frame (render passes, quads) and submit it to Viz.",
	},
	{
		lane: "raster",
		start: 6.783,
		dur: 0.354,
		label: "RasterTask",
		group: 3,
		note: "<code>GpuRasterBuffer::Playback</code> → <code>RasterImplementation::RasterCHROMIUM</code>: the tile's paint ops are serialised for the GPU process.",
	},
	{
		lane: "gpu",
		start: 7.35,
		dur: 0.273,
		label: "raster",
		group: 3,
		note: "<code>RasterDecoderImpl</code> Begin / DoRaster / End: the GPU process deserialises the paint ops and rasterises the tile with Skia.",
	},
	{
		lane: "viz",
		start: 7.315,
		dur: 0.01,
		label: "ActivateFrame",
		group: 3,
		note: "<code>Surface::ActivateFrame</code>: Viz receives the renderer's compositor frame.",
	},
	{
		lane: "viz",
		start: 14.667,
		dur: 0.059,
		label: "BeginFrame",
		group: 0,
		note: "The next display refresh (60 Hz: one every 16.7 ms). Nothing could be shown before this tick.",
	},
	{
		lane: "viz",
		start: 15.778,
		dur: 0.058,
		label: "DrawAndSwap",
		group: 3,
		note: "<code>Display::DrawAndSwap</code>: aggregate the renderer's and the browser's frames and draw them (<code>DirectRenderer::DrawFrame</code>).",
	},
	{
		lane: "gpu",
		start: 16.054,
		dur: 0.31,
		label: "SwapBuffers",
		group: 3,
		note: "<code>SkiaOutputSurfaceImplOnGpu::SwapBuffers</code> → <code>CommitPresentedFrameToCA</code>: the frame goes to Core Animation. First contentful paint is recorded at 16.22 ms.",
	},
];

export const traceMarkers = [{ t: 16.221, label: "first contentful paint" }];

/* ── 4. Paint output ──────────────────────────────────────────────────────────────────── */

export interface SkiaCommand {
	op: string;
	args: string;
	/** What it draws, in page coordinates, for highlighting. */
	rect: [number, number, number, number];
	source: string;
}

// LayerTree.snapshotCommandLog of the two layers that draw content.
export const rootLayerCommands: SkiaCommand[] = [
	{
		op: "drawPaint",
		args: "#00000000, blend Src",
		rect: [0, 0, 320, 240],
		source: "clear the layer to transparent",
	},
	{
		op: "drawRect",
		args: "(0, 0, 320, 240) #FFFFFFFF fill",
		rect: [0, 0, 320, 240],
		source: "LayoutView: the page background",
	},
	{
		op: "drawRect",
		args: "(17, 17, 243, 139) #FF334455 stroke 2",
		rect: [16, 16, 228, 124],
		source: "div.card: its 2px border, stroked on the centre line",
	},
	{
		op: "drawTextBlob",
		args: "x 30, y 46 #FF000000",
		rect: [30, 28, 40.02, 23],
		source: '"Cart" in the h1 (glyphs placed at baseline y = 46)',
	},
	{
		op: "drawTextBlob",
		args: "x 30, y 81 #FF000000",
		rect: [30, 67, 42.69, 18],
		source: '"Total: " in the p',
	},
	{
		op: "drawTextBlob",
		args: "x 72.6875, y 81 #FFBB0000",
		rect: [72.69, 67, 8.91, 18],
		source: '"7" in span#total, red',
	},
];

export const badgeLayerCommands: SkiaCommand[] = [
	{
		op: "drawPaint",
		args: "#FFFFCC00",
		rect: [30, 102, 24, 24],
		source: "div.badge background, in layer space (0, 0, 24, 24)",
	},
];

export interface CcLayer {
	id: number;
	size: string;
	draws: boolean;
	reasons: string;
	what: string;
}

// LayerTree.layerTreeDidChange + LayerTree.compositingReasons.
export const ccLayers: CcLayer[] = [
	{
		id: 6,
		size: "0 × 0",
		draws: false,
		reasons: "—",
		what: "root of the layer list",
	},
	{
		id: 5,
		size: "320 × 240",
		draws: false,
		reasons: "Viewport",
		what: "the visual viewport (pinch zoom)",
	},
	{
		id: 7,
		size: "320 × 240",
		draws: false,
		reasons: "OverflowScrolling",
		what: "the root scroller's container",
	},
	{
		id: 8,
		size: "320 × 240",
		draws: true,
		reasons: "RootScroller, OverflowScrolling",
		what: "the scrolling contents of the document: background, border, text",
	},
	{
		id: 9,
		size: "24 × 24",
		draws: true,
		reasons: "WillChangeTransform",
		what: "div.badge",
	},
];

/* ── 5. Hidden classes and inline caches ──────────────────────────────────────────────── */

export interface MapNode {
	id: string;
	label: string;
	fields: string[];
	parent?: string;
	/** Property added on the transition from the parent. */
	via?: string;
}

export interface MapStep {
	code: string;
	label: string;
	/** Maps that exist after this step. */
	maps: MapNode[];
	/** Objects and the map each points to. */
	objects: { name: string; map: string }[];
	/** Highlighted map ids. */
	hot: string[];
	ic?: { state: string; maps: number };
	note: string;
}

const M0: MapNode = { id: "M0", label: "initial", fields: [] };
const M1: MapNode = {
	id: "M1",
	label: "",
	fields: ["name @0"],
	parent: "M0",
	via: "name",
};
const M2: MapNode = {
	id: "M2",
	label: "",
	fields: ["name @0", "price @1"],
	parent: "M1",
	via: "price",
};
const M3: MapNode = {
	id: "M3",
	label: "",
	fields: ["name @0", "price @1", "color @2"],
	parent: "M2",
	via: "color",
};
const L0: MapNode = { id: "L0", label: "literal root", fields: [] };
const L1: MapNode = {
	id: "L1",
	label: "",
	fields: ["price @0"],
	parent: "L0",
	via: "price",
};
const L2: MapNode = {
	id: "L2",
	label: "",
	fields: ["price @0", "name @1"],
	parent: "L1",
	via: "name",
};

export const mapSteps: MapStep[] = [
	{
		code: 'const a = new Item("pen", 3);',
		label: "new Item",
		maps: [M0],
		objects: [{ name: "a", map: "M0" }],
		hot: ["M0"],
		note: "<code>new</code> allocates the object with <code>Item</code>'s initial map: no properties yet, but room for 10 in-object fields (slack tracking: V8 shrinks this once it has seen a few constructions; <code>%DebugPrint</code> shows instance size 104 bytes).",
	},
	{
		code: "this.name = name;",
		label: "add name",
		maps: [M0, M1],
		objects: [{ name: "a", map: "M1" }],
		hot: ["M1"],
		note: "Adding <code>name</code> creates a new map with one field at in-object slot 0 and records a <em>transition</em> M0 —name→ M1. The object's map pointer now points at M1.",
	},
	{
		code: "this.price = price;",
		label: "add price",
		maps: [M0, M1, M2],
		objects: [{ name: "a", map: "M2" }],
		hot: ["M2"],
		note: "Another transition, M1 —price→ M2. The map's descriptor array says <code>name</code> is field 0 and <code>price</code> field 1; both live inside the object, so <code>a.price</code> is one load at a fixed offset.",
	},
	{
		code: 'const b = new Item("ink", 4);',
		label: "new Item again",
		maps: [M0, M1, M2],
		objects: [
			{ name: "a", map: "M2" },
			{ name: "b", map: "M2" },
		],
		hot: ["M0", "M1", "M2"],
		note: "The second object follows the existing transitions M0 → M1 → M2; no new maps are made. <code>%HaveSameMap(a, b)</code> returns <code>true</code>: objects built the same way share a hidden class.",
	},
	{
		code: 'c = new Item("cap", 5); c.color = "red";',
		label: "add color",
		maps: [M0, M1, M2, M3],
		objects: [
			{ name: "a", map: "M2" },
			{ name: "b", map: "M2" },
			{ name: "c", map: "M3" },
		],
		hot: ["M3"],
		note: "Adding a property to one object branches the tree: M2 —color→ M3. <code>%HaveSameMap(a, c)</code> is <code>false</code>.",
	},
	{
		code: '{ price: 2.5, name: "cap" }',
		label: "literal, other order",
		maps: [M0, M1, M2, M3, L0, L1, L2],
		objects: [
			{ name: "a", map: "M2" },
			{ name: "b", map: "M2" },
			{ name: "c", map: "M3" },
			{ name: "lit", map: "L2" },
		],
		hot: ["L0", "L1", "L2"],
		note: "An object literal starts from a different root and adds <code>price</code> before <code>name</code>. Same property names, different order, so a different map: <code>%HaveSameMap({name, price}, {price, name})</code> is <code>false</code>.",
	},
	{
		code: "getPrice(o) — 1 shape",
		label: "IC: monomorphic",
		maps: [M0, M1, M2, M3, L0, L1, L2],
		objects: [],
		hot: [],
		ic: { state: "1 (monomorphic)", maps: 1 },
		note: "Now <code>function getPrice(o) { return o.price; }</code> is called with five objects of five different shapes, three times each. V8's IC log (<code>--log-ic</code>) shows the load's state change. After the first call it is <strong>monomorphic</strong> (state <code>0 → 1</code>): one map and the field offset to load from.",
	},
	{
		code: "getPrice(o) — 2 shapes",
		label: "IC: polymorphic",
		maps: [M0, M1, M2, M3, L0, L1, L2],
		objects: [],
		hot: [],
		ic: { state: "P (polymorphic)", maps: 2 },
		note: "A second shape makes it <strong>polymorphic</strong> (<code>1 → P</code>): a short list of (map, handler) pairs that is searched in order. Shapes three and four keep it polymorphic (<code>P → P</code>).",
	},
	{
		code: "getPrice(o) — 5 shapes",
		label: "IC: megamorphic",
		maps: [M0, M1, M2, M3, L0, L1, L2],
		objects: [],
		hot: [],
		ic: { state: "N (megamorphic)", maps: 5 },
		note: "The fifth shape exceeds <code>max_valid_polymorphic_map_count</code> = 4 (<code>src/flags/flag-definitions.h</code>), so the IC goes <strong>megamorphic</strong> (<code>P → N</code>) and falls back to a global stub cache keyed by (map, name). The optimizing compilers can no longer specialise this load.",
	},
];

/* ── 6. Codebase map ──────────────────────────────────────────────────────────────────── */

export const codeNodes: BoxNode[] = [
	{
		id: "content",
		label: "content/",
		sub: "processes · navigation · IPC",
		col: 0,
		row: 0,
		group: 0,
		note: `The multi-process browser engine without Chrome's UI: ${code("content/browser/renderer_host/navigation_request.h")} (navigation), <code>content/renderer/render_frame_impl.cc</code> (the renderer's frame), process model and Mojo plumbing.`,
	},
	{
		id: "net",
		label: "services/network",
		sub: "URLLoader · net/",
		col: 1,
		row: 0,
		group: 1,
		note: "The network service: <code>URLLoader</code>s over the <code>net/</code> stack (DNS, sockets, TLS, HTTP/2, QUIC, cache).",
	},
	{
		id: "blinkProc",
		label: "third_party/blink/renderer",
		col: 0,
		row: 1,
		w: 3,
		h: 2,
		group: -1,
	},
	{
		id: "html",
		label: "core/html/parser",
		sub: "tokenizer · tree builder",
		col: 0,
		row: 1,
		group: 2,
		note: `${code("third_party/blink/renderer/core/html/parser/html_document_parser.cc")} pumps the tokenizer with a time budget; <code>html_tokenizer.cc</code> is the spec's state machine; <code>html_tree_builder.cc</code> the insertion modes; <code>html_preload_scanner.cc</code> looks ahead for resources.`,
	},
	{
		id: "dom",
		label: "core/dom",
		sub: "Node · Element · Document",
		col: 1,
		row: 1,
		group: 2,
		note: "The DOM tree and the document lifecycle state machine (<code>document_lifecycle.h</code>).",
	},
	{
		id: "css",
		label: "core/css",
		sub: "parser · resolver · StyleEngine",
		col: 2,
		row: 1,
		group: 2,
		note: "<code>css/parser/</code> (tokenizer, <code>CSSParserImpl</code>), <code>rule_set.h</code> (buckets), <code>selector_checker.cc</code> (right-to-left matching), <code>resolver/style_cascade.cc</code> and <code>resolver/style_resolver.cc</code> → <code>ComputedStyle</code>.",
	},
	{
		id: "layout",
		label: "core/layout",
		sub: "LayoutNG",
		col: 0,
		row: 2,
		group: 2,
		note: "LayoutObjects (the box tree) and the layout algorithms: <code>block_layout_algorithm.cc</code>, <code>inline/</code> (items, line breaker, HarfBuzz shaping), flex, grid, tables; output is the immutable fragment tree.",
	},
	{
		id: "paint",
		label: "core/paint",
		sub: "pre-paint · painters",
		col: 1,
		row: 2,
		group: 2,
		note: "<code>pre_paint_tree_walk.cc</code> builds paint property trees; the painters (<code>box_fragment_painter.cc</code>, …) record display items in CSS paint order.",
	},
	{
		id: "platform",
		label: "platform/graphics",
		sub: "paint artifact · layerize",
		col: 2,
		row: 2,
		group: 2,
		note: "<code>paint/</code> holds display items, paint chunks and property nodes; <code>compositing/paint_artifact_compositor.cc</code> turns chunks into <code>cc::Layer</code>s. <code>bindings/</code> (next door) connects Blink objects to V8.",
	},
	{
		id: "v8",
		label: "v8/",
		sub: "parser · Ignition · JITs · GC",
		col: 3,
		row: 1,
		h: 2,
		group: 4,
		note: "<code>src/parsing</code> (scanner, parser, preparser), <code>src/interpreter</code> (bytecode generator, Ignition), <code>src/baseline</code> (Sparkplug), <code>src/maglev</code>, <code>src/compiler</code> + <code>src/compiler/turboshaft</code> (Turbofan), <code>src/ic</code>, <code>src/objects</code> (maps), <code>src/heap</code> (Orinoco GC).",
	},
	{
		id: "cc",
		label: "cc/",
		sub: "layers · tiles · scheduler",
		col: 0,
		row: 3,
		group: 3,
		note: `The compositor: ${code("cc/trees/layer_tree_host_impl.cc")}, <code>cc/tiles/tile_manager.cc</code>, <code>cc/scheduler/scheduler_state_machine.cc</code>, <code>cc/raster/</code>. See <code>docs/how_cc_works.md</code>.`,
	},
	{
		id: "viz",
		label: "components/viz",
		sub: "display compositor",
		col: 1,
		row: 3,
		group: 3,
		note: "<code>service/display/display.cc</code>, <code>surface_aggregator.cc</code>, <code>skia_renderer.cc</code>: aggregate frames and draw them.",
	},
	{
		id: "gpu",
		label: "gpu/ + skia",
		sub: "command buffer · Graphite",
		col: 2,
		row: 3,
		group: 3,
		note: "The GPU command buffer and its decoders (<code>gpu/command_buffer/service</code>), and Skia (<code>third_party/skia</code>), which turns paint ops into GPU work.",
	},
];

export const codeEdges: BoxEdge[] = [
	{ from: "content", to: "net" },
	{ from: "content", to: "html" },
	{ from: "html", to: "dom" },
	{ from: "dom", to: "css" },
	{ from: "css", to: "layout" },
	{ from: "layout", to: "paint" },
	{ from: "paint", to: "platform" },
	{ from: "platform", to: "cc" },
	{ from: "cc", to: "viz" },
	{ from: "viz", to: "gpu" },
	{ from: "html", to: "v8", dashed: true },
	{ from: "dom", to: "v8", dashed: true },
];

/* ── 7. V8's pipeline ─────────────────────────────────────────────────────────────────── */

const V8 =
	"https://chromium.googlesource.com/v8/v8/+/87d7094b57ea42ac78cc43b88db46808eca9829f/";
const v8code = (path: string) =>
	`<a href="${V8}${path}"><code>${path}</code></a>`;

export const v8Nodes: BoxNode[] = [
	{
		id: "src",
		label: "JS source",
		sub: "UTF-16 characters",
		col: 0,
		row: 0,
		group: 0,
		note: "Blink hands V8 the script text (from the parser, or a cached compile result). Large external scripts are compiled while they stream in, on a background thread.",
	},
	{
		id: "scan",
		label: "Scanner",
		sub: "characters → tokens",
		col: 1,
		row: 0,
		group: 0,
		note: `${v8code("src/parsing/scanner.h")}: a hand-written lexer that turns characters into tokens (identifiers, punctuators, literals) on demand, one token of look-ahead.`,
	},
	{
		id: "parse",
		label: "Parser / PreParser",
		sub: "tokens → AST",
		col: 2,
		row: 0,
		group: 0,
		note: `${v8code("src/parsing/parser-base.h")} holds the grammar, shared by the full <code>Parser</code> (builds the AST and resolves scopes) and the <code>PreParser</code> (${v8code("src/parsing/preparser.h")}), which only checks syntax and records which variables inner functions use. Functions not called right away are pre-parsed and fully parsed later, when first called (lazy compilation).`,
	},
	{
		id: "bcg",
		label: "BytecodeGenerator",
		sub: "AST → bytecode",
		col: 3,
		row: 0,
		group: 1,
		note: `${v8code("src/interpreter/bytecode-generator.cc")} walks the AST once and emits register-machine bytecode plus a constant pool. Each operation that can benefit from type feedback gets a slot number in the function's feedback vector.`,
	},
	{
		id: "ign",
		label: "Ignition",
		sub: "interpreter · feedback",
		col: 3,
		row: 1,
		group: 1,
		note: "Bytecode handlers (generated ahead of time from <code>src/interpreter/interpreter-generator.cc</code>) execute one bytecode each, using an accumulator and the frame's registers. Property accesses, calls and arithmetic record what they saw (maps, types) in the feedback vector.",
	},
	{
		id: "spark",
		label: "Sparkplug",
		sub: "baseline compiler",
		col: 2,
		row: 1,
		group: 2,
		note: `${v8code("src/baseline/baseline-compiler.cc")}: translates bytecode to machine code in one linear pass, without optimisation, keeping the interpreter's frame layout. Removes dispatch overhead; still uses the feedback vector.`,
	},
	{
		id: "mag",
		label: "Maglev",
		sub: "fast optimising JIT",
		col: 1,
		row: 1,
		group: 3,
		note: `${v8code("src/maglev/maglev-compiler.cc")}: builds an SSA graph from bytecode + feedback, specialises it (map checks, Smi arithmetic, inlining small functions) and generates code quickly. Compile time is an order of magnitude below Turbofan.`,
	},
	{
		id: "tf",
		label: "Turbofan",
		sub: "Turboshaft backend",
		col: 0,
		row: 1,
		group: 4,
		note: `${v8code("src/compiler/pipeline.cc")}: the top tier. Speculative optimisation over a graph IR (inlining, escape analysis, load elimination, bounds-check elimination); its lower half is the newer Turboshaft IR (<code>--turboshaft</code> is on by default). Runs on a background thread.`,
	},
	{
		id: "deopt",
		label: "Deoptimizer",
		sub: "back to bytecode",
		col: 0,
		row: 2,
		w: 2,
		group: 4,
		note: `${v8code("src/deoptimizer/deoptimizer.cc")}: when a speculation fails (a map check sees a new shape, an integer overflows), optimised code jumps to a deopt exit; the deoptimizer rebuilds the interpreter frame from the recorded state and execution continues in Ignition or Sparkplug.`,
	},
];

export const v8Edges: BoxEdge[] = [
	{ from: "src", to: "scan" },
	{ from: "scan", to: "parse" },
	{ from: "parse", to: "bcg" },
	{ from: "bcg", to: "ign" },
	{ from: "ign", to: "spark", label: "warm" },
	{ from: "spark", to: "mag", label: "hot" },
	{ from: "mag", to: "tf", label: "hotter" },
	{ from: "tf", to: "deopt", dashed: true },
	{ from: "mag", to: "deopt", dashed: true },
	{ from: "deopt", to: "ign", dashed: true, label: "resume" },
];

// One record per stage of the pipeline, for the StageIO figure: where it runs, what goes in,
// what it does in order, the functions that do it (linked to the pinned Chromium / V8 commits,
// with line numbers) and what comes out. Every function and line number was read from the
// sources at those commits; the numbers in `measured` come from the Chrome 158 trace of the
// example page.

const CR =
	"https://source.chromium.org/chromium/chromium/src/+/5ff9b21a37fbc784561076fb23670ae4694bb605:";
const V8 =
	"https://chromium.googlesource.com/v8/v8/+/87d7094b57ea42ac78cc43b88db46808eca9829f/";
const BL = "third_party/blink/renderer/";

export interface CodeRef {
	/** Function or type name. */
	fn: string;
	/** Path in the repository. */
	path: string;
	line: number;
	v8?: boolean;
}

export interface Stage {
	id: string;
	name: string;
	/** Process and thread it runs on. */
	where: string;
	input: string;
	steps: string[];
	code: CodeRef[];
	output: string;
	measured?: string;
}

export const codeHref = (c: CodeRef): string =>
	c.v8 ? `${V8}${c.path}#${c.line}` : `${CR}${c.path};l=${c.line}`;

export const stages: Stage[] = [
	{
		id: "navigate",
		name: "Navigation",
		where: "browser process, UI thread",
		input: "A URL and a frame to show it in (a <code>FrameTreeNode</code>).",
		steps: [
			"Create a <code>NavigationRequest</code>; run the start throttles (extensions, safe browsing, ...).",
			"Create a <code>NavigationURLLoader</code> and start it: the request goes to the network service.",
			"On the response headers, pick the <code>RenderFrameHost</code> (and so the renderer process) for the response's site.",
			"Run the response throttles, then send <code>CommitNavigation</code> to that renderer with the body's data pipe.",
		],
		code: [
			{
				fn: "NavigationRequest::BeginNavigation",
				path: "content/browser/renderer_host/navigation_request.cc",
				line: 2581,
			},
			{
				fn: "NavigationURLLoader::Create / Start",
				path: "content/browser/renderer_host/navigation_request.cc",
				line: 6545,
			},
			{
				fn: "NavigationRequest::OnResponseStarted",
				path: "content/browser/renderer_host/navigation_request.cc",
				line: 5187,
			},
			{
				fn: "RenderFrameHostManager::GetFrameHostForNavigation",
				path: "content/browser/renderer_host/navigation_request.cc",
				line: 5676,
			},
			{
				fn: "NavigationRequest::CommitNavigation",
				path: "content/browser/renderer_host/navigation_request.cc",
				line: 7455,
			},
		],
		output:
			"One Mojo call to the chosen renderer, <code>CommitNavigation</code>, carrying the URL and navigation parameters, the <code>URLResponseHead</code> and the body's data pipe.",
	},
	{
		id: "network",
		name: "Network service",
		where: "network service process (a utility process)",
		input:
			"A <code>network::ResourceRequest</code>: URL, method, headers, credentials mode.",
		steps: [
			"<code>URLLoader</code> wraps a <code>net::URLRequest</code>: DNS lookup, connect, TLS, send the request (or serve it from the HTTP cache).",
			"When the headers arrive, create a Mojo data pipe for the body and sniff the MIME type if needed.",
			"Send <code>OnReceiveResponse(head, body consumer handle)</code> to the client (the browser's navigation loader).",
			"Loop: read from the socket into the pipe whenever it has room (<code>ReadMore</code> → <code>DidRead</code>), then <code>OnComplete</code>.",
		],
		code: [
			{
				fn: "URLLoader::OnResponseStarted",
				path: "services/network/url_loader.cc",
				line: 1162,
			},
			{
				fn: "mojo::CreateDataPipe (body pipe)",
				path: "services/network/url_loader.cc",
				line: 1243,
			},
			{
				fn: "URLLoader::ReadMore",
				path: "services/network/url_loader.cc",
				line: 1478,
			},
			{
				fn: "URLLoader::DidRead",
				path: "services/network/url_loader.cc",
				line: 1649,
			},
		],
		output:
			"A <code>URLResponseHead</code> (status, headers, MIME type, charset, timing, TLS info) and the body as a byte stream in a data pipe; the bytes never pass through the browser process.",
	},
	{
		id: "commit",
		name: "Commit in the renderer",
		where: "renderer process, main thread",
		input:
			"The <code>CommitNavigation</code> parameters and the body data pipe.",
		steps: [
			"<code>RenderFrameImpl::CommitNavigation</code> builds <code>WebNavigationParams</code> and calls into Blink.",
			"<code>DocumentLoader::CommitNavigation</code> installs a new <code>Document</code> in the frame's <code>LocalDOMWindow</code> (and a new V8 context for it).",
			"<code>CreateParserPostCommit</code> creates the <code>HTMLDocumentParser</code>; the browser is told <code>DidCommitNavigation</code>.",
			"Body chunks arrive (<code>BodyDataReceived</code>) and are handed to the parser with <code>AppendBytes</code>.",
		],
		code: [
			{
				fn: "DocumentLoader::CommitNavigation",
				path: `${BL}core/loader/document_loader.cc`,
				line: 3041,
			},
			{
				fn: "LocalDOMWindow::InstallNewDocument (call)",
				path: `${BL}core/loader/document_loader.cc`,
				line: 3206,
			},
			{
				fn: "DocumentLoader::CreateParserPostCommit",
				path: `${BL}core/loader/document_loader.cc`,
				line: 3468,
			},
			{
				fn: "DocumentLoader::BodyDataReceived",
				path: `${BL}core/loader/document_loader.cc`,
				line: 1373,
			},
		],
		output:
			"An empty <code>Document</code> with a parser attached, and a stream of byte chunks feeding it.",
		measured:
			"CommitNavigation took 1.19 ms, of which creating the V8 context took 0.39 ms.",
	},
	{
		id: "parse",
		name: "HTML parser",
		where: "renderer process, main thread (look-ahead scanning on a worker)",
		input: "Byte chunks of the response body.",
		steps: [
			"Decode bytes to UTF-16 with the encoding from the header, a BOM or a <code>&lt;meta charset&gt;</code> in the first 1024 bytes.",
			"<code>PumpTokenizer</code>: repeatedly ask <code>HTMLTokenizer::NextToken</code> for the next token.",
			"Hand each token to <code>HTMLTreeBuilder::ConstructTree</code>, which picks the rule for the current insertion mode and creates, inserts, pops or ignores.",
			"After every token, check the clock: yield the main thread after 10 ms (only once out of <code>&lt;head&gt;</code>), or when higher-priority work is waiting.",
			"At <code>&lt;/script&gt;</code>, stop and run the script (or wait for it to download).",
		],
		code: [
			{
				fn: "HTMLDocumentParser::AppendBytes",
				path: `${BL}core/html/parser/html_document_parser.cc`,
				line: 1475,
			},
			{
				fn: "HTMLDocumentParser::PumpTokenizer",
				path: `${BL}core/html/parser/html_document_parser.cc`,
				line: 757,
			},
			{
				fn: "HTMLTokenizer::NextToken",
				path: `${BL}core/html/parser/html_tokenizer.cc`,
				line: 244,
			},
			{
				fn: "HTMLTreeBuilder::ProcessStartTagForInBody",
				path: `${BL}core/html/parser/html_tree_builder.cc`,
				line: 801,
			},
			{
				fn: "HTMLConstructionSite::AttachOrFosterParent",
				path: `${BL}core/html/parser/html_construction_site.cc`,
				line: 368,
			},
			{
				fn: "HTMLParserScriptRunner::ProcessScriptElementInternal",
				path: `${BL}core/script/html_parser_script_runner.cc`,
				line: 571,
			},
		],
		output:
			"The DOM: a tree of <code>Node</code>s (<code>Document</code>, <code>Element</code>s, <code>Text</code>), each with parent, first/last child and sibling pointers; plus <code>StyleSheetContents</code> for each <code>&lt;style&gt;</code>, and scripts run along the way.",
		measured:
			"ParseHTML took 0.66 ms, including the CSS parse (35 µs) and running the script (0.39 ms).",
	},
	{
		id: "script",
		name: "Running a script",
		where: "renderer process, main thread (V8 on the same thread)",
		input:
			"A <code>ScriptLoader</code> with the script's source text, in a parser-blocking slot.",
		steps: [
			"<code>PrepareScript</code> decides the scheduling type: inline parser-blocking here.",
			"Perform a microtask checkpoint, then compile with <code>v8::ScriptCompiler::Compile</code> (V8 parses the top level eagerly and inner functions lazily) and run with <code>v8::Script::Run</code>.",
			'Calls into the DOM go through generated bindings: <code>document.getElementById</code> looks up the id map of the tree scope; the <code>textContent</code> setter converts 7 to the string "7".',
			"<code>Node::setTextContent</code> removes the old text node and appends a new one, which marks the span for style recalc and schedules a frame.",
		],
		code: [
			{
				fn: "HTMLParserScriptRunner::ProcessScriptElementInternal",
				path: `${BL}core/script/html_parser_script_runner.cc`,
				line: 571,
			},
			{
				fn: "V8ScriptRunner::CompileScript",
				path: `${BL}bindings/core/v8/v8_script_runner.cc`,
				line: 343,
			},
			{
				fn: "script->Run",
				path: `${BL}bindings/core/v8/v8_script_runner.cc`,
				line: 544,
			},
			{ fn: "Node::setTextContent", path: `${BL}core/dom/node.cc`, line: 2386 },
		],
		output:
			'A changed DOM (span#total now holds a new text node "7") and dirty bits that schedule style, layout and a new frame.',
		measured: "EvaluateScript took 0.39 ms: compile 0.12 ms, run 0.26 ms.",
	},
	{
		id: "cssparse",
		name: "CSS parser",
		where: "renderer process, main thread",
		input: "The text of a style sheet.",
		steps: [
			"Tokenize into CSS tokens (ident, hash, delimiter, {, }, ...).",
			"For each rule, parse the selector list into a flat array of <code>CSSSelector</code>s (rightmost compound first).",
			"Parse the declaration block into a <code>CSSPropertyValueSet</code> (expanding shorthands such as <code>margin</code> and <code>font</code>); for external sheets, only find the end of the block and parse it later, on first use.",
			"Add every rule to the sheet's <code>StyleSheetContents</code>; later, the style engine files them into a <code>RuleSet</code>.",
		],
		code: [
			{
				fn: "CSSParserImpl::ParseStyleSheet",
				path: `${BL}core/css/parser/css_parser_impl.cc`,
				line: 492,
			},
			{
				fn: "CSSParserImpl::ConsumeStyleRule (lazy path)",
				path: `${BL}core/css/parser/css_parser_impl.cc`,
				line: 3106,
			},
			{
				fn: "CSSParserImpl::ConsumeStyleRuleContents",
				path: `${BL}core/css/parser/css_parser_impl.cc`,
				line: 3134,
			},
			{ fn: "RuleSet::AddRule", path: `${BL}core/css/rule_set.cc`, line: 836 },
			{
				fn: "RuleSet::FindBestBucketAndAdd",
				path: `${BL}core/css/rule_set.cc`,
				line: 588,
			},
		],
		output:
			"<code>StyleRule</code>s (selector array + property set) and a <code>RuleSet</code>: hash maps from id, class, attribute and tag to <code>RuleData</code> lists, each <code>RuleData</code> carrying the selector's position, specificity and ancestor Bloom-filter hashes.",
		measured: "Parsing the page's style sheet took 35 µs.",
	},
	{
		id: "style",
		name: "Style recalc",
		where: "renderer process, main thread",
		input:
			"The DOM with style-dirty bits, the RuleSets of every active sheet, and the parent's computed style.",
		steps: [
			"Walk the dirty part of the DOM in tree order, keeping the ancestors' ids, classes and tags in a Bloom filter.",
			"For each element, collect matching rules: user-agent, then user, presentational hints, then author (<code>MatchAllRules</code>), probing only the buckets for its id, classes, attributes and tag.",
			"Skip rules that the Bloom filters reject; skip matching entirely for rules wholly covered by their bucket; run <code>SelectorChecker</code> right to left for the rest.",
			"Look the matched declarations up in the <code>MatchedPropertiesCache</code>; on a miss, run the cascade (<code>StyleCascade::Apply</code>) and fill in inherited and initial values.",
			"Adjust (<code>StyleAdjuster</code>), store the <code>ComputedStyle</code> on the element, then build or update the layout tree.",
		],
		code: [
			{
				fn: "StyleEngine::RecalcStyle",
				path: `${BL}core/css/style_engine.cc`,
				line: 4156,
			},
			{
				fn: "StyleResolver::ResolveStyle",
				path: `${BL}core/css/resolver/style_resolver.cc`,
				line: 1425,
			},
			{
				fn: "StyleResolver::MatchAllRules",
				path: `${BL}core/css/resolver/style_resolver.cc`,
				line: 1326,
			},
			{
				fn: "ElementRuleCollector (fast reject loop)",
				path: `${BL}core/css/element_rule_collector.cc`,
				line: 597,
			},
			{
				fn: "StyleResolver::ApplyBaseStyleNoCache",
				path: `${BL}core/css/resolver/style_resolver.cc`,
				line: 1935,
			},
			{
				fn: "StyleEngine::RebuildLayoutTree",
				path: `${BL}core/css/style_engine.cc`,
				line: 4225,
			},
		],
		output:
			"An immutable, shared <code>ComputedStyle</code> per element (fields grouped into copy-on-write sub-structs so siblings share them), and the layout tree: one <code>LayoutObject</code> per box-generating node.",
		measured:
			"UpdateLayoutTree (style + layout tree) took 0.20 ms for 8 elements.",
	},
	{
		id: "layout",
		name: "Layout (LayoutNG)",
		where: "renderer process, main thread",
		input:
			"The layout tree with computed styles, and for the root a <code>ConstraintSpace</code> of the viewport size.",
		steps: [
			"<code>BlockNode::Layout</code> first checks the layout cache: same node, same constraint space and not dirty → return the previous result.",
			"Otherwise pick the algorithm for the box (block, flex, grid, table, ...) and run it.",
			"<code>BlockLayoutAlgorithm</code> walks the children: each in-flow child gets a constraint space (available width, margin strut, exclusions), is laid out recursively, and is placed at the cursor.",
			"Inline children go through <code>InlineNode</code>: collect text, segment, shape with HarfBuzz, break lines, build line boxes.",
			"If a child's position depends on collapsing margins not known yet, abort and re-run once the block-formatting-context offset is resolved.",
		],
		code: [
			{
				fn: "BlockNode::Layout",
				path: `${BL}core/layout/block_node.cc`,
				line: 407,
			},
			{
				fn: "DetermineAlgorithmAndRun",
				path: `${BL}core/layout/block_node.cc`,
				line: 156,
			},
			{
				fn: "BlockLayoutAlgorithm::Layout",
				path: `${BL}core/layout/block_layout_algorithm.cc`,
				line: 576,
			},
			{
				fn: "BlockLayoutAlgorithm::HandleInflow",
				path: `${BL}core/layout/block_layout_algorithm.cc`,
				line: 2301,
			},
			{
				fn: "BoxFragmentBuilder::ToBoxFragment (call)",
				path: `${BL}core/layout/block_layout_algorithm.cc`,
				line: 1543,
			},
		],
		output:
			"A <code>LayoutResult</code> per box holding an immutable <code>PhysicalBoxFragment</code>: its size, its children as (offset, fragment) links, baselines, overflow, and for blocks with text a flat <code>FragmentItems</code> list of line, text and inline-box items (each text item points at its shaped glyphs).",
		measured:
			"Layout took 3.19 ms, mostly loading the font on first use; shaping 0.05 ms.",
	},
	{
		id: "prepaint",
		name: "Pre-paint",
		where: "renderer process, main thread",
		input: "The fragment tree and computed styles.",
		steps: [
			"Walk the layout tree (<code>PrePaintTreeWalk</code>) in paint order.",
			"For each object, decide whether it needs its own transform, clip, effect or scroll node (<code>NeedsTransform</code>: a transform, a direct compositing reason such as <code>will-change: transform</code>, a backface-visibility hidden, ...).",
			"Create or update those nodes, linked to the nearest ancestor node in each tree, and record each object's <code>PropertyTreeState</code>.",
			"Invalidate paint for objects whose geometry or style changed.",
		],
		code: [
			{
				fn: "PrePaintTreeWalk::WalkTree",
				path: `${BL}core/paint/pre_paint_tree_walk.cc`,
				line: 83,
			},
			{
				fn: "FragmentPaintPropertyTreeBuilder::UpdateTransform",
				path: `${BL}core/paint/paint_property_tree_builder.cc`,
				line: 1748,
			},
			{
				fn: "NeedsTransform",
				path: `${BL}core/paint/paint_property_tree_builder.cc`,
				line: 1462,
			},
		],
		output:
			"Four property trees (transform, clip, effect, scroll) of <code>*PaintPropertyNode</code>s, and per object a <code>PropertyTreeState</code> = (transform node, clip node, effect node).",
		measured: "PrePaint took 0.09 ms.",
	},
	{
		id: "paint",
		name: "Paint",
		where: "renderer process, main thread",
		input: "The fragment tree, property trees, and last frame's display items.",
		steps: [
			"Walk the fragments in stacking order and, within a stacking context, in paint phases: block backgrounds, floats, foreground (text), outlines.",
			"Each painter first asks <code>DrawingRecorder::UseCachedDrawingIfPossible</code>: an unchanged object reuses last frame's display item.",
			"Otherwise a <code>DrawingRecorder</code> records Skia-like paint ops into a <code>PaintRecord</code> and appends a <code>DrawingDisplayItem</code>.",
			"<code>PaintChunker</code> starts a new chunk whenever the property-tree state changes, and marks a chunk solid-colour if one drawing covers it entirely.",
		],
		code: [
			{
				fn: "LocalFrameView::PaintTree",
				path: `${BL}core/frame/local_frame_view.cc`,
				line: 3332,
			},
			{
				fn: "BoxFragmentPainter::PaintInternal",
				path: `${BL}core/paint/box_fragment_painter.cc`,
				line: 815,
			},
			{
				fn: "DrawingRecorder::UseCachedDrawingIfPossible (pattern)",
				path: `${BL}core/paint/box_fragment_painter.cc`,
				line: 1505,
			},
			{
				fn: "PaintChunker::FinalizeLastChunkProperties",
				path: `${BL}platform/graphics/paint/paint_chunker.cc`,
				line: 374,
			},
		],
		output:
			"A <code>PaintArtifact</code>: a list of display items (client id, type, visual rect, <code>PaintRecord</code>) and a list of <code>PaintChunk</code>s (item range, property-tree state, bounds, opaque rect, background colour, hit-test data).",
		measured: "Paint took 0.18 ms: 7 drawing ops in 2 chunks.",
	},
	{
		id: "layerize",
		name: "Layerize",
		where: "renderer process, main thread",
		input: "The <code>PaintArtifact</code> and the property trees.",
		steps: [
			"Turn each chunk into a <code>PendingLayer</code>; chunks that need their own layer (direct compositing reasons, scroll hit-test, foreign layers such as video) stay separate.",
			"Merge each pending layer into an earlier one when the merged state is compatible and nothing in between overlaps it (<code>PendingLayer::CanMerge</code>); this is the quadratic part.",
			"Create or reuse a <code>cc::Layer</code> for each pending layer: a <code>PictureLayer</code> holding the chunks' display items, or a <code>SolidColorLayer</code> for a solid-colour chunk.",
			"Convert the Blink property-tree nodes the layers use into cc's property trees (<code>PropertyTreeManager</code>).",
		],
		code: [
			{
				fn: "PaintArtifactCompositor::Update",
				path: `${BL}platform/graphics/compositing/paint_artifact_compositor.cc`,
				line: 1157,
			},
			{
				fn: "PendingLayer::CanMerge",
				path: `${BL}platform/graphics/compositing/pending_layer.cc`,
				line: 209,
			},
			{
				fn: "PendingLayer::UsesSolidColorLayer",
				path: `${BL}platform/graphics/compositing/pending_layer.cc`,
				line: 725,
			},
			{
				fn: "PendingLayer::UpdateSolidColorLayer",
				path: `${BL}platform/graphics/compositing/pending_layer.cc`,
				line: 706,
			},
		],
		output:
			"A flat list of <code>cc::Layer</code>s on the main thread's <code>LayerTreeHost</code>, each with bounds, an offset and four property-tree node ids, plus cc's transform, clip, effect and scroll trees.",
		measured: "Layerize took 0.04 ms: 5 layers, 2 of which draw.",
	},
	{
		id: "commitcc",
		name: "Commit to the compositor",
		where: "renderer: main thread blocks, compositor thread copies",
		input:
			"The main thread's <code>LayerTreeHost</code>: layers, property trees, display lists.",
		steps: [
			"The compositor's scheduler sends <code>BeginMainFrame</code>; the main thread runs rAF callbacks and the lifecycle (style, layout, pre-paint, paint, layerize).",
			"<code>ProxyMain::BeginMainFrame</code> calls <code>WillCommit</code> and posts the commit to the compositor thread, then waits on a completion event.",
			"On the compositor thread, <code>ProxyImpl::ScheduledActionCommit</code> → <code>LayerTreeHostImpl::FinishCommit</code> copies everything into the pending <code>LayerTreeImpl</code>.",
			"The main thread is released and can run tasks again.",
		],
		code: [
			{
				fn: "ProxyMain::BeginMainFrame",
				path: "cc/trees/proxy_main.cc",
				line: 174,
			},
			{
				fn: "completion_event->Wait()",
				path: "cc/trees/proxy_main.cc",
				line: 792,
			},
			{
				fn: "ProxyImpl::ScheduledActionCommit",
				path: "cc/trees/proxy_impl.cc",
				line: 878,
			},
			{
				fn: "SchedulerStateMachine::NextAction",
				path: "cc/scheduler/scheduler_state_machine.cc",
				line: 712,
			},
		],
		output:
			"A pending tree on the compositor thread: <code>LayerImpl</code>s with their own copy of the property trees and raster sources.",
		measured: "Commit took 0.05 ms.",
	},
	{
		id: "raster",
		name: "Tiles and raster",
		where:
			"renderer compositor thread + raster worker; GPU process main thread",
		input: "The pending tree's picture layers and the viewport.",
		steps: [
			"Split each picture layer into tiles (<code>TileSizeCalculator</code>) and give each a priority by distance to the viewport (<code>PrepareTiles</code>).",
			"Within the GPU memory budget, check whether a tile is one solid colour (at most 5 paint ops); if not, schedule a raster task.",
			"The raster worker serialises the tile's paint ops into the GPU command buffer (<code>RasterCHROMIUM</code>).",
			"In the GPU process, <code>RasterDecoderImpl::DoRasterCHROMIUM</code> deserialises each op and replays it on a Skia canvas backed by the tile's GPU texture.",
			"When every tile needed for the viewport is ready, the pending tree activates.",
		],
		code: [
			{
				fn: "TileSizeCalculator::CalculateTileSize",
				path: "cc/layers/tile_size_calculator.cc",
				line: 126,
			},
			{
				fn: "TileManager (solid colour analysis)",
				path: "cc/tiles/tile_manager.cc",
				line: 951,
			},
			{
				fn: "BeginRasterCHROMIUM / RasterCHROMIUM",
				path: "cc/raster/gpu_raster_buffer_provider.cc",
				line: 310,
			},
			{
				fn: "RasterDecoderImpl::DoRasterCHROMIUM",
				path: "gpu/command_buffer/service/raster_decoder.cc",
				line: 2845,
			},
			{
				fn: "ProxyImpl::ScheduledActionActivateSyncTree",
				path: "cc/trees/proxy_impl.cc",
				line: 919,
			},
		],
		output:
			"GPU textures (shared images) holding each tile's pixels, and an active tree ready to draw.",
		measured:
			"One tile (320 × 256) for layer 8; the raster task took 0.35 ms on the worker. The badge needed no raster.",
	},
	{
		id: "draw",
		name: "Draw and display",
		where: "renderer compositor thread; GPU process Viz thread",
		input: "The active tree, with tiles ready.",
		steps: [
			"<code>LayerTreeHostImpl::PrepareToDraw</code> computes draw properties and asks every layer to append quads: a <code>TileDrawQuad</code> per ready tile, a <code>SolidColorDrawQuad</code> for a solid-colour layer or tile.",
			"Submit the <code>CompositorFrame</code> to Viz (<code>SubmitCompositorFrame</code>).",
			"At the next display refresh, <code>Display::DrawAndSwap</code> aggregates the frames of all clients (<code>SurfaceAggregator</code>), removes overdraw, and lets <code>SkiaRenderer</code> draw every quad.",
			"Swap: on macOS the result is handed to Core Animation, which composites it on screen.",
		],
		code: [
			{
				fn: "TileBasedLayerImpl (TileDrawQuad / SolidColorDrawQuad)",
				path: "cc/layers/tile_based_layer_impl.h",
				line: 587,
			},
			{
				fn: "LayerTreeHostImpl::PrepareToDraw",
				path: "cc/trees/layer_tree_host_impl.cc",
				line: 1690,
			},
			{
				fn: "Display::DrawAndSwap",
				path: "components/viz/service/display/display.cc",
				line: 780,
			},
			{
				fn: "SkiaRenderer::DoDrawQuad",
				path: "components/viz/service/display/skia_renderer.cc",
				line: 1603,
			},
		],
		output:
			"A <code>CompositorFrame</code> (metadata, resource list, render passes; each pass a list of quads with a shared transform, clip and opacity), then pixels on the screen.",
		measured:
			"Draw at 7.18 ms; swap at 16.05 ms on the next refresh; first contentful paint 16.22 ms.",
	},
	{
		id: "v8",
		name: "V8: from source to machine code",
		where: "renderer main thread (compilers partly on worker threads)",
		input: "JavaScript source text.",
		steps: [
			"Scan and parse: top-level code fully, inner functions only pre-parsed unless they look immediately invoked.",
			"Generate bytecode and a feedback-slot layout for each function when it is first called.",
			"Interpret with Ignition: each bytecode handler does its work, may record type feedback, charges the interrupt budget on loops and returns, and tail-calls the next handler.",
			"When the budget runs out, <code>TieringManager</code> allocates the feedback vector and queues Sparkplug, then later Maglev and Turbofan.",
			"Optimised code checks its assumptions (maps, Smi ranges) and deoptimises back to the interpreter when they fail.",
		],
		code: [
			{
				fn: "Parser::ParseFunctionLiteral (is_lazy)",
				path: "src/parsing/parser.cc",
				line: 2916,
				v8: true,
			},
			{
				fn: "IGNITION_HANDLER(GetNamedProperty)",
				path: "src/interpreter/interpreter-generator.cc",
				line: 610,
				v8: true,
			},
			{
				fn: "InterpreterAssembler::UpdateInterruptBudget",
				path: "src/interpreter/interpreter-assembler.cc",
				line: 1179,
				v8: true,
			},
			{
				fn: "TieringManager::ShouldOptimize",
				path: "src/execution/tiering-manager.cc",
				line: 434,
				v8: true,
			},
			{ fn: "IC::SetCache", path: "src/ic/ic.cc", line: 1008, v8: true },
		],
		output:
			"Bytecode arrays, feedback vectors with type information, and, for hot functions, optimised machine code (Sparkplug, Maglev, Turbofan) installed on the function.",
	},
];

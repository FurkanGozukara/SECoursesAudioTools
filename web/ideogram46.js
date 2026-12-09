import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// Live readout for the Ideogram 4.6 gallery (profile ideogram46_images in edit_gallery.js): reference tokens against
// Ideogram's 20,480 budget and the result size, computed with the same rules as ideogram46_nodes.py (Ideogram's
// pipeline: references capped at 4096x4096 pixels and floored to the 32 px token grid; edits follow image 1's shape).
const TOKEN_SIDE = 32;
const MAX_TOKENS = 20480;
const MAX_PIXELS = 4096 * 4096;
const sizeCache = new Map();

function snap(w, h) {
    const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (w * h)));
    return [Math.max(TOKEN_SIDE, Math.floor(Math.floor(w * scale) / TOKEN_SIDE) * TOKEN_SIDE),
            Math.max(TOKEN_SIDE, Math.floor(Math.floor(h * scale) / TOKEN_SIDE) * TOKEN_SIDE)];
}

function fitArea(w, h, area, multiple = 16) {
    const scale = Math.sqrt(area / (w * h));
    return [Math.max(multiple, Math.round(w * scale / multiple) * multiple), Math.max(multiple, Math.round(h * scale / multiple) * multiple)];
}

const tokens = sizes => sizes.reduce((sum, [w, h]) => sum + Math.floor(w / TOKEN_SIDE) * Math.floor(h / TOKEN_SIDE), 0);

function referenceSizes(sizes, result) {
    let base = sizes.map(([w, h]) => snap(w, h));
    if (result) {
        const area = result[0] * result[1];
        base = base.map(([w, h]) => (w * h > area ? snap(...fitArea(w, h, area)) : [w, h]));
    }
    let target = base, factor = 1;
    while (tokens(target) > MAX_TOKENS) {
        factor *= Math.sqrt(MAX_TOKENS / tokens(target)) * 0.999;
        target = base.map(([w, h]) => snap(Math.max(TOKEN_SIDE, Math.floor(w * factor)), Math.max(TOKEN_SIDE, Math.floor(h * factor))));
    }
    return { sizes: target, tokens: tokens(target), scaled: factor < 1 };
}

function resultSize(mode, first, width, height) {
    let size;
    if (!first || mode.startsWith("Exact")) size = [Math.floor(width / 16) * 16, Math.floor(height / 16) * 16];
    else if (mode.startsWith("Original")) size = snap(first[0], first[1]);
    else {
        size = fitArea(first[0], first[1], width * height);
        if (size[0] * size[1] > MAX_PIXELS) size = fitArea(size[0], size[1], MAX_PIXELS - 1).map(v => Math.floor(v / 16) * 16);
    }
    return size;
}

function widgetValue(graph, node, name) {
    const input = node.inputs?.find(i => i.name === name || i.widget?.name === name);
    if (input?.link != null) {
        const link = graph.links?.[input.link] ?? graph.links?.get?.(input.link);
        const origin = link && graph.getNodeById(link.origin_id);
        const outName = origin?.outputs?.[link.origin_slot]?.name;
        const widget = origin?.widgets?.find(w => w.name === outName) ?? origin?.widgets?.find(w => w.name === name);
        if (widget) return widget.value;
    }
    return node.widgets?.find(w => w.name === name)?.value;
}

async function imageSize(file) {
    if (sizeCache.has(file)) return sizeCache.get(file);
    try {
        const response = await api.fetchApi("/secourses/media_info", {
            method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ files: [file] }),
        });
        const info = response.status === 200 ? (await response.json())?.[file] : null;
        if (info?.width && info?.height) {
            sizeCache.set(file, [info.width, info.height]);
            return sizeCache.get(file);
        }
    } catch (error) { /* readout only */ }
    return null;
}

async function refresh(node) {
    const ui = node.__refGallery;
    const graph = node.graph ?? app.graph;
    if (!ui || !graph) return;
    const encode = (graph._nodes ?? graph.nodes ?? []).find(n => (n.comfyClass ?? n.type) === "SEIdeogram46Encode");
    const images = ui.state.images ?? [];
    const sizes = (await Promise.all(images.map(entry => imageSize(entry.file)))).filter(Boolean);
    let text;
    if (!encode) {
        text = `${images.length} image${images.length === 1 ? "" : "s"} (empty = text to image)`;
    } else {
        const mode = String(widgetValue(graph, encode, "size_mode") ?? "Auto");
        const width = Number(widgetValue(graph, encode, "width") ?? 2048), height = Number(widgetValue(graph, encode, "height") ?? 2048);
        const [w, h] = resultSize(mode, images.length && sizes.length ? sizes[0] : null, width, height);
        const mp = (w * h / 1e6).toFixed(1);
        const problem = w * h > MAX_PIXELS ? " - over 16.7 MP, lower the size" : Math.max(w / h, h / w) > 6 ? " - over 6:1, change the shape" : "";
        if (!images.length) text = `Text to image - result ${w}x${h} (${mp} MP)${problem}`;
        else {
            const matchResult = String(widgetValue(graph, encode, "reference_size") ?? "").startsWith("Match");
            const refs = referenceSizes(sizes, matchResult ? [w, h] : null);
            const pct = Math.round(100 * refs.tokens / MAX_TOKENS);
            text = `${images.length} image${images.length === 1 ? "" : "s"} - ${refs.tokens.toLocaleString("en-US")} / 20,480 reference tokens (${pct}%)`
                + `${refs.scaled ? ", scaled to fit" : ""} - result ${w}x${h} (${mp} MP)${problem}`;
            ui.counter.title = refs.sizes.map(([rw, rh], i) => `image ${i + 1}: encoded at ${rw}x${rh}`).join("\n");
        }
    }
    if (node.__ideogram46Readout !== text) {
        node.__ideogram46Readout = text;
        ui.render();
    }
}

function attach(node) {
    if (!node.properties?.ideogram46_images || node.__ideogram46Attached) return;
    node.__ideogram46Attached = true;
    let timer = null;
    const schedule = () => {
        clearTimeout(timer);
        timer = setTimeout(() => node.graph && refresh(node), 300);
    };
    api.addEventListener("graphChanged", schedule);
    const removed = node.onRemoved;
    node.onRemoved = function () {
        api.removeEventListener("graphChanged", schedule);
        return removed?.apply(this, arguments);
    };
    const poll = setInterval(() => {
        if (!node.graph) return clearInterval(poll);
        const key = (node.__refGallery?.state.images ?? []).map(e => e.file).join("|");
        if (key !== node.__ideogram46Key) {
            node.__ideogram46Key = key;
            schedule();
        }
    }, 1000);
    schedule();
}

app.registerExtension({
    name: "SECourses.Ideogram46Readout",
    loadedGraphNode: node => setTimeout(() => attach(node), 0),
    nodeCreated: node => setTimeout(() => attach(node), 0),
});

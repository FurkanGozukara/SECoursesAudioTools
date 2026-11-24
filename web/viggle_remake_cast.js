import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// Viggle Remake Plan: "Find the people in my video" lists every actor of the gallery's video by face; the user picks the
// photo that replaces each one. The choice is stored in the node's hidden "people" widget as JSON (actor face embeddings
// and photo numbers), which the Plan node matches against the faces of every keyframe.

const CSS = `
.svr-cast{display:flex;flex-direction:column;gap:6px;font:12px sans-serif;color:var(--input-text,#ddd);padding:4px;overflow-y:auto}
.svr-cast button{padding:7px 10px;border-radius:6px;border:1px solid #6a5acd;background:#4b3f9e;color:#fff;font-weight:600;cursor:pointer}
.svr-cast button:disabled{opacity:.6;cursor:wait}
.svr-cast .svr-hint{opacity:.85;line-height:1.35}
.svr-cast .svr-rows{display:flex;flex-wrap:wrap;gap:8px}
.svr-cast .svr-row{display:flex;flex-direction:column;align-items:center;gap:4px;width:104px;padding:5px;border-radius:8px;background:rgba(255,255,255,.06);border:2px solid transparent}
.svr-cast .svr-row.svr-on{border-color:#7cf2a0}
.svr-cast .svr-row img.svr-face{width:92px;height:92px;border-radius:6px;object-fit:cover}
.svr-cast .svr-row select{width:96px;font-size:12px}
.svr-cast .svr-row img.svr-photo{width:40px;height:40px;border-radius:50%;object-fit:cover;display:none}
`;

function viewURL(annotated) {
    const match = /^(.*?) \[(input|output|temp)\]$/.exec(annotated || "");
    let name = annotated || "", type = "input", subfolder = "";
    if (match) { name = match[1]; type = match[2]; }
    const slash = name.lastIndexOf("/");
    if (slash !== -1) { subfolder = name.substring(0, slash); name = name.substring(slash + 1); }
    return api.apiURL(`/view?filename=${encodeURIComponent(name)}&type=${type}&subfolder=${encodeURIComponent(subfolder)}`);
}

function galleryState(node) {
    const input = node.inputs?.find(i => i.name === "references");
    const link = input?.link != null ? app.graph.links[input.link] : null;
    const gallery = link ? app.graph.getNodeById(link.origin_id) : null;
    const widget = gallery?.widgets?.find(w => w.name === "references");
    try { return JSON.parse(widget?.value || "{}"); } catch { return {}; }
}

function setup(node) {
    const people = node.widgets?.find(w => w.name === "people");
    if (!people || node.__viggleCast) return;
    node.__viggleCast = true;
    people.hidden = true;
    people.computeSize = () => [0, -4];
    if (!document.getElementById("svr-cast-css")) {
        const style = document.createElement("style");
        style.id = "svr-cast-css";
        style.textContent = CSS;
        document.head.append(style);
    }
    const root = document.createElement("div");
    root.className = "svr-cast";
    const button = document.createElement("button");
    button.textContent = "🔍 Find the people in my video";
    const hint = document.createElement("div");
    hint.className = "svr-hint";
    const rows = document.createElement("div");
    rows.className = "svr-rows";
    root.append(button, hint, rows);

    const read = () => { try { return JSON.parse(people.value || "{}"); } catch { return {}; } };
    const write = data => { people.value = JSON.stringify(data); people.callback?.(people.value); node.setDirtyCanvas(true, true); };

    const render = () => {
        const data = read();
        const photos = (galleryState(node).images || []);
        rows.replaceChildren();
        const list = data.people || [];
        const chosen = list.filter(p => p.photo > 0).length;
        hint.textContent = list.length
            ? `Pick the photo for each person to replace (${chosen} chosen). Others stay as they are. Your text can still describe them.`
            : "Optional, recommended with 2+ people: click to find everyone in your video by face, then choose who becomes which photo. Without it, your sentences decide (e.g. 'Elon Musk (@image1) replaces the man on the right').";
        for (const p of list) {
            const row = document.createElement("div");
            row.className = "svr-row" + (p.photo > 0 ? " svr-on" : "");
            const face = document.createElement("img");
            face.className = "svr-face";
            face.src = p.thumb;
            face.title = `Seen in ${p.count} sampled frames, clearest at ${(p.frame / 24).toFixed(1)} s`;
            const select = document.createElement("select");
            select.append(new Option("keep as is", "0"));
            const count = Math.max(4, photos.length);
            for (let i = 1; i <= count; i++) select.append(new Option(`→ @image${i}`, String(i)));
            select.value = String(p.photo || 0);
            const thumb = document.createElement("img");
            thumb.className = "svr-photo";
            const showThumb = () => {
                const entry = photos[(+select.value) - 1];
                thumb.style.display = entry ? "block" : "none";
                if (entry) thumb.src = viewURL(entry.file);
            };
            showThumb();
            select.addEventListener("change", () => {
                p.photo = +select.value;
                write(data);
                row.classList.toggle("svr-on", p.photo > 0);
                showThumb();
                hint.textContent = `Pick the photo for each person to replace (${(data.people || []).filter(x => x.photo > 0).length} chosen). Others stay as they are.`;
            });
            row.append(face, select, thumb);
            rows.append(row);
        }
    };

    button.addEventListener("click", async () => {
        const video = (galleryState(node).videos || [])[0];
        if (!video) {
            hint.textContent = "Add your video to the gallery first (it becomes @video1).";
            return;
        }
        button.disabled = true;
        button.textContent = "Finding people…";
        try {
            const response = await api.fetchApi("/secourses/viggle_remake/find_people", {
                method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({entry: video})});
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || response.statusText);
            const old = read().people || [];
            // keep earlier choices for the same actors (same face) when searching again
            const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
            for (const p of result.people) {
                const prev = old.find(o => o.embedding && dot(o.embedding, p.embedding) > 0.6);
                p.photo = prev ? prev.photo : 0;
            }
            write({people: result.people, video: video.file});
            render();
            hint.textContent = `${result.people.length} people found in ${result.seconds} s. ` + hint.textContent;
        } catch (error) {
            hint.textContent = "Find people failed: " + (error?.message || error);
        } finally {
            button.disabled = false;
            button.textContent = "🔍 Find the people in my video";
        }
    });

    const mode = node.widgets?.find(w => w.name === "mode");
    const isEdit = () => String(mode?.value || "").startsWith("Video edit");
    const height = () => {
        if (isEdit()) return 0;
        const perLine = Math.max(1, Math.floor((node.size[0] - 30) / 112));
        return 110 + Math.ceil((read().people || []).length / perLine) * 168;
    };
    const widget = node.addDOMWidget("viggle_cast", "viggle_cast", root, {
        serialize: false, hideOnZoom: false, getMinHeight: height, getMaxHeight: height});
    const showForMode = () => { root.style.display = isEdit() ? "none" : "flex"; node.setDirtyCanvas(true, true); };
    if (mode) {
        const callback = mode.callback;
        mode.callback = function (...args) { const r = callback?.apply(this, args); showForMode(); return r; };
    }
    showForMode();
    render();
    const resize = () => { node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]); node.setDirtyCanvas(true, true); };
    new ResizeObserver(() => { if ((read().people || []).length) resize(); }).observe(rows);
}

app.registerExtension({
    name: "SECourses.ViggleRemakeCast",
    nodeCreated(node) {
        if (node.comfyClass === "SEViggleRemakePlan") setTimeout(() => setup(node), 0);
    },
    loadedGraphNode(node) {
        if (node.comfyClass === "SEViggleRemakePlan") setTimeout(() => setup(node), 0);
    },
});

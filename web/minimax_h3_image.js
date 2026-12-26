import { app } from "../../../scripts/app.js";

// MiniMax H3 Image Task + Source Photo: only the settings of the chosen task are shown, plus mask and clear buttons.
const NONE = "(none - disabled)";
const TASK_WIDGETS = {
    strength: "Image to image",
    left: "Outpaint",
    top: "Outpaint",
    right: "Outpaint",
    bottom: "Outpaint",
    zoom_to_painted_area: "Inpaint",
};
const LABELS = {
    strength: "strength (1 = free, 0.5 = nearly the photo)",
    left: "add left %",
    top: "add top %",
    right: "add right %",
    bottom: "add bottom %",
    zoom_to_painted_area: "zoom into the painted area",
    image: "source photo",
};

function clearPreview(node) {
    delete app.nodeOutputs?.[String(node.id)];
    delete app.nodePreviewImages?.[String(node.id)];
    node.imgs = null;
    node.images = null;
    node.imageIndex = null;
}

function showTask(node) {
    const widget = name => node.widgets.find(w => w.name === name);
    const task = String(widget("task")?.value ?? "");
    const create = task.startsWith("Create");
    for (const [name, owner] of Object.entries(TASK_WIDGETS)) {
        const target = widget(name);
        if (target) target.hidden = !task.startsWith(owner);
    }
    for (const name of ["image", "upload", "h3_clear"]) {
        const target = widget(name);
        if (target) target.hidden = create;
    }
    const paint = widget("h3_paint");
    if (paint) paint.hidden = !task.startsWith("Inpaint");
    // The preview follows the photo: hidden with it for Create, back with the task that uses it
    const image = widget("image");
    if (create) clearPreview(node);
    else if (image && image.value !== NONE && !node.imgs?.length) image.callback?.call(image, image.value);
    node.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "SECourses.MiniMaxH3Image",
    nodeCreated(node) {
        if (node.comfyClass !== "SEH3ImageSource") return;
        const image = node.widgets.find(w => w.name === "image");
        const task = node.widgets.find(w => w.name === "task");
        const upload = node.widgets.find(w => w.name === "upload");
        if (upload) upload.serialize = false;
        for (const [name, label] of Object.entries(LABELS)) {
            const widget = node.widgets.find(w => w.name === name);
            if (widget) widget.label = label;
        }
        const original = image.callback;
        image.callback = function (value) {
            if (value === NONE) {
                clearPreview(node);
                node.setDirtyCanvas(true, true);
                return;
            }
            return original?.apply(this, arguments);
        };
        const button = (name, label, action) => {
            const widget = node.addWidget("button", name, null, action);
            widget.label = label;
            widget.serialize = false;
            widget.options.serialize = false;
        };
        button("h3_paint", "Paint mask (area to change)", () => {
            if (image.value === NONE) {
                app.extensionManager.toast.add({ severity: "info", summary: "Choose or upload the source photo first", life: 3000 });
                return;
            }
            app.canvas.deselectAllNodes();
            app.canvas.selectNode(node);
            app.extensionManager.command.execute("Comfy.MaskEditor.OpenMaskEditor");
        });
        button("h3_clear", "Clear source photo + mask", () => {
            image.value = NONE;
            clearPreview(node);
            node.setDirtyCanvas(true, true);
        });
        const changed = task.callback;
        task.callback = function () {
            const result = changed?.apply(this, arguments);
            showTask(node);
            return result;
        };
        showTask(node);
    },
    loadedGraphNode(node) {
        if (node.comfyClass === "SEH3ImageSource") showTask(node);
    },
});

import { app } from "../../../scripts/app.js";

// Image-editing presets opt in with a gallery property. The gallery then takes images only, and its prompt box sends
// the text as typed: the frontend's dynamic-prompt pass would pick {a|b} with Math.random and could change a JSON
// caption, while the presets' prompt nodes resolve choices with the shared seed.
const PROFILES = {
    // Fibo 2.0: SEFibo2GalleryEncode
    fibo2_images_only: {
        hint: "Add, paste, remove or reorder images. One image: edit it. Several: refer to them as @image1, @image2 in the instruction. Empty gallery = text to image.",
        empty: "Optional images to edit: add, drop or paste. Leave empty for text to image.",
    },
    // MOSS-Image Edit: SEMossImageEditReferences
    moss_edit_images: {
        hint: "Add, paste, remove or reorder images. One image: edit it. Several: refer to them as image 1, image 2 in the instruction. The result has the first image's size.",
        empty: "Images to edit: add, drop or paste. The first image sets the result size.",
    },
    // MiniMax H3 Image: SEH3ImagePromptEnhance + SEH3ImageGalleryEncode
    h3_image_images: {
        hint: "Add, paste, remove or reorder up to 16 images. Empty gallery = text to image. With images, image 1 is the one edited; name the others as @image2, @image3 in the instruction.",
        empty: "Optional images to edit: add, drop or paste up to 16. Leave empty for text to image.",
        counter: count => `${count} / 16 images (empty = text to image)`,
    },
    // Ideogram 4.6: SEIdeogram46Prompt + SEIdeogram46Encode; web/ideogram46.js keeps the reference-token / result-size readout
    ideogram46_images: {
        hint: "Add, paste, remove or reorder images. Empty gallery = text to image. With images, image 1 is the one edited; name the others as image 2, image 3 (or @image2) in the instruction.",
        empty: "Optional images to edit: add, drop or paste. Leave empty for text to image.",
        counter: (count, videos, node) => node?.__ideogram46Readout ?? `${count} image${count === 1 ? "" : "s"} (empty = text to image)`,
    },
    // LongCat Avatar 1.6: SELongCatAvatarInputs (prompt box + optional identity photo + folder batches)
    longcat_avatar: {
        hint: "Optional: add the person's photo here (@image1) instead of 2. OPTIONAL IMAGE. + Prompt makes one video per prompt. A folder batch pairs name.txt with name.png/jpg and name.wav/mp3.",
        empty: "Optional identity photo (@image1). Or use 2. OPTIONAL IMAGE, or no photo for audio + text.",
        counter: count => `${count} photo${count === 1 ? "" : "s"} (the first one is used)`,
        button: "+ Add identity photo",
        keep: ["match_batch_init_media"],
    },
    // Vidu S3 Avatar Mini: SEViduS3Inputs (prompt box + up to 3 reference images + folder batches)
    vidu_s3_avatar: {
        hint: "Optional: up to 3 reference images (clothing, a prop, a background) named @image1 to @image3 in the prompt. The portrait goes in 2. PHOTO OR VIDEO. + Prompt makes one video per prompt. A folder batch pairs name.txt with name.png/jpg and name.wav/mp3.",
        empty: "Optional reference images (@image1 to @image3): drop, paste or + Add. The portrait goes in 2. PHOTO OR VIDEO.",
        counter: count => `${count} reference image${count === 1 ? "" : "s"} (up to 3 are used)`,
        button: "+ Add reference images",
        keep: ["match_batch_init_media"],
    },
    // SenseNova Realita: SERealitaScript (prompt box + optional photo + folder batches)
    realita: {
        hint: "The photo goes in 2. PHOTO (or add it here). + Prompt makes one video per prompt. A folder batch pairs name.txt with name.png/jpg and name.wav/mp3.",
        empty: "Optional photo (instead of 2. PHOTO): drop, paste or + Add.",
        counter: count => `${count} photo${count === 1 ? "" : "s"} (the first one is used)`,
        button: "+ Add photo",
        keep: ["match_batch_init_media"],
    },
    // Viggle Remake: SEViggleRemakePlan (@video1 = the clip to remake, @image1..@image4 = the new characters)
    viggle_remake: {
        hint: "Add your video (@video1; trim it with ✂ Load + trim) and photos of the new characters (@image1 to @image4). Then write who becomes whom, e.g. 'Elon Musk (@image1) replaces the man in the dark blazer'. For a video edit, write the change.",
        empty: "Your video (@video1) + photos of the new characters (@image1, @image2...). Drop, paste or ➕ Add.",
        counter: (images, videos) => `${videos} video${videos === 1 ? "" : "s"} (the first is remade), ${images} photo${images === 1 ? "" : "s"}`,
        button: "➕ Add video + photos",
        accept: "image/*,video/*",
        trim: true,
    },
};

function configureGallery(node) {
    const profile = PROFILES[Object.keys(PROFILES).find(key => node.properties?.[key])];
    if (!profile || !node.__refGallery) return;
    const ui = node.__refGallery;
    if (!ui.editProfileInstalled) {
        ui.editProfileInstalled = true;
        const render = ui.render.bind(ui);
        ui.render = () => {
            render();
            const count = ui.state.images.length;
            ui.counter.textContent = profile.counter ? profile.counter(count, ui.state.videos?.length ?? 0, node) : `${count} image${count === 1 ? "" : "s"} to edit (up to 4 recommended)`;
            ui.soundtrackHint.style.setProperty("display", "none", "important");
        };
    }
    ui.fileInput.accept = profile.accept ?? "image/*";
    ui.addButton.textContent = profile.button ?? "+ Add images to edit";
    ui.addButton.title = profile.hint;
    ui.root.classList.add("secourses-flux3-gallery");
    ui.minContentHeight = () => 360;
    ui.cardsWrap.style.maxHeight = "128px";
    ui.root.style.overflowY = "auto";
    ui.empty.textContent = profile.empty;
    ui.promptWidget.serializeValue = () => ui.promptWidget.value;
    if (!profile.trim) ui.trimToggle.style.display = "none";
    ui.continuationRow.style.display = "none";
    ui.mergeToggle.style.setProperty("display", "none", "important");
    for (const widget of node.widgets ?? []) {
        if (["video_fps", "max_seconds", "match_batch_init_media", "downscale_videos"].includes(widget.name)
            && !(profile.keep ?? []).includes(widget.name)) {
            widget.hidden = true;
            widget.computeSize = () => [0, -4];
        }
    }
    ui.refreshLayout();
    ui.render();
}

app.registerExtension({
    name: "SECourses.EditGallery",
    loadedGraphNode: configureGallery,
});

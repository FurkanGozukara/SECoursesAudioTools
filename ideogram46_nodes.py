"""Connect the SECourses prompt gallery and SwarmUI to native Ideogram 4.6 (ComfyUI #18322).

Ideogram 4.6 dev reads a JSON caption (text to image) or an instruction caption (editing with reference images), CFG-free
in 12 steps. ComfyUI's native nodes do the work: Ideogram46MagicPrompt writes the caption with the magic prompt LoRA,
CLIPTextEncode encodes it, the reference latents go in like ReferenceMultiLatent, Ideogram4Scheduler makes the sigmas and
Ideogram46Snapback restores unchanged pixels. These nodes feed them from the gallery and follow Ideogram's pipeline
(ideogram-oss/ideogram4.6 pipeline_ideogram4_6.py) where the native nodes leave it to the user: reference sizes on the
32 px token grid, the 20,480 reference-token budget, the result at image 1's size, and the caption key order the model
was trained on (caption_verifier.py).
"""

import inspect
import json
import math
import os
import re
import shutil
import sys

import torch

import comfy.model_management
import comfy.utils
from comfy_extras import nodes_ideogram4
from .fibo2_nodes import CHOICE, WEIGHT, gallery_images, parse_json_prompt

# SwarmUI's SwarmKSampler (schedulers ideogram4 / ideogram4turbo, used by the Ideogram 4 presets) calls ideogram4_sigmas
# without alpha, which ComfyUI made required for Ideogram 4.6. 0.5 is Ideogram 4's value, the one SwarmUI PR #1615 passes;
# once SwarmKSampler passes it, this default is never used.
_native_ideogram4_sigmas = nodes_ideogram4.ideogram4_sigmas
_alpha = inspect.signature(_native_ideogram4_sigmas).parameters.get("alpha")
if _alpha is not None and _alpha.default is inspect.Parameter.empty:
    def ideogram4_sigmas(num_steps, width, height, mu, std, alpha=0.5):
        return _native_ideogram4_sigmas(num_steps, width, height, mu, std, alpha)

    for _module in [nodes_ideogram4] + [m for m in list(sys.modules.values()) if getattr(m, "__dict__", {}).get("ideogram4_sigmas") is _native_ideogram4_sigmas]:
        _module.ideogram4_sigmas = ideogram4_sigmas

TOKEN_SIDE = 32                   # one reference token covers 32x32 pixels (VAE 16 x patch 2)
MAX_REFERENCE_TOKENS = 20480      # Ideogram4_6PipelineConfig.max_reference_tokens
MAX_PIXELS = 4096 * 4096          # max_reference_pixels and max_image_pixels
MAX_ASPECT = 6.0
MAGIC_MODES = ["On: the magic prompt writes the caption (official)", "Off: use my prompt or JSON caption exactly"]
SIZE_MODES = ["Auto: edits keep image 1's shape at the size below", "Original: edits keep image 1's own size (official, up to 16.7 MP)",
              "Exact: always the width and height below"]
REFERENCE_MODES = ["Original size (official, best detail)", "Match the result size (faster for big photos)"]
IMAGE_REF = re.compile(r"@(?:image|img|picture|pic)(\d+)\b", re.I)

TOP_KEYS = ("high_level_description", "style_description", "compositional_deconstruction")
STYLE_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
STYLE_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
COMPOSITION_KEYS = ("background", "elements")
ELEMENT_OBJ = ("type", "bbox", "desc", "color_palette")
ELEMENT_TEXT = ("type", "bbox", "text", "desc", "color_palette")
INSTRUCTION_KEYS = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
                    "style_change_instructions", "style_that_stay_the_same")
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def snap_reference(width, height):
    """Ideogram's _snap_reference_size: at most 4096x4096 pixels, both sides floored to the 32 px token grid."""
    scale = min(1.0, math.sqrt(MAX_PIXELS / float(width * height)))
    return max(TOKEN_SIDE, int(width * scale) // TOKEN_SIDE * TOKEN_SIDE), max(TOKEN_SIDE, int(height * scale) // TOKEN_SIDE * TOKEN_SIDE)


def reference_tokens(sizes):
    return sum((w // TOKEN_SIDE) * (h // TOKEN_SIDE) for w, h in sizes)


def reference_sizes(sizes, result=None):
    """Sizes the references are encoded at, and their token count. Original: Ideogram's own sizes. With a result size,
    references larger than the result are scaled to its area. Above the 20,480-token budget (where Ideogram's pipeline
    stops with an error) every reference is scaled down by the same factor until they fit."""
    base = [snap_reference(w, h) for w, h in sizes]
    if result is not None:
        area = result[0] * result[1]
        base = [snap_reference(*fit_area(w, h, area)) if w * h > area else (w, h) for w, h in base]
    target, factor = base, 1.0
    while reference_tokens(target) > MAX_REFERENCE_TOKENS:
        factor *= math.sqrt(MAX_REFERENCE_TOKENS / reference_tokens(target)) * 0.999
        target = [snap_reference(max(TOKEN_SIDE, int(w * factor)), max(TOKEN_SIDE, int(h * factor))) for w, h in base]
    return target, reference_tokens(target)


def fit_area(width, height, area, multiple=16):
    scale = math.sqrt(area / float(width * height))
    return max(multiple, round(width * scale / multiple) * multiple), max(multiple, round(height * scale / multiple) * multiple)


def check_size(width, height):
    if not (256 <= width <= 8192 and 256 <= height <= 8192):
        raise ValueError(f"Ideogram 4.6 makes images from 256 to 8192 pixels per side; {width}x{height} is outside that.")
    if width * height > MAX_PIXELS:
        raise ValueError(f"Ideogram 4.6 makes images of at most 4096x4096 pixels (16.7 MP) in total; {width}x{height} is {width * height / 1e6:.1f} MP.")
    if max(width / height, height / width) > MAX_ASPECT:
        raise ValueError(f"Ideogram 4.6 supports aspect ratios up to 6:1; {width}x{height} is {max(width / height, height / width):.2f}:1.")


def result_size(size_mode, first_image, width, height):
    """The generated size (multiples of 16). Text to image and Exact: the width and height inputs. Original: image 1's size on
    the 32 px grid, as Ideogram's pipeline does. Auto: image 1's aspect ratio at the area of the width and height inputs."""
    if size_mode not in SIZE_MODES:
        raise ValueError(f"Unknown size mode: {size_mode}")
    if first_image is None or size_mode == SIZE_MODES[2]:
        size = (int(width) // 16 * 16, int(height) // 16 * 16)
    elif size_mode == SIZE_MODES[1]:
        size = snap_reference(first_image.shape[2], first_image.shape[1])
    else:
        size = fit_area(first_image.shape[2], first_image.shape[1], int(width) * int(height))
        if size[0] * size[1] > MAX_PIXELS:
            size = fit_area(size[0], size[1], MAX_PIXELS - 1)
            size = (size[0] // 16 * 16, size[1] // 16 * 16)
    check_size(*size)
    return size


def ordered(value, order):
    """The dict with the known keys in the trained order, unknown keys kept after them."""
    return {**{k: value[k] for k in order if k in value}, **{k: v for k, v in value.items() if k not in order}}


def canonical_caption(caption):
    """Ideogram's caption schema (caption_verifier.py): keys in the trained order, plus the warnings its verifier would give."""
    warnings = []
    if "instruction_caption" in caption:
        ic = caption["instruction_caption"]
        if not isinstance(ic, dict):
            raise ValueError("instruction_caption must be a JSON object.")
        warnings += [f"instruction_caption is missing {k}" for k in INSTRUCTION_KEYS if k not in ic]
        ic = ordered(ic, INSTRUCTION_KEYS)
        for key in INSTRUCTION_KEYS[1:]:
            if isinstance(ic.get(key), list):
                ic[key] = [ordered(e, ("type", "desc")) if isinstance(e, dict) else e for e in ic[key]]
        return {"instruction_caption": ic, **{k: v for k, v in caption.items() if k != "instruction_caption"}}, warnings
    warnings += [f"unknown top-level key {k!r}" for k in caption if k not in TOP_KEYS]
    caption = ordered(caption, TOP_KEYS)
    style = caption.get("style_description")
    if isinstance(style, dict):
        if ("photo" in style) == ("art_style" in style):
            warnings.append("style_description needs exactly one of photo or art_style")
        palette = style.get("color_palette", [])
        if isinstance(palette, list) and len(palette) > 16:
            warnings.append(f"style_description.color_palette has {len(palette)} colors (16 at most)")
        warnings += [f"color {c!r} is not #RRGGBB" for c in palette if isinstance(palette, list) and not (isinstance(c, str) and HEX.match(c))]
        caption["style_description"] = ordered(style, STYLE_ART if "art_style" in style and "photo" not in style else STYLE_PHOTO)
    composition = caption.get("compositional_deconstruction")
    if isinstance(composition, dict):
        composition = ordered(composition, COMPOSITION_KEYS)
        elements = composition.get("elements", [])
        for i, element in enumerate(elements if isinstance(elements, list) else []):
            if not isinstance(element, dict):
                continue
            if element.get("type") not in ("obj", "text"):
                warnings.append(f"elements[{i}].type should be obj or text")
            bbox = element.get("bbox")
            if bbox is not None and not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, int) and 0 <= v <= 1000 for v in bbox)
                                         and bbox[0] <= bbox[2] and bbox[1] <= bbox[3]):
                warnings.append(f"elements[{i}].bbox should be [ymin, xmin, ymax, xmax] integers from 0 to 1000")
            if isinstance(element.get("color_palette"), list) and len(element["color_palette"]) > 5:
                warnings.append(f"elements[{i}].color_palette has {len(element['color_palette'])} colors (5 at most)")
            elements[i] = ordered(element, ELEMENT_TEXT if element.get("type") == "text" else ELEMENT_OBJ)
        caption["compositional_deconstruction"] = composition
    return caption, warnings


def prepare_prompt(text, seed=0, image_count=0):
    """@image1 -> 'image 1' (Ideogram names references by position). A JSON caption keeps its content, gets the trained key
    order and is made compact like the captions Ideogram trained on; a broken JSON caption stops with the position of the
    error. Plain prompts get seeded {a|b} choices and lose (word:1.2) weights, which Qwen3-VL would read literally."""
    text = text if isinstance(text, str) else ""

    def label(match):
        number = int(match.group(1))
        if not 1 <= number <= image_count:
            raise ValueError(f"@image{number} has no matching gallery image. Update the prompt after removing or reordering images.")
        return f"image {number}"

    text = IMAGE_REF.sub(label, text).strip()
    if text.startswith("{"):
        caption = parse_json_prompt(text)
        if caption is None:
            try:
                json.loads(text)
            except ValueError as error:
                raise ValueError(f"The prompt starts with {{ but is not valid JSON: {error}. Fix the caption, or start the prompt with a word to send plain text.") from None
            raise ValueError("A JSON caption must be one JSON object { ... }.")
        caption, warnings = canonical_caption(caption)
        for warning in warnings:
            print(f"[Ideogram 4.6] caption note: {warning}", flush=True)
        return json.dumps(caption, ensure_ascii=False, separators=(",", ":")), True
    import random
    rng = random.Random(seed)
    while CHOICE.search(text):
        text = CHOICE.sub(lambda match: rng.choice(match.group(1).split("|")), text)
    previous = None
    while previous != text:
        previous, text = text, WEIGHT.sub(lambda match: match.group(1) if float(match.group(2)) <= 3 else match.group(0), text)
    return text, False


# The Canvas leaves the painted area to fill exactly 0.5 gray in image 1; a photo decoded from 8 bits never is (127/255 and
# 128/255 are 0.002 away), so text to image, gallery edits and SwarmUI edits never match. When the magic prompt's caption
# leaves the gray area out, Ideogram copies the gray (a driftwood removal: seeds 1 and 777 about 89 % gray without it, filled with it).
# New borders (a whole edge column or row of gray) get no sentence: there it traded gray for repeated scenery at the joins.
# The instruction decides what goes there; the sentence only forbids leaving gray. A sentence asking to continue the photo
# made the magic prompt drop added objects (a rowboat: 2 of 8 seeds kept it; with this sentence 8 of 8).
BLANK_FILL = "Image 1 shows a plain gray area: create exactly what the instruction asks there, and fill the whole gray area so nothing gray remains."
BLANK_MIN_SHARE = 0.005


def painted_blank(image):
    """True when image 1 is a Canvas inpaint: its blank gray covers at least BLANK_MIN_SHARE and no new border is added."""
    blank = ((image[0, :, :, :3].float() - 0.5).abs() < 1e-3).all(-1)
    borders = bool(blank[:, 0].all() or blank[:, -1].all() or blank[0].all() or blank[-1].all())
    return not borders and blank.float().mean().item() >= BLANK_MIN_SHARE


def resize_image(image, width, height):
    if image.shape[2] == width and image.shape[1] == height:
        return image
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "bicubic", "disabled").movedim(1, -1).clamp(0, 1)


class SEIdeogram46Prompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "references": ("SECOURSES_REF_PACK",),
                "magic_prompt": (MAGIC_MODES, {"tooltip": "On: Ideogram's magic prompt (Qwen3-VL 8B with the official LoRA) turns your idea, in any language, into the JSON caption the model was trained on; with gallery images it writes the edit instruction caption after looking at them. Off: your text goes to the model as written. A JSON caption you wrote is always used exactly (key order and spacing are made official)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Seed of the magic prompt and of {red|blue} choices. Link the shared seed so a fixed seed repeats the same caption."}),
                "width": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 16, "forceInput": True}),
                "height": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 16, "forceInput": True}),
            },
            "optional": {
                "magic_clip": ("CLIP", {"lazy": True, "tooltip": "Qwen3-VL 8B with the magic prompt LoRA (LoRA loader: model 0, clip 1). Loaded only when the magic prompt is On."}),
                "max_length": ("INT", {"default": 8192, "min": 512, "max": 32768, "advanced": True, "tooltip": "Token limit of the magic prompt's answer (the official template uses 8192). Too low cuts the JSON."}),
            },
        }

    RETURN_TYPES = ("SECOURSES_REF_PACK", "STRING")
    RETURN_NAMES = ("references", "prompt")
    FUNCTION = "run"
    CATEGORY = "SECourses/Ideogram 4.6"
    DESCRIPTION = ("Prepares the gallery prompt for Ideogram 4.6: seeded {a|b} choices, @image1 -> image 1, JSON captions checked "
                   "and put in the official key order, and with the magic prompt On Ideogram's native magic prompt (text to "
                   "image, or an edit instruction caption with the gallery images). The prompt output is the exact text the model receives.")

    def check_lazy_status(self, references, magic_prompt, seed, width, height, magic_clip=None, max_length=8192):
        if magic_prompt != MAGIC_MODES[0] or magic_clip is not None:
            return []
        return [] if (references.get("prompt") or "").strip().startswith("{") else ["magic_clip"]

    def run(self, references, magic_prompt, seed, width, height, magic_clip=None, max_length=8192):
        images = gallery_images(references)
        prompt, is_json = prepare_prompt(references.get("prompt", ""), seed, len(images))
        if not prompt:
            raise ValueError("Write a prompt first: what to create, or with gallery images, what to change.")
        if magic_prompt == MAGIC_MODES[0] and not is_json:
            from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt
            if magic_clip is None:
                raise ValueError("The magic prompt is On but no magic prompt model is connected.")
            sizes = {} if images else {"width": int(width), "height": int(height)}
            if images and painted_blank(images[0]):
                prompt = f"{prompt} {BLANK_FILL}"
                print(f"[SEIdeogram46Prompt] image 1 has a painted gray area to fill: added to the instruction: {BLANK_FILL!r}", flush=True)
            prompt = Ideogram46MagicPrompt.execute(magic_clip, prompt, seed, max_length=int(max_length),
                                                   images={f"image{i + 1}": image for i, image in enumerate(images)} or None, **sizes).args[0]
        elif magic_prompt == MAGIC_MODES[0]:
            print("[Ideogram 4.6] the prompt is a JSON caption: used as written, magic prompt skipped", flush=True)
        print(f"[SEIdeogram46Prompt] {len(images)} image(s); prompt: {prompt[:400]!r}", flush=True)
        return (dict(references, prompt=prompt), prompt)


class SEIdeogram46Encode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "Qwen3-VL 8B without the magic prompt LoRA (Load CLIP type ideogram4)."}),
                "vae": ("VAE", {"tooltip": "flux2-vae (the only VAE Ideogram 4.6 uses)."}),
                "references": ("SECOURSES_REF_PACK", {"tooltip": "From Ideogram 4.6 Prompt."}),
                "width": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 16}),
                "height": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 16}),
                "size_mode": (SIZE_MODES, {"tooltip": "Text to image always uses the width and height. Edits: Auto keeps image 1's shape at the size of the width and height (4 MP default); Original keeps image 1's own size like Ideogram's pipeline (up to 4096x4096, slower for big photos); Exact uses the width and height."}),
                "reference_size": (REFERENCE_MODES, {"tooltip": "Original: references are encoded at their own size like Ideogram's pipeline (up to 4096x4096 each, 20,480 reference tokens in total). Match: references larger than the result are scaled to its size, which is faster for big photos."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Images per prompt."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", "INT", "IMAGE")
    RETURN_NAMES = ("positive", "latent", "width", "height", "image1")
    FUNCTION = "encode"
    CATEGORY = "SECourses/Ideogram 4.6"
    DESCRIPTION = ("Ideogram 4.6 conditioning from the gallery: the caption encoded with the native text encoder, gallery images "
                   "added as reference latents on Ideogram's 32 px token grid within its 20,480-token budget, and the empty "
                   "latent at the result size. Wire width and height into Ideogram 4 Scheduler and image1 into the snapback.")

    def encode(self, clip, vae, references, width, height, size_mode, reference_size, batch_size=1):
        import node_helpers
        images = gallery_images(references)
        width, height = result_size(size_mode, images[0] if images else None, width, height)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(references.get("prompt", "")))
        first = torch.zeros(1, 1, 1, 3)  # text to image: the snapback passes the result through
        if images:
            sizes, tokens = reference_sizes([(im.shape[2], im.shape[1]) for im in images], (width, height) if reference_size == REFERENCE_MODES[1] else None)
            resized = [resize_image(im[:1, :, :, :3], w, h) for im, (w, h) in zip(images, sizes)]
            cond = node_helpers.conditioning_set_values(cond, {"reference_latents": [vae.encode(im) for im in resized]}, append=True)
            first = images[0][:1, :, :, :3]
            listed = ", ".join(f"{w}x{h}" for w, h in sizes)
            print(f"[SEIdeogram46Encode] {len(images)} reference(s) at {listed}: {tokens} / {MAX_REFERENCE_TOKENS} reference tokens", flush=True)
        latent = torch.zeros([int(batch_size), 128, height // 16, width // 16], device=comfy.model_management.intermediate_device())
        print(f"[SEIdeogram46Encode] result {width}x{height} ({width * height / 1e6:.1f} MP), batch {batch_size}", flush=True)
        return (cond, {"samples": latent}, width, height, first)


class SEIdeogram46Snapback:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "image1": ("IMAGE", {"tooltip": "Image 1 from Ideogram 4.6 Encode (the image being edited)."}),
            "enabled": ("BOOLEAN", {"default": True, "label_on": "ON - keep unchanged pixels", "label_off": "OFF - the model's full result",
                                    "tooltip": "Ideogram's snapback: pixels the edit did not change are copied back from image 1, so faces, text and background stay exactly as they were. Best for local edits of one image; turn it off for restyles, multi-image compositions and results with another shape than image 1. Text to image is never changed."}),
            "change_threshold": ("FLOAT", {"default": 15.0, "min": 0.0, "max": 255.0, "step": 0.5, "advanced": True}),
            "blur": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 64.0, "step": 0.5, "advanced": True}),
            "feather": ("FLOAT", {"default": 60.0, "min": 0.0, "max": 512.0, "step": 1.0, "advanced": True}),
            "shade_match": ("BOOLEAN", {"default": True, "advanced": True}),
            "match_original_size": ("BOOLEAN", {"default": True, "label_on": "IMAGE 1'S SIZE", "label_off": "THE GENERATED SIZE",
                                                "tooltip": "Edits made at image 1's shape come back at its exact pixel size, as Ideogram's pipeline returns them. An image 1 smaller than the generated size is enlarged to it instead, so a small photo still gets the full output size."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Inpaint and outpaint: only the masked area takes the edit; everything else is copied back from image 1."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "restore"
    CATEGORY = "SECourses/Ideogram 4.6"
    DESCRIPTION = "Edits: Ideogram's native snapback against image 1 (when ON) and the result at image 1's size. Text to image passes through unchanged."

    def restore(self, images, image1, enabled, change_threshold=15.0, blur=8.0, feather=60.0, shade_match=True, match_original_size=True, mask=None):
        if image1.shape[1] == 1 and image1.shape[2] == 1:
            return (images,)
        if abs(images.shape[2] / images.shape[1] - image1.shape[2] / image1.shape[1]) > 0.02:
            if enabled:
                print("[SEIdeogram46Snapback] skipped: the result has another shape than image 1", flush=True)
            return (images,)
        generated = images.shape[1:3]
        if image1.shape[1] * image1.shape[2] < images.shape[1] * images.shape[2]:  # a small image 1 is enlarged to the generated size
            image1 = resize_image(image1, images.shape[2], images.shape[1])
        elif enabled or match_original_size:
            images = resize_image(images, image1.shape[2], image1.shape[1])
        if enabled:
            from comfy_extras.nodes_ideogram4 import Ideogram46Snapback
            if mask is not None:  # nothing outside the mask counts as changed
                change_threshold = 255.0
            images = Ideogram46Snapback.execute(images, image1.to(images), change_threshold, blur, feather, shade_match, mask=mask).args[0]
        if not match_original_size and images.shape[1:3] != generated:
            images = resize_image(images, generated[1], generated[0])
        return (images,)


class SEIdeogram46SwarmInputs:
    """SwarmUI prompt images for the Ideogram 4.6 gallery nodes (SwarmUI_Premium_Extensions/Ideogram46)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True}),
            "references_json": ("STRING", {"default": "[]"}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "Image 1, before the references_json images (the inpaint and outpaint preset)."}),
        }}

    RETURN_TYPES = ("SECOURSES_REF_PACK",)
    RETURN_NAMES = ("references",)
    FUNCTION = "load"
    CATEGORY = "SECourses/Ideogram 4.6"

    def load(self, prompt, references_json, image=None):
        import base64
        import io
        from PIL import Image
        from .fibo2_nodes import pil_to_tensor

        def decode(value):
            if value.startswith("data:"):
                value = value.split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as source:
                return pil_to_tensor(source)

        first = [] if image is None else [image[:1, :, :, :3]]
        return ({"prompt": prompt, "image_tensors": first + [decode(v) for v in json.loads(references_json or "[]")]},)


class SEIdeogram46Canvas:
    @classmethod
    def INPUT_TYPES(cls):
        side = {"default": 0, "min": 0, "max": 4096, "step": TOKEN_SIDE,
                "tooltip": "Pixels to add on this side (outpaint). Smaller borders join best; if a join shows a seam or the borders stay gray, run again with another seed. Extend wider panoramas in two runs."}
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The photo to inpaint or outpaint. Paint the area to change with right-click > Open in MaskEditor on the Load Image node."}),
            "megapixels": ("FLOAT", {"default": 4.0, "min": 0.25, "max": 16.0, "step": 0.25, "tooltip": "The photo is scaled to this size before the new borders are added."}),
            "left": ("INT", side), "top": ("INT", side), "right": ("INT", side), "bottom": ("INT", side),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "The painted area to change (inpaint). The new borders are always added to it."}),
            "clear_painted_area": ("BOOLEAN", {"default": True, "label_on": "CLEAR - remove or replace", "label_off": "KEEP - edit what is there",
                                               "tooltip": "Clear: the painted area is gray in image 1, so the model fills it from the instruction (remove or replace objects). Keep: the model sees what is there and changes it (colors, materials)."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "INT", "INT")
    RETURN_NAMES = ("canvas", "mask", "image", "width", "height")
    FUNCTION = "build"
    CATEGORY = "SECourses/Ideogram 4.6"
    DESCRIPTION = ("Inpaint and outpaint canvas: the photo at the chosen megapixels on Ideogram's 32 px grid, new borders added on each side "
                   "(outpaint) and the area to change = painted mask + new borders. Feed canvas to VAE Encode + Set Latent Noise Mask and "
                   "to the snapback, image (the canvas with gray where the model fills) as image 1, width and height to Ideogram 4.6 Gallery Encode (Exact).")

    def build(self, image, megapixels, left, top, right, bottom, mask=None, clear_painted_area=True):
        if not (left or top or right or bottom) and (mask is None or not mask.any()):
            raise ValueError("Nothing to change: paint the area in the photo (right-click Load Image, Open in MaskEditor) or set borders to add.")
        image = image[:1, :, :, :3]
        height, width = image.shape[1:3]
        width, height = fit_area(width, height, megapixels * 1e6, TOKEN_SIDE)
        image = resize_image(image, width, height)
        # The area to change starts from noise; edge-repeated borders and the photo under the mask keep the VAE encode of the
        # kept pixels free of the bright line a hard gray edge leaves.
        canvas = torch.nn.functional.pad(image.movedim(-1, 1), (left, right, top, bottom), mode="replicate").movedim(1, -1)
        area = torch.ones(canvas.shape[:3])
        inner = torch.zeros(1, height, width)
        if mask is not None and mask.any():  # Load Image gives an empty mask when nothing is painted
            inner = comfy.utils.common_upscale(mask.reshape(-1, 1, *mask.shape[-2:])[:1].float(), width, height, "bilinear", "disabled")[:, 0].clamp(0, 1)
            if clear_painted_area:  # image 1, what the model and the magic prompt see, shows a gray hole to fill
                image = torch.lerp(image, torch.full_like(image, 0.5), inner.unsqueeze(-1).to(image))
        area[:, top:top + height, left:left + width] = inner
        # Image 1 has the canvas shape with gray borders, so the model sees where the photo sits and continues it at the edges.
        image = torch.nn.functional.pad(image.movedim(-1, 1), (left, right, top, bottom), value=0.5).movedim(1, -1)
        check_size(canvas.shape[2], canvas.shape[1])
        print(f"[SEIdeogram46Canvas] photo {width}x{height}, canvas {canvas.shape[2]}x{canvas.shape[1]}, area to change {area.mean().item():.0%}", flush=True)
        return (canvas, area, image, canvas.shape[2], canvas.shape[1])


# The presets' default photos ship in assets/examples: the ComfyUI installer copies nothing into ComfyUI/input, so the node
# pack copies them there at load.
# secourses_example_inpaint_outpaint.jpg: Pexels photo 12365967 by eberhard grossgasteiger
# (https://www.pexels.com/photo/brown-wooden-house-near-lake-and-mountains-12365967/), retrieved 2026-12-10, resized to 1762x1174.
# The other secourses_example_*.jpg files are our own Ideogram 4.6 generations (December 10, 2026). Each passed an artistic review before shipping.
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "examples")


def install_example_images(input_dir=None, examples_dir=EXAMPLES_DIR):
    """Copy every example photo into ComfyUI's input folder when it is missing; a file already there is never replaced."""
    if not os.path.isdir(examples_dir):
        return []
    if input_dir is None:
        import folder_paths
        input_dir = folder_paths.get_input_directory()
    copied = []
    for name in sorted(os.listdir(examples_dir)):
        source, target = os.path.join(examples_dir, name), os.path.join(input_dir, name)
        if os.path.isfile(source) and not os.path.exists(target):
            os.makedirs(input_dir, exist_ok=True)
            shutil.copyfile(source, target)
            copied.append(target)
    return copied


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (SEIdeogram46Prompt, SEIdeogram46Encode, SEIdeogram46Snapback, SEIdeogram46SwarmInputs, SEIdeogram46Canvas)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SEIdeogram46Prompt": "Ideogram 4.6 Prompt + Magic Prompt",
    "SEIdeogram46Encode": "Ideogram 4.6 Gallery Encode",
    "SEIdeogram46Snapback": "Ideogram 4.6 Snapback",
    "SEIdeogram46SwarmInputs": "Ideogram 4.6 Prompt + Images (SwarmUI, inpaint)",
    "SEIdeogram46Canvas": "Ideogram 4.6 Inpaint + Outpaint Canvas",
}

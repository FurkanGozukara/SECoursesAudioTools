"""MiniMax H3 Image on a source photo: image to image, inpaint and outpaint, next to text to image and gallery edits.

MiniMax's own pipeline has no mask input. Here the photo is <Picture 1> (with the area to fill in flat gray), the start
latent is the photo itself, a native latent noise mask pins every token outside the area at each step, and the decoded
result is blended back into the photo, so pixels outside the area stay the photo's own. The gallery pack carries the
source in "h3_source"; the prompt enhance and encode nodes read it, and without it they work as before.
"""

import base64
import io
import json
import math

from PIL import Image
import torch
import torch.nn.functional as F

import nodes
from .fibo2_nodes import NO_IMAGE, pil_to_tensor

TASKS = ["Create: text to image, or edit / combine the gallery images", "Image to image: remake the source photo",
         "Inpaint: change the painted area", "Outpaint: add new borders"]
CREATE, IMG2IMG, INPAINT, OUTPAINT = TASKS
TOKEN = 32          # the model denoises 2x2 latent patches of 16 px
GRAY = 128 / 255    # #808080
FILL_LORA = "minimax-h3-image-outpaint.safetensors"
GROW = 8            # the painted area grows by this many working pixels, so the edge of a removed thing goes too
FEATHER = 60.0      # blend width in pixels at the working size
FILL_AREA = 2896 * 2896  # fill tasks render at most this many pixels: at 16 MP new things outgrow their area and seams appear


# The scene writer: Qwen3.5 9B turns a request ("remove the car") into the description of the finished photo
SCENE_TASK = "An area was cut out of a photo and an image model will fill it. Write the description of the finished photo for that model.\n\n"
SCENE_RULES = """First decide what the user wants in the cut-out area:
- remove: the thing that was there is gone. The area shows only what lies behind and around it: the wall, floor, road, grass or sky continues there.
- replace or add: the area shows the new thing.
- continue: the scene goes on beyond the old edges of the photo.

Rules for the description:
1. One English paragraph of 40 to 120 words that describes the finished photo as if you were looking at it: first the scene, its light and the camera view in one sentence, then exactly what is visible in the area that is gray now: where it is, its size next to the things around it, its material, colors, light and shadows.
2. After a removal the removed thing, its shadow and its reflection do not exist in the finished photo: never mention them, not even as gone, empty or cleared. Name only the wall, floor, road or other surface that is visible there.
3. A new thing is complete, fits inside the gray area and has a natural size for the scene.
4. If the gray area surrounds the photo, describe how the scene continues on each gray side.
5. Copy words that must appear as lettering exactly, in double quotes.
6. Keep labels such as <Picture 2> where the request uses these images, and say what is taken from them.
7. Leave out gray areas, masks, borders, cutting and editing: describe only the finished photo.
Answer with only this JSON object: {"request": "remove, replace, add or continue", "area_shows": "what is visible in the area now, in a few words", "expanded_caption": "the paragraph"}"""

# The same for image to image, where the model starts from the photo itself
REMAKE_TASK = "An image model will remake a photo: it starts from the photo and follows your description. Write the description of the finished picture for that model.\n\n"
REMAKE_RULES = """Rules:
1. Write one English paragraph of 60 to 150 words describing the finished picture as if you were looking at it: the kind of picture (a photograph, unless the request names an art style), the subjects and where each one is in the frame, the background, the camera view, the light and the colors.
2. Everything the request does not change stays as it is in the photo: the same subjects, places, poses and camera view.
3. Apply the request to the whole picture with visible details. If it asks for another season, time, material or style, describe how each main thing looks in it.
4. If the request already is a full description, keep it and add only the positions and the camera view of the photo.
5. Copy words that must appear as lettering exactly, in double quotes.
6. Keep labels such as <Picture 1> where the request uses these images, and say what is taken from them.
7. Leave out the words photo to remake, change, edit and request: describe only the finished picture.
Answer with only this JSON object: {"expanded_caption": "the paragraph"}"""


def decode_base64_image(value):
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as source:
        return pil_to_tensor(source)


def resize(image, width, height):
    if image.shape[2] == width and image.shape[1] == height:
        return image
    return F.interpolate(image.movedim(-1, 1), size=(height, width), mode="bicubic", antialias=True).movedim(1, -1).clamp(0, 1)


def working_size(width, height, area):
    scale = math.sqrt(area / (width * height))
    return tuple(max(8 * TOKEN, round(side * scale / TOKEN) * TOKEN) for side in (width, height))


def zoom_box(mask, area):
    """Crop (left, top, right, bottom) around the painted area: half its size as context on each side, and at least a quarter
    of the working pixels, so the photo is enlarged at most 2x."""
    height, width = mask.shape[-2:]
    rows, cols = torch.nonzero(mask.any(-1)).flatten(), torch.nonzero(mask.any(-2)).flatten()
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    side = math.sqrt(area) / 2

    def span(start, stop, limit):
        size = min(limit, max(round((stop - start) * 2), round(side)))
        first = min(max(0, (start + stop - size) // 2), limit - size)
        return first, first + size

    (left, right), (top, bottom) = span(left, right, width), span(top, bottom, height)
    return left, top, right, bottom


def make_source(photo, mask, task, area, strength=1.0, borders=(0, 0, 0, 0), zoom=True):
    """photo [1, H, W, 3], mask [1, h, w] or None, borders left/top/right/bottom in percent of the photo's sides."""
    photo = photo[:1, :, :, :3]
    height, width = photo.shape[1:3]
    full, fill, box = photo, None, (0, 0, width, height)
    if task in (INPAINT, OUTPAINT):
        area = min(area, FILL_AREA)
    if task == INPAINT:
        if mask is None or not (mask > 0).any():
            raise ValueError("Inpaint needs a painted area: click Paint mask (SwarmUI: Edit Image, then a mask layer), paint the area to change and save.")
        fill = F.interpolate(mask[:1].reshape(1, 1, *mask.shape[-2:]).float(), size=(height, width), mode="nearest")[0, 0] > 0
        if zoom:
            box = zoom_box(fill, area)
    elif task == OUTPAINT:
        left, top, right, bottom = (round(side * percent / 100) for side, percent in zip((width, height, width, height), borders))
        if not (left or top or right or bottom):
            raise ValueError("Outpaint needs a border: set how much to add on the left, top, right or bottom.")
        full = F.pad(photo.movedim(-1, 1), (left, right, top, bottom), mode="replicate").movedim(1, -1)
        fill = torch.ones(full.shape[1:3], dtype=torch.bool)
        fill[top:top + height, left:left + width] = False
        box = (0, 0, full.shape[2], full.shape[1])
    crop = full[:, box[1]:box[3], box[0]:box[2]]
    if fill is not None:
        area = min(area, max(4 * crop.shape[1] * crop.shape[2], 1024 * 1024))  # enlarged at most 2x
    work_width, work_height = working_size(crop.shape[2], crop.shape[1], area)
    canvas = resize(crop, work_width, work_height)
    source = {"task": task, "strength": float(strength), "canvas": canvas, "picture": canvas, "width": work_width, "height": work_height}
    if fill is None:
        return source
    work_fill = F.interpolate(fill[box[1]:box[3], box[0]:box[2]][None, None].float(), size=(work_height, work_width), mode="area")
    work_fill = (work_fill > 0).float()
    if task == INPAINT:
        work_fill = F.max_pool2d(work_fill, 2 * GROW + 1, stride=1, padding=GROW)
    source["picture"] = torch.where(work_fill[0, 0, None, :, :, None] > 0, torch.tensor(GRAY), canvas)
    # Whole tokens: a token that is partly known would be pulled back to the photo at every step
    tokens = F.max_pool2d(work_fill, TOKEN)
    source["noise_mask"] = tokens.repeat_interleave(TOKEN, -1).repeat_interleave(TOKEN, -2)[0]
    source.update(full=full, box=box, fill=work_fill[0])
    return source


def paste_back(images, source, feather=FEATHER, shade_match=True):
    """The decoded result blended into the photo at the photo's own size; only the area to change (plus the blend) is new."""
    from comfy_extras.nodes_ideogram4 import Ideogram46Snapback

    left, top, right, bottom = source["box"]
    width, height = right - left, bottom - top
    fill = (F.interpolate(source["fill"][None], size=(height, width), mode="bilinear")[0] > 0.5).float()
    region = source["full"][:, top:bottom, left:right]
    scale = width / source["width"]
    out = []
    for image in images:
        edited = resize(image[None, :, :, :3].cpu(), width, height)
        blended = Ideogram46Snapback.execute(edited, region, 255.0, 0.0, feather * scale, shade_match, mask=fill).args[0]
        result = source["full"].clone()
        result[:, top:bottom, left:right] = blended
        out.append(result)
    return torch.cat(out)


def fill_prompt(scene):
    """The prompt the outpaint LoRA was trained with; it fills every gray area, inside the photo or around it."""
    return ("Outpaint <Picture 1>: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture "
            f"unchanged. Scene: {scene}")


def scene_request(source, images, old_photo=True):
    """What the scene writer gets: the images it sees, and (task, their labels, rules). Image to image shows the photo, the
    fill tasks the photo with its gray area; then the gallery images as <Picture N>. old_photo adds the uncut photo for
    inpaint: with reasoning it helps ("make it bigger"), without it the model describes the things that should be gone."""
    if source["task"] == IMG2IMG:
        task, rules, views, first = REMAKE_TASK, REMAKE_RULES, [("The photo:", source["canvas"])], 1
    else:
        task, rules, views, first = SCENE_TASK, SCENE_RULES, [("The photo with the area to fill in flat gray:", source["picture"])], 2
        images = images[1:]
        if source["task"] == INPAINT and old_photo:
            views.insert(0, ("The old photo, only to see what was there before:", source["canvas"]))
            views[1] = ("The same photo with the area cut out (flat gray):", source["picture"])
    views += [(f"<Picture {number}>, a reference image of the user:", image) for number, image in enumerate(images, start=first)]
    return [image for _, image in views], (task, [label for label, _ in views], rules)


class SEH3ImageSource(nodes.LoadImage):
    @classmethod
    def INPUT_TYPES(cls):
        values, options = nodes.LoadImage.INPUT_TYPES()["required"]["image"]
        side = {"default": 0, "min": 0, "max": 200, "step": 5, "tooltip": "Outpaint only: new picture on this side, in percent of the photo (50 = half its size)."}
        return {"required": {
            "references": ("SECOURSES_REF_PACK", {"tooltip": "The prompt gallery."}),
            "task": (TASKS, {"tooltip": "Create: text to image, or edit and combine the gallery images; the source photo below is not used. The other tasks work on the source photo. In the prompt @init is the source photo and the gallery images stay @image1, @image2, ... as references."}),
            "strength": ("FLOAT", {"default": 0.83, "min": 0.17, "max": 1.0, "step": 0.01, "tooltip": "Image to image only: how far the result may move away from the photo. The model has 6 steps, so this picks the first one: 0.5 keeps nearly everything, 0.67 the layout, 0.83 the rough composition, 1 follows the prompt freely. The light of the photo stays; for day to night use Create with the photo as an image."}),
            "left": ("INT", side), "top": ("INT", side), "right": ("INT", side), "bottom": ("INT", side),
            "zoom_to_painted_area": ("BOOLEAN", {"default": True, "tooltip": "Inpaint only: renders the painted area and its surroundings enlarged and puts it back into the photo, for sharp detail in small areas. Off: the whole photo is rendered."}),
            "width": ("INT", {"default": 2048, "min": 256, "max": 16384, "step": 32, "forceInput": True, "tooltip": "Width x height gives the megapixels; the shape comes from the photo. Inpaint and Outpaint render at up to 8 MP and return the photo at its own size."}),
            "height": ("INT", {"default": 2048, "min": 256, "max": 16384, "step": 32, "forceInput": True}),
            # Last, so the upload button the frontend adds comes after every saved value
            "image": ([NO_IMAGE, *values], {**options, "tooltip": "The source photo of Image to image, Inpaint and Outpaint. For Inpaint, paint the area to change with Paint mask."}),
        }}

    RETURN_TYPES = ("SECOURSES_REF_PACK",)
    RETURN_NAMES = ("references",)
    FUNCTION = "load"
    CATEGORY = "SECourses/MiniMax H3 Image"
    DESCRIPTION = ("Chooses what MiniMax H3 Image does: create or edit from the gallery, or remake, inpaint or outpaint a source photo. "
                   "Inpaint and outpaint keep the photo's own pixels outside the new area and return it at its own size.")

    def load(self, references, task, image, strength, left, top, right, bottom, zoom_to_painted_area, width, height):
        if task == CREATE:
            return (references,)
        if image == NO_IMAGE:
            raise ValueError(f"'{task.split(':')[0]}' needs a source photo: choose or drop it in the source photo node.")
        photo, mask = self.load_image(image)[:2]
        source = make_source(photo, mask, task, int(width) * int(height), strength, (left, top, right, bottom),
                             zoom=zoom_to_painted_area)
        return (dict(references, h3_source=source),)

    @classmethod
    def IS_CHANGED(cls, image, **kwargs):
        return NO_IMAGE if image == NO_IMAGE else nodes.LoadImage.IS_CHANGED(image)

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        return True if image == NO_IMAGE else nodes.LoadImage.VALIDATE_INPUTS(image)


class SEH3ImageSwarmSource:
    """SwarmUI: the prompt, the prompt images, the Init Image and its mask (white = change) as base64."""

    @classmethod
    def INPUT_TYPES(cls):
        side = {"default": 0, "min": 0, "max": 200}
        return {"required": {
            "prompt": ("STRING", {"multiline": True}),
            "references_json": ("STRING", {"default": "[]"}),
            "init_base64": ("STRING", {"default": ""}),
            "mask_base64": ("STRING", {"default": ""}),
            "task": ("INT", {"default": 1, "min": 1, "max": 3}),
            "strength": ("FLOAT", {"default": 0.83, "min": 0.05, "max": 1.0, "step": 0.01}),
            "left": ("INT", side), "top": ("INT", side), "right": ("INT", side), "bottom": ("INT", side),
            "zoom_to_painted_area": ("BOOLEAN", {"default": True}),
            "width": ("INT", {"default": 2048, "min": 256, "max": 16384}),
            "height": ("INT", {"default": 2048, "min": 256, "max": 16384}),
        }}

    RETURN_TYPES = ("SECOURSES_REF_PACK",)
    RETURN_NAMES = ("references",)
    FUNCTION = "load"
    CATEGORY = "SECourses/MiniMax H3 Image"

    def load(self, prompt, references_json, init_base64, mask_base64, task, strength, left, top, right, bottom, zoom_to_painted_area, width, height):
        photo = decode_base64_image(init_base64)
        mask = decode_base64_image(mask_base64)[..., 0] if mask_base64 else None
        source = make_source(photo, mask, TASKS[task], width * height, strength, (left, top, right, bottom), zoom=zoom_to_painted_area)
        return ({"prompt": prompt, "image_tensors": [decode_base64_image(value) for value in json.loads(references_json)], "h3_source": source},)


class SEH3ImageFillLora:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        names = folder_paths.get_filename_list("loras")
        return {"required": {
            "model": ("MODEL",),
            "references": ("SECOURSES_REF_PACK", {"tooltip": "From MiniMax H3 Image Task + Source Photo."}),
            "lora_name": (names if FILL_LORA in names else [FILL_LORA, *names], {"default": FILL_LORA, "tooltip": "The outpaint LoRA of the MiniMax H3 Image Core Bundle: it fills gray areas completely and joins them to the photo."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "1.0 is the trained strength."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "SECourses/MiniMax H3 Image"
    DESCRIPTION = "Loads the outpaint LoRA for Inpaint and Outpaint. The other tasks get the model unchanged and need no LoRA file."

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name):
        return True  # the file is only needed by the two fill tasks, so a missing one must not stop the others

    def apply(self, model, references, lora_name, strength):
        source = references.get("h3_source")
        if not source or "fill" not in source or strength == 0:
            return (model,)
        import folder_paths
        if folder_paths.get_full_path("loras", lora_name) is None:
            raise ValueError(f"Inpaint and Outpaint need the LoRA {lora_name}. Download the MiniMax H3 Image Core Bundle with the SECourses model downloader, or put the file into the loras folder.")
        return nodes.LoraLoaderModelOnly().load_lora_model_only(model, lora_name, strength)


class SEH3ImageFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE", {"tooltip": "The decoded result."}),
                             "references": ("SECOURSES_REF_PACK", {"tooltip": "From MiniMax H3 Image Task + Source Photo."})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "finish"
    CATEGORY = "SECourses/MiniMax H3 Image"
    DESCRIPTION = ("Inpaint and Outpaint: puts the new area into the photo at the photo's own size with a soft, color matched edge, so "
                   "everything outside it stays the photo's own pixels. The other tasks pass through unchanged.")

    def finish(self, images, references):
        source = references.get("h3_source")
        if not source or "fill" not in source:
            return (images,)
        return (paste_back(images, source),)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (SEH3ImageSource, SEH3ImageSwarmSource, SEH3ImageFillLora, SEH3ImageFinish)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SEH3ImageSource": "MiniMax H3 Image Task + Source Photo",
    "SEH3ImageSwarmSource": "MiniMax H3 Image Task + Source Photo (SwarmUI)",
    "SEH3ImageFillLora": "MiniMax H3 Image Fill LoRA (Inpaint + Outpaint)",
    "SEH3ImageFinish": "MiniMax H3 Image Finish (keep the photo outside the area)",
}

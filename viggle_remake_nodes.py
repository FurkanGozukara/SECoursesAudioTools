"""Viggle Remake, one click: your video + photos of the new characters -> the remade video with the original soundtrack.

Viggle Remake is MiniMax H3 FL2VA with a character-swap or video-edit LoRA (Viggle/Viggle-Remake on Hugging Face). It
renders 90-345 frames (17n+5, 24 fps) per window from the source clip, its soundtrack held clean, and up to four
"painted" reference frames: frames of the source repainted to show the target, pinned as keyframes at their frame.
Its authors drive it with an agent that cuts the clip, paints keyframes with an image model, writes a six-section
prompt per window and assembles the takes. These nodes do the same steps locally and automatically:

SEViggleRemakePlan    the source at 24 fps on the model's canvas, hard cuts, render windows that end on cuts (a longer
                      shot continues in "hops" that start from the previous take's last 17 frames), one keyframe per shot
SEViggleRemakePaint   paints every keyframe with the local MiniMax H3 Image edit model from the identity photos
SEViggleRemakePrompt  writes each window's six-section prompt: a local Qwen3.5 9B looks at the window, or a template
SEViggleRemakeRender  renders every window, joins them, scales to 1080p at the source's aspect and muxes the source audio

The building blocks of the official node pack (conditioning, keyframe release, seeded noise, prefix) are reproduced
below with the same math, so a render here matches the official ComfyUI graph for the same inputs and seed. The
windowing, cut detection and canvas rules follow the official agent server (viggle_remake_mcp/kit.py, common.py).
Source notices: docs/Viggle-Remake-NOTICE.txt.
"""

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

import comfy.audio
import comfy.model_management as mm
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.utils
import folder_paths
import node_helpers

LOG = logging.getLogger("SECoursesViggleRemake")
ASSETS = Path(__file__).resolve().parent / "assets" / "viggle_remake"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

FPS, AUDIO_SR, AUDIO_LATENT_FPS = 24, 32000, 40
LENS = [17 * k + 5 for k in range(5, 21)]          # 90 .. 345 frames
PREFIX = 17                                        # a hop opens with the last 17 frames of the take it continues
AREA = {"736": 1280 * 736, "480": 832 * 480}
AMAX = 960 / 416                                   # the widest aspect the model takes (2.31:1)
SIGMAS = {"swap": [1.0, 0.990476, 0.965243, 0.923077, 0.8, 0.631579, 0.0],
          "edit": [1.0, 0.983607, 0.96, 0.923077, 0.857143, 0.705882, 0.0]}
MODES = ["Character swap (people become your characters)", "Video edit (change objects, background or style; people stay)"]
TIERS = ["1280x736 class (best quality)", "832x480 class (fast draft)"]
REF_MODES = ["Auto: paint the keyframes from my photos and text (recommended)",
             "My gallery images are finished reference frames (no painting)"]
PROMPT_MODES = ["Auto: Qwen3.5 9B looks at each window and writes its prompt (best)",
                "Template: built-in prompt from my text (fast)",
                "My text is the complete six-section prompt (advanced)"]
OUTPUT_SIZES = ["1080p: 1920 long edge at the source aspect (recommended)", "Render size (no upscale)",
                "Source resolution"]
OUTFITS = ["Keep each person's original clothes (best for recasting real people)",
           "Whole person from the photo or text: face, hair, body and outfit"]
IMAGE_REF = re.compile(r"@(?:image|img|picture|pic|photo)(\d+)\b", re.I)
SECTIONS = ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:",
            "overall_soundscape:", "non_diegetic_music:")


def mode_key(mode):
    return "edit" if str(mode).lower().startswith("video edit") or str(mode) == "edit" else "swap"


def tier_key(tier):
    return "480" if "480" in str(tier) else "736"


# ----------------------------------------------------------------------------------------------------------------------
# The official node pack's math (Viggle/Viggle-Remake comfyui/ComfyUI-Viggle-Remake/nodes.py)
# ----------------------------------------------------------------------------------------------------------------------

def lanczos(image, width, height):
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)


def cover(image, width, height):
    h, w = image.shape[1], image.shape[2]
    s = max(width / w, height / h)
    sw, sh = max(width, round(w * s)), max(height, round(h * s))
    left, top = (sw - width) // 2, (sh - height) // 2
    return lanczos(image, sw, sh)[:, top:top + height, left:left + width]


def stamps(nf):
    """The conditioner's 2 fps block labels for an nf-frame clip."""
    idx, cursor = [], 0.0
    while round(cursor) < nf:
        if not idx or round(cursor) > idx[-1]:
            idx.append(round(cursor))
        cursor += FPS / 2
    t = [i / 2 for i in range(len(idx))]
    t += t[-1:] * (len(t) % 2)
    return [(t[i] + t[i + 1]) / 2 for i in range(0, len(t), 2)]


def remake_conditioning(clip, vae, audio_vae, source, prompt, refs, pins, nf, short_edge=None, audio=None):
    """RemakeConditioning.run. `source` already on its canvas (multiples of 32) is used as is, as the official
    comfy worker does (short_edge = the canvas's own); otherwise it is fitted onto the 16:9-class canvas."""
    refs = [r[:1, ..., :3] for r in refs if r is not None]
    if not refs:
        raise ValueError("Viggle Remake needs at least one reference frame")
    if len(refs) > 4:
        raise ValueError(f"Viggle Remake takes at most 4 reference frames per window, got {len(refs)}")
    pins = [int(p) for p in pins]
    if (nf - 5) % 17 or not 90 <= nf <= 345:
        raise ValueError(f"frames must be 17n+5 between 90 and 345, got {nf}")
    if len(pins) not in (0, len(refs)):
        raise ValueError(f"give one pin per reference image or none: {len(pins)} pins, {len(refs)} refs")
    if not all(0 <= p < nf for p in pins):
        raise ValueError(f"pins must be in [0, {nf}): {pins}")
    source = source[..., :3]
    h, w = source.shape[1], source.shape[2]
    se = short_edge or min(h, w)
    if min(h, w) != se or h % 32 or w % 32:
        long = se * 16 // 9 // 32 * 32
        w, h = (long, se) if w >= h else (se, long)
        source = comfy.utils.common_upscale(source.movedim(-1, 1), w, h, "bicubic", "center").movedim(1, -1)
    source = source[:nf]
    if source.shape[0] != nf:
        raise ValueError(f"the source has {source.shape[0]} frames, {nf} needed")

    segments = ["<Video 1>: ", *["<%.1f seconds>" % s for s in stamps(nf)],
                *["<Picture %d>: " % (i + 1) for i in range(len(refs))], prompt]
    tokens = {"qwen3vl_32b": [[t for s in segments for t in clip.tokenize(s)["qwen3vl_32b"][0]]]}
    positive = clip.encode_from_tokens_scheduled(tokens)

    z = vae.encode(source)
    blocks = [{"kind": "video", "latent_t": z.shape[2], "latent_h": h // 16, "latent_w": w // 16,
               "ref_audio_t": 0, "latent": z, "audio_latent": None}]
    for r in refs:
        rh, rw = r.shape[1], r.shape[2]
        th = max(32, round(rh * se / min(rh, rw) / 32) * 32)
        tw = max(32, round(rw * se / min(rh, rw) / 32) * 32)
        r = r if (rh, rw) == (th, tw) else lanczos(r, tw, th)
        blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": vae.encode(r)})
    keyframes = []
    for i, (r, p) in enumerate(zip(refs, pins)):
        if (r.shape[1], r.shape[2]) != (h, w):
            r = lanczos(r, w, h) if i == 0 else cover(r, w, h)
        keyframes.append({"resolved_frame_index": p, "latent": vae.encode(r)})
    values = {"minimax_refs": blocks, "minimax_keyframes": keyframes} if keyframes else {"minimax_refs": blocks}
    positive = node_helpers.conditioning_set_values(positive, values)

    n = round((nf + 1) / FPS * AUDIO_SR)
    wav = torch.zeros(2, n)
    if audio is not None:
        wav, sr = audio["waveform"][0].float(), audio["sample_rate"]
        wav = wav.repeat(2, 1) if wav.shape[0] == 1 else wav[:2]
        wav = wav[:, :round(nf / FPS * sr)]
        wav = comfy.audio.resample(wav, sr, AUDIO_SR) if sr != AUDIO_SR else wav
    wav = torch.nn.functional.pad(wav, (0, max(0, n - wav.shape[1])))[:, :n]
    wav = torch.nn.functional.pad(wav, (0, -n % 800))
    za = audio_vae.encode(wav[None].movedim(1, -1))[..., :round(nf / FPS * AUDIO_LATENT_FPS)]
    video = torch.zeros(1, 24, (nf - 5) // 17 * 5 + 2, h // 16, w // 16)
    latent = {"samples": comfy.nested_tensor.NestedTensor((video, za)),
              "noise_mask": comfy.nested_tensor.NestedTensor((torch.ones_like(video), torch.zeros_like(za)))}
    return positive, latent


def keyframe_until_model(model, keyframe_until):
    """RemakeKeyframeUntil.run: the keyframes condition every forward whose sigma is at least keyframe_until."""
    def release(executor, x, timestep, context, transformer_options, minimax_payload=None, **kwargs):
        p = minimax_payload or {}
        if p.get("keyframes") and float(timestep.flatten()[0]) / 1000 < keyframe_until:
            refs = p.get("refs") or []
            minimax_payload = dict(p, keyframes=None, layout=None,
                                   cond_video_latents=[r["latent"] for r in refs if "latent" in r],
                                   cond_audio_latents=[r["audio_latent"] for r in refs if r.get("audio_latent") is not None])
        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)

    m = model.clone()
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "viggle_remake_keyframe_until", release)
    return m


class RemakeNoiseSource:
    """RemakeNoise: one CPU generator, drawn once per reference and keyframe latent before the target's noise."""

    def __init__(self, seed, positive):
        c = positive[0][1]
        self.seed = int(seed)
        self.skip = [b["latent"].shape for b in c.get("minimax_refs", []) + c.get("minimax_keyframes", []) if "latent" in b]

    def generate_noise(self, input_latent):
        g = torch.Generator().manual_seed(self.seed)
        for shape in self.skip:
            torch.randn(shape, generator=g)
        return comfy.nested_tensor.NestedTensor([torch.randn(t.shape, generator=g) for t in input_latent["samples"].unbind()])


def apply_prefix(vae, latent, prefix, prefix_frames=PREFIX, prefix_at=-1):
    """RemakePrefix.run: frames [at, at + k) of the previous take open this render, clean (noise mask 0)."""
    k = prefix_frames
    at = len(prefix) - k if prefix_at < 0 else prefix_at
    px = prefix[at:at + k, ..., :3]
    video, audio = latent["samples"].unbind()
    vmask, amask = latent["noise_mask"].unbind()
    n = k // 17 * 5
    if k % 17 or n >= video.shape[2]:
        raise ValueError(f"prefix_frames must be 17m and shorter than the render, got {k}")
    if tuple(px.shape[:3]) != (k, video.shape[3] * 16, video.shape[4] * 16):
        raise ValueError(f"the prefix must be {k} frames on the {video.shape[4] * 16}x{video.shape[3] * 16} canvas, got {tuple(px.shape)}")
    clean = vae.encode(torch.cat([px, px[-1:].repeat(5, 1, 1, 1)]))[:, :, :n]
    video, vmask = video.clone(), vmask.clone()
    video[:, :, :n] = clean.to(video)
    vmask[:, :, :n] = 0
    return {**latent, "samples": comfy.nested_tensor.NestedTensor((video, audio)),
            "noise_mask": comfy.nested_tensor.NestedTensor((vmask, amask))}


# ----------------------------------------------------------------------------------------------------------------------
# Clip analysis: canvas, cuts, windows (the official agent server's rules)
# ----------------------------------------------------------------------------------------------------------------------

def fit(a, area):
    """Canvas for aspect a = w/h: multiples of 32, area in [0.8, 1] x area, the largest within 3 % of a (16:9 gives
    832x480 / 1280x736), else the closest. Frames are stretched onto it, never cropped; the final is stretched back."""
    c = [(abs(math.log(W / H / a)), W * H, W, H) for H in range(32, 2049, 32)
         for W in {32 * math.floor(H * a / 32), 32 * math.ceil(H * a / 32)} if W and 0.8 * area <= W * H <= area]
    ok = [x for x in c if x[0] <= 0.03]
    return list(max(ok, key=lambda x: (x[1], -x[0]))[2:] if ok else min(c)[2:])


def find_cuts(v, thr=22, spike=3):
    """Hard cuts as first-frame-of-new-shot indices (common.find_cuts): thumbnail mean abs diff plus a colour-histogram
    jump, or an isolated jump against the neighbouring frames; candidates under 7 frames apart merge."""
    small = v[:, ::4, ::4].astype(np.int16)
    if len(small) < 2:
        return []
    d = np.abs(small[1:] - small[:-1]).mean(axis=(1, 2, 3))
    hist = np.stack([np.concatenate([np.histogram(f[..., c], 16, (0, 256))[0] for c in range(3)]) for f in small])
    hist = hist / hist.sum(1, keepdims=True)
    hd = np.abs(hist[1:] - hist[:-1]).sum(1)
    cut = (d > thr) & (hd > 0.25)
    nb = np.array([np.median(np.r_[d[max(0, i - 4):i], d[i + 1:i + 5]]) if len(d) > 1 else d[i] for i in range(len(d))])
    cut |= (d > thr) & (d / np.maximum(nb, 1) > spike)
    cut |= (d > 8) & (d / np.maximum(nb, 1) > 8)                      # a hard cut between two dark shots
    lum = small.mean(axis=(1, 2, 3))
    cut |= (d > 12) & (d / np.maximum(nb, 1) > 4) & (np.maximum(lum[1:], lum[:-1]) < 30)   # between two low-key shots
    cuts, last = [], -10
    for i in np.where(cut)[0]:
        # a run of consecutive candidates (a whip, a strobe) stays one cut; montage cuts 4-6 frames apart are kept
        if i + 1 - last > 6 or (i + 1 - last > 3 and d[i] > 2 * thr):
            cuts.append(int(i) + 1)
        last = int(i) + 1
    return cuts


def plan_windows(cuts, n, maxlen, maxcuts):
    """kit.windows: windows end on cuts, at most maxlen frames and (where the cuts allow) maxcuts cuts inside; a shot
    longer than one window is continued by hops whose render starts PREFIX frames into the previous take."""
    ls = [x for x in LENS if x <= maxlen]
    rnd = lambda m: min(x for x in ls if x >= m)  # noqa: E731
    out, s, p = [], 0, 0
    while True:
        r = s - p
        cand = [e for e in cuts if r + ls[0] <= e <= r + ls[-1] and s < e < n and r + rnd(e - r) <= n]
        if n - r <= ls[-1] and (not cand or sum(s < c < n for c in cuts) <= maxcuts):
            break
        ok = [e for e in cand if sum(r < c < r + rnd(e - r) for c in cuts) <= maxcuts]
        e = max(ok) if ok else min(cand) if cand else r + ls[-1]
        out.append({"render": [r, r + rnd(e - r)], "own": [s, e],
                    **({"prefix_of": len(out) - 1, "prefix_at": r - out[-1]["render"][0]} if p else {})})
        s, p = e, 0 if e in cuts else PREFIX
    ln = rnd(max(n - s + p, ls[0]))
    if p:
        s = out[-1]["own"][1] = n - ln + PREFIX
        out.append({"render": [n - ln, n], "own": [s, n], "prefix_of": len(out) - 1,
                    "prefix_at": n - ln - out[-1]["render"][0]})
    else:
        out.append({"render": [n - ln, n], "own": [s, n]})
    return out


def run(cmd, **kw):
    done = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW, **kw)
    if done.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({done.returncode}): {done.stderr.decode(errors='replace')[-1500:]}")
    return done.stdout


def ffmpeg_bin(name="ffmpeg"):
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} is not on PATH; Viggle Remake needs ffmpeg and ffprobe")
    return path


def probe(path):
    info = json.loads(run([ffmpeg_bin("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"{Path(path).name} has no video stream")
    w, h = int(video["width"]), int(video["height"])
    rotation = 0
    for side in video.get("side_data_list", []) or []:
        rotation = int(side.get("rotation", 0) or 0) or rotation
    rotation = int(video.get("tags", {}).get("rotate", rotation) or rotation)
    if abs(rotation) % 180 == 90:
        w, h = h, w
    duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0)
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    return w, h, duration, has_audio


def decode_frames(path, start, frames, width, height):
    raw = run([ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(path), "-an",
               "-vf", f"fps={FPS},scale={width}:{height}:flags=bicubic,setsar=1", "-frames:v", str(frames),
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def decode_audio(path, start, seconds, has_audio):
    """The source soundtrack of the span as float32 [2, n] at 48 kHz (silence when the clip has none)."""
    rate = 48000
    if not has_audio:
        return torch.zeros(2, round(seconds * rate)), rate
    raw = run([ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{seconds:.4f}", "-i", str(path),
               "-vn", "-f", "f32le", "-ac", "2", "-ar", str(rate), "-"])
    wav = torch.frombuffer(bytearray(raw), dtype=torch.float32).view(-1, 2).T.contiguous()
    return torch.nn.functional.pad(wav, (0, max(0, round(seconds * rate) - wav.shape[1]))), rate


def face_scorer():
    """SCRFD faces (insightface det_10g, the detector of our mouth pass) -> callable(frame uint8) -> (count, area), or None."""
    try:
        import onnxruntime as ort
        from insightface.model_zoo.scrfd import SCRFD
        from .codeformer_mouth import model_path
        path = model_path("insightface", "models/buffalo_l/det_10g.onnx")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
        det = SCRFD(model_file=path, session=session)
        det.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=.5)
    except Exception as error:  # the plan still works without it: keyframes fall back to sharp mid-shot frames
        LOG.warning("[Viggle Remake] face detector unavailable (%s); keyframes use sharpness only", error)
        return None

    def score(frame):
        boxes, _ = det.detect(np.ascontiguousarray(frame[..., ::-1]), max_num=0)
        if boxes is None or not len(boxes):
            return 0, 0.0
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return int(len(boxes)), float(areas.sum()) / (frame.shape[0] * frame.shape[1])
    return score


def sharpness(frame):
    g = frame[::2, ::2].astype(np.float32).mean(-1)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def pick_frame(cond, a, b, scorer, swap):
    """The keyframe of shot span [a, b): >= 3 frames from its cuts, the most and largest faces (swap), then sharpest."""
    lo, hi = a + 3 if b - a > 8 else a, b - 3 if b - a > 8 else b
    step = max(1, (hi - lo) // 12)
    best, key = (lo + hi) // 2, None
    for f in range(lo, hi, step):
        faces = scorer(cond[f]) if (scorer is not None and swap) else (0, 0.0)
        k = (faces[0] > 0, faces[1], sharpness(cond[f]) / 1e4 - abs(f - (lo + hi) / 2) / max(1, hi - lo))
        if key is None or k > key:
            best, key = f, k
    return best


# ----------------------------------------------------------------------------------------------------------------------
# Gallery and text helpers
# ----------------------------------------------------------------------------------------------------------------------

def gallery_module():
    import nodes
    import importlib
    cls = nodes.NODE_CLASS_MAPPINGS.get("SECoursesReferenceGallery")
    if cls is None:
        raise RuntimeError("The SECourses Reference Gallery (FoleyExtension) is not installed")
    return importlib.import_module(cls.__module__)


def pil_to_tensor(image):
    image = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    pixels = np.array(Image.alpha_composite(background, image).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)


def tensor_to_pil(image):
    return Image.fromarray(np.clip(image[0, ..., :3].cpu().numpy() * 255 + .5, 0, 255).astype(np.uint8))


def cast_for(text, target):
    """@image1 in the user's text as the painter (<Picture 2>, image 1 is the frame) or the prompt (<Subject 1>) names it."""
    if target == "paint":
        return IMAGE_REF.sub(lambda m: f"the person in <Picture {int(m.group(1)) + 1}>", text)
    return IMAGE_REF.sub(lambda m: f"<Subject {int(m.group(1))}>", text)


def ts(frame):
    ms = round(frame / FPS * 1000)
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def work_root():
    root = Path(folder_paths.get_temp_directory()) / "viggle_remake"
    root.mkdir(parents=True, exist_ok=True)
    return root


def contact_sheet(frames, first, labels_from=0, cols=4, width=1280):
    """Frames in a grid with their window times burned in (for the prompt writer)."""
    n = len(frames)
    rows = math.ceil(n / cols)
    h0, w0 = frames[0].shape[:2]
    cw = width // cols
    ch = round(cw * h0 / w0)
    sheet = Image.new("RGB", (cw * cols, ch * rows), "black")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", max(14, cw // 14))
    except OSError:
        font = ImageFont.load_default()
    for i, (f, frame) in enumerate(zip(first, frames)):
        tile = Image.fromarray(frame).resize((cw, ch), Image.LANCZOS)
        x, y = i % cols * cw, i // cols * ch
        sheet.paste(tile, (x, y))
        label = ts(f - labels_from)
        draw.rectangle((x, y, x + cw // 3, y + max(18, cw // 10)), fill="black")
        draw.text((x + 4, y + 2), label, fill="yellow", font=font)
    return sheet


# ----------------------------------------------------------------------------------------------------------------------
# Nodes
# ----------------------------------------------------------------------------------------------------------------------

class SEViggleRemakePlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (MODES, {"tooltip": "Character swap: the people you name become your characters (face, hair, body; clothes optional). Video edit: an object is removed or replaced, the background or the weather changes, the people stay."}),
                "quality": (TIERS, {"tooltip": "1280x736 class (the canvas follows your video's aspect): the published high-resolution setting, used for the 1080p examples. 832x480 class: about 3x faster drafts."}),
                "max_window_seconds": (["Auto (longest my GPU handles)", "14.4 s (345 frames)", "10.1 s (243 frames)", "7.3 s (175 frames)", "5.2 s (124 frames)"], {"tooltip": "Longest single render. Longer clips are split at their cuts; a long shot continues seamlessly in hops. Auto: 345 frames on 32 GB+ cards, 175 on 24 GB, 124 below (with Low VRAM on). Shorter windows use less VRAM and take less time each."}),
                "references_mode": (REF_MODES, {"tooltip": "Auto: one keyframe per shot is chosen (largest faces, sharp, away from cuts) and painted by the local MiniMax H3 Image model from your photos and text. Or add your own finished reference frames (frames of your video already edited) to the gallery."}),
                "outfit": (OUTFITS, {"tooltip": "Swap only. Keep the original clothes: the new person takes the role in the costume of the scene (the CEO recast examples). Whole person: face, hair, build and the outfit from your photo or text change (the official recipe for mascots, animals, invented characters)."}),
            },
            "optional": {
                "references": ("SECOURSES_REF_PACK", {"tooltip": "The gallery: @video1 = your video (trim it there), @image1..@image4 = photos of the new characters, the text = who becomes whom, e.g. 'Elon Musk (@image1) replaces the man in the dark blazer on the right'."}),
                "video": ("VIDEO", {"tooltip": "SwarmUI / API: the source video, used when no gallery is connected."}),
                "photo_1": ("IMAGE",), "photo_2": ("IMAGE",), "photo_3": ("IMAGE",), "photo_4": ("IMAGE",),
                "max_cuts_per_window": ("INT", {"default": 3, "min": 0, "max": 12, "tooltip": "Windows with many cuts drop or reorder short shots; at most this many cuts inside one render where the cuts allow."}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01, "tooltip": "Skip the start of the video (the gallery trim also works)."}),
                "max_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1, "tooltip": "0 = the whole video (after trimming). Each 14 s window takes several minutes: start with a short clip."}),
                "people": ("STRING", {"default": "", "tooltip": "Who becomes whom, set with the Find people button: each actor of your video (found by face) and the photo that replaces them. Empty: your text decides."}),
                # last: a socket-only STRING keeps a widget-value slot in the frontend; anywhere earlier it shifts the values after it
                "text": ("STRING", {"forceInput": True, "tooltip": "SwarmUI / API: who becomes whom (or the edit), used when no gallery is connected."}),
            },
        }

    RETURN_TYPES = ("VIGGLE_PLAN", "IMAGE", "STRING")
    RETURN_NAMES = ("plan", "keyframe_sources", "report")
    FUNCTION = "plan"
    CATEGORY = "SECourses/Viggle Remake"
    DESCRIPTION = ("Cuts your video into Viggle Remake render windows: 24 fps on the model's canvas at your video's aspect, "
                   "hard cuts detected, windows ending on cuts (long shots continue seamlessly), one keyframe per shot.")

    def plan(self, mode, quality, max_window_seconds, references_mode, outfit, references=None, video=None, text=None,
             photo_1=None, photo_2=None, photo_3=None, photo_4=None, max_cuts_per_window=3, start_seconds=0.0, max_seconds=0.0,
             people=""):
        from .viggle_remake_cast import FaceIndex, match_frame, parse_cast
        mode, tier = mode_key(mode), tier_key(quality)
        source_path, trim_start, trim_end, photos, cast = None, 0.0, None, [], ""
        if references is not None:
            gallery = gallery_module()
            videos = references.get("videos") or []
            if not videos:
                raise ValueError("Add your video to the gallery (+ Add references): it is @video1.")
            if len(videos) > 1:
                LOG.warning("[Viggle Remake] %d videos in the gallery; @video1 is used", len(videos))
            entry = videos[0]
            source_path = gallery._resolve_reference_entry(entry)
            trim_start = float(entry.get("trim_start") or 0.0)
            trim_end = entry.get("trim_end")
            for item in references.get("images") or []:
                with Image.open(gallery._resolve_reference_entry(item)) as im:
                    photos.append(pil_to_tensor(im))
            photos += list(references.get("image_tensors") or [])
            cast = references.get("prompt", "") or ""
        if source_path is None:
            if video is None:
                raise ValueError("Connect the gallery (or a video) with your source clip.")
            stream = video.get_stream_source() if hasattr(video, "get_stream_source") else None
            if isinstance(stream, str) and os.path.isfile(stream):
                source_path = stream
            else:
                source_path = str(work_root() / f"input_{int(time.time() * 1000)}.mp4")
                video.save_to(source_path)
        if not cast:
            cast = text or ""
        photos += [p for p in (photo_1, photo_2, photo_3, photo_4) if p is not None]
        cast = cast.strip()
        own_refs = references_mode == REF_MODES[1]
        actors = parse_cast(people) if mode == "swap" and not own_refs else []
        if actors and max(k for k, _ in actors) > len(photos):
            raise ValueError(f"Find people assigns @image{max(k for k, _ in actors)}, but the gallery has {len(photos)} photo(s).")
        auto_cast = bool(actors and not cast)
        if auto_cast:
            cast = " ".join(f"The actor matched to @image{k} becomes the person in @image{k}." for k in sorted({k for k, _ in actors}))
        if not cast and not own_refs:
            raise ValueError("Write who becomes whom (swap), e.g. 'Elon Musk (@image1) replaces the man on the right', "
                             "or the change (edit), e.g. 'remove the wind turbines'.")
        if own_refs and not photos:
            raise ValueError("Reference-frame mode needs your finished reference frames in the gallery (images).")
        if len(photos) > 4 and own_refs:
            raise ValueError("At most 4 reference frames.")
        used = sorted({int(m.group(1)) for m in IMAGE_REF.finditer(cast)})
        if used and max(used) > len(photos):
            raise ValueError(f"@image{max(used)} has no matching photo in the gallery ({len(photos)} image(s)).")

        w, h, duration, has_audio = probe(source_path)
        start = float(trim_start) + float(start_seconds or 0.0)
        end = float(trim_end) if trim_end not in (None, "") else duration
        if max_seconds:
            end = min(end, start + float(max_seconds))
        span = max(0.0, end - start)
        real = int(span * FPS + 1e-6)
        if real < LENS[0]:
            raise ValueError(f"The clip is {span:.2f} s; Viggle Remake needs at least {LENS[0] / FPS:.2f} s ({LENS[0]} frames).")
        a = min(max(w / h, 1 / AMAX), AMAX)
        canvas = fit(a, AREA[tier])
        maxlen = self.max_frames(max_window_seconds, canvas)
        key = hashlib.sha1(json.dumps([str(source_path), os.path.getsize(source_path), os.path.getmtime(source_path),
                                       start, real, canvas, maxlen, int(max_cuts_per_window), mode]).encode()).hexdigest()[:16]
        work = work_root() / key
        work.mkdir(parents=True, exist_ok=True)
        cond_path = work / "cond.npy"
        t0 = time.perf_counter()
        cond = decode_frames(source_path, start, real, *canvas)
        real = len(cond)
        if real < LENS[0]:
            raise ValueError(f"Only {real} frames decoded; Viggle Remake needs at least {LENS[0]}.")
        draft = fit(a, AREA["480"])
        small = cond if tier == "480" else np.stack([np.asarray(Image.fromarray(f).resize(draft, Image.BILINEAR)) for f in cond])
        cuts = find_cuts(small)
        del small
        # one render must be 17k+5 long: the last shot plays on backwards and forwards, and the final cuts it off
        nf = real if real > LENS[-1] else min(x for x in LENS if x >= real)
        if nf > real:
            lo = cuts[-1] if cuts else 0
            back = list(range(real - 2, lo - 1, -1)) + list(range(lo + 1, real)) or [real - 1]
            cond = cond[list(range(real)) + [back[k % len(back)] for k in range(nf - real)]]
        np.save(cond_path, cond)
        wav, rate = decode_audio(source_path, start, real / FPS, has_audio)
        audio_path = work / "audio.pt"
        torch.save({"waveform": wav, "sample_rate": rate}, audio_path)

        windows = plan_windows(cuts, nf, maxlen, int(max_cuts_per_window))
        bounds = [0] + cuts + [nf]
        shots = [(s, e) for s, e in zip(bounds, bounds[1:]) if s < real]
        scorer = None if own_refs or actors else face_scorer()
        index = FaceIndex() if actors else None
        matched = {}

        def pick(s, e):
            if index is None:
                return pick_frame(cond, s, e, scorer, mode == "swap")
            lo, hi = (s + 3, e - 3) if e - s > 8 else (s, e)
            best, key = (lo + hi) // 2, None
            for f in range(lo, hi, max(1, (hi - lo) // 10)):
                found = match_frame(index, np.asarray(cond[f]), actors)
                area = sum((m["box"][2] - m["box"][0]) * (m["box"][3] - m["box"][1]) for m in found)
                k = (len(found), area, sharpness(cond[f]) / 1e4)
                if key is None or k > key:
                    best, key = f, k
                    matched[f] = found
            matched.setdefault(best, match_frame(index, np.asarray(cond[best]), actors))
            return best
        for i, win in enumerate(windows):
            a0, b0 = win["own"]
            b0 = min(b0, real)
            hop = "prefix_of" in win
            spans = [(max(s, a0), min(e, b0)) for s, e in shots if s < b0 and e > a0]
            if hop:  # the continued shot carries on from the prefix; it needs a keyframe only when nothing else has one
                rest = [sp for sp in spans if sp[0] > a0]
                spans = rest or spans
            long = [sp for sp in spans if sp[1] - sp[0] >= 12] or sorted(spans, key=lambda sp: sp[0] - sp[1])[:1]
            if len(long) > 4:
                long = sorted(sorted(long, key=lambda sp: sp[0] - sp[1])[:4])
            win["keyframes"] = [] if own_refs else [pick(s, e) for s, e in long]
            win["shots"] = [[max(s, win["render"][0]), min(e, win["render"][1])] for s, e in zip(bounds, bounds[1:])
                            if s < win["render"][1] and e > win["render"][0]]
        keyframes = sorted({f for win in windows for f in win["keyframes"]})
        photo_paths = []
        for i, p in enumerate(photos):
            path = work / f"photo_{i + 1}.png"
            tensor_to_pil(p).save(path)
            photo_paths.append(str(path))
        plan = {"version": 1, "mode": mode, "tier": tier, "work": str(work), "source": str(source_path), "start": start,
                "real": real, "nf": nf, "canvas": canvas, "src_size": [w, h], "aspect": w / h, "has_audio": has_audio,
                "cond": str(cond_path), "audio": str(audio_path), "cuts": cuts, "windows": windows, "keyframes": keyframes,
                "photos": photo_paths, "cast": cast, "own_refs": own_refs, "outfit": outfit, "max_frames": maxlen,
                "painted": {}, "people": {str(f): matched.get(f, []) for f in keyframes} if actors else {},
                "auto_cast": auto_cast}
        if own_refs:
            plan["painted"] = {}
            plan["ref_frames"] = photo_paths
        sheet = [torch.from_numpy(cond[f].astype(np.float32) / 255.0)[None] for f in keyframes] or [torch.zeros(1, 64, 64, 3)]
        report = (f"Viggle Remake plan ({mode}): {real} frames = {real / FPS:.2f} s at 24 fps on {canvas[0]}x{canvas[1]} "
                  f"(source {w}x{h}{', audio' if has_audio else ', no audio'}), {len(cuts)} cut(s), {len(windows)} window(s) of "
                  f"at most {maxlen} frames, {len(keyframes)} keyframe(s), {len(photos)} gallery image(s); "
                  f"{time.perf_counter() - t0:.1f} s.\n" + "\n".join(
                      f"w{i}: frames {w_['render'][0]}-{w_['render'][1]} ({w_['render'][1] - w_['render'][0]} rendered, keeps "
                      f"{w_['own'][0]}-{w_['own'][1]})" + (f", continues w{w_['prefix_of']}" if 'prefix_of' in w_ else "")
                      + (f", keyframes {w_['keyframes']}" if w_['keyframes'] else "") for i, w_ in enumerate(windows))
                  + ("\nmatched faces: " + "; ".join(f"f{f}: " + (", ".join(f"@image{m['photo']}" for m in plan['people'][str(f)]) or "none")
                                                      for f in keyframes) if actors else ""))
        LOG.info("[Viggle Remake] %s", report)
        same = all(s.shape == sheet[0].shape for s in sheet)
        return (plan, torch.cat(sheet) if same else sheet[0], report)

    @staticmethod
    def max_frames(choice, canvas):
        m = re.search(r"\((\d+) frames\)", str(choice))
        if m:
            return int(m.group(1))
        try:
            total = mm.get_total_memory(mm.get_torch_device()) / 1024 ** 3
        except Exception:
            total = 32
        big = canvas[0] * canvas[1] > AREA["480"]
        if total >= 30:
            return 345
        if total >= 22:
            return 175 if big else 345
        return 124 if big else 243


def cast_lines(cast):
    """[(sentence, photo numbers)] when the text has two or more sentences that each name one photo (and none names
    several), else None. Sentences naming no photo are notes that apply to every keyframe."""
    sentences = [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\n+", cast) if s.strip()]
    refs = [sorted({int(m.group(1)) for m in IMAGE_REF.finditer(s)}) for s in sentences]
    if any(len(r) > 1 for r in refs) or sum(1 for r in refs if r) < 2:
        return None
    return list(zip(sentences, refs))


def replaced_person(sentence):
    """'Elon Musk (@image3) replaces Andy, the man in the dark blazer.' -> 'Andy, the man in the dark blazer'."""
    text = IMAGE_REF.sub("", sentence).replace("()", "").strip().rstrip(".;")
    m = re.search(r"\b(?:replaces|replacing|replace|plays|becomes|takes the place of|instead of)\b\s*(.+)", text, re.I)
    return (m.group(1) if m else text).strip()


def visible_lines(clip, frame, lines, seed, faces=0):
    """Indices of the cast lines whose replaced person Qwen3.5 9B sees in the frame (None when its answer is unusable).
    It is asked about the movie person only: with the whole sentence it mixed up the new and the old names."""
    from comfy_extras.nodes_textgen import TextGenerateV2
    people = [(i, replaced_person(s)) for i, (s, r) in enumerate(lines) if r]
    listing = "\n".join(f"{n + 1}. {text}" for n, (_, text) in enumerate(people))
    prompt = ("Look at this movie frame. For each numbered description, answer yes if a person matching it is in the "
              "frame, even partly, small, blurred or seen from behind; otherwise answer no. Reply with one line per "
              "number, like '1: yes', and nothing else.\n" + listing)
    answer = TextGenerateV2.execute(clip=clip, prompt=prompt, max_length=16 * len(people) + 16,
                                    sampling_mode={"sampling_mode": "off"}, thinking=False,
                                    images={"image1": scaled_frame(frame)}).args[0]
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).lower()
    found = dict((int(n), v == "yes") for n, v in re.findall(r"(\d+)\s*[:.)-]\s*(yes|no)", answer))
    if set(found) != set(range(1, len(people) + 1)):
        LOG.warning("[Viggle Remake] keyframe check gave no usable answer (%r); every person is painted", answer[:200])
        return None
    seen = [people[n - 1][0] for n in sorted(found) if found[n]]
    if seen or not faces:
        return seen
    # The detector sees faces the yes/no check did not place (a blurred close-up of one of them): ask which ones they are.
    count = min(faces, len(people))
    prompt = (f"Look at this movie frame. It shows {count} person{'s' if count > 1 else ''} up close or in part. Which of "
              f"these numbered descriptions fit{'s' if count == 1 else ''} the visible person{'s' if count > 1 else ''} best? "
              f"Reply with only {'the number' if count == 1 else f'{count} numbers separated by commas'}.\n" + listing)
    answer = TextGenerateV2.execute(clip=clip, prompt=prompt, max_length=24, sampling_mode={"sampling_mode": "off"},
                                    thinking=False, images={"image1": scaled_frame(frame)}).args[0]
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    picked = [int(x) for x in re.findall(r"\d+", answer) if 1 <= int(x) <= len(people)][:count]
    return sorted({people[n - 1][0] for n in picked}) if picked else None


def scaled_frame(frame, megapixels=1.0):
    h, w = frame.shape[1:3]
    scale = min(1.0, math.sqrt(megapixels * 1e6 / (w * h)))
    return frame if scale >= 1 else lanczos(frame, round(w * scale / 32) * 32, round(h * scale / 32) * 32)


def paint_instruction(plan, cast=None, photo_ids=None):
    """The edit instruction of a keyframe: <Picture 1> is the frame, the photos it uses follow as <Picture 2>, ...
    All people go into one edit: painting them one per pass on the previous result made later passes repaint the
    earlier people (2026-11-24 test, three recasts on one frame). A keyframe often shows only some of the listed people
    (a close-up, a back view): the instruction says that nobody is added, which the painter otherwise did, turning a
    close-up into a posed group shot of the whole cast."""
    mode, photos = plan["mode"], plan.get("photos")
    cast = plan["cast"] if cast is None else cast
    photo_ids = list(range(1, len(photos or []) + 1)) if photo_ids is None else photo_ids
    slot = {k: i + 2 for i, k in enumerate(photo_ids)}
    cast = IMAGE_REF.sub(lambda m: f"the person in <Picture {slot.get(int(m.group(1)), int(m.group(1)) + 1)}>", cast)
    photos = photo_ids
    if mode == "edit":
        return (f"<Picture 1> is a frame from a video. Edit it: {cast.rstrip('.')}. Fill any space the change opens with "
                f"what would naturally be there. Keep everything else in <Picture 1> exactly as it is: the people, their "
                f"poses, faces and clothes, the camera framing, composition, lighting and colours.")
    keep = plan.get("outfit", OUTFITS[0]) == OUTFITS[0]
    who = (" Each new person has the exact face, hair, skin tone, age and identity of their photo." if photos else "")
    clothes = (" They wear the original clothes of the person they replace." if keep else
               " Their face, hair, body and outfit all come from their photo or description; none of the original person's clothes, hat or glasses remain.")
    return (f"<Picture 1> is a frame from a movie scene. Edit it: {cast.rstrip('.')}. Change only the people of this list "
            f"who are visible in <Picture 1>; anyone on the list who is not in <Picture 1> stays absent: add nobody, keep "
            f"the number of people, their sizes and their places.{who}{clothes} Each new person is exactly where the replaced "
            f"person is, with the same pose, head angle, expression, gaze, crop and motion blur; a person seen from behind "
            f"stays seen from behind. Keep everything else in <Picture 1> exactly as it is: the camera framing and "
            f"composition, the lighting and colours, the background, props and every other person. A photorealistic film "
            f"frame, not a collage or a portrait.")


def person_instruction(whole, centred=False):
    """The edit of one matched person in their own crop (cast mode): the crop holds that person's head near its top."""
    look = ("their face, hair, body and outfit all come from <Picture 2>; none of the original clothes, hat or glasses remain"
            if whole else "they keep the clothes of <Picture 1>")
    where = "in the centre" if centred else "near the top centre"
    return ("<Picture 1> is a crop of a movie frame. The person whose face is " + where + " of <Picture 1> becomes "
            "the person in <Picture 2>: the exact face, hair, skin tone, age and identity of <Picture 2>, and " + look + ". "
            "Keep the pose, head angle, expression, gaze, mouth, focus, motion blur and lighting of <Picture 1> exactly; "
            "keep everything else in <Picture 1> unchanged. A photorealistic film frame.")


class SEViggleRemakePaint:
    @classmethod
    def INPUT_TYPES(cls):
        from .minimax_h3_image_nodes import ENHANCE_MODES
        return {
            "required": {
                "plan": ("VIGGLE_PLAN",),
                "painter_model": ("MODEL", {"tooltip": "MiniMax H3 Image (INT8 ConvRot): the local image editor that paints the keyframes."}),
                "clip": ("CLIP", {"tooltip": "The MiniMax H3 Qwen3-VL 32B encoder (type minimax), shared with Viggle Remake."}),
                "image_vae": ("VAE", {"tooltip": "The MiniMax H3 Image VAE."}),
                "enhance": (ENHANCE_MODES, {"default": ENHANCE_MODES[2], "tooltip": "Off (default): the painter gets the keyframe instruction as written; it keeps each frame's composition, about 40 s per keyframe. The official MiniMax H3 Image edit enhancer (Qwen3.5 9B) rewrites it as a full caption: in our tests it painted the whole cast into close-ups that show one person (with reasoning, 3 minutes per keyframe) and misread the photos (fast)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 50, "tooltip": "MiniMax H3 Image is distilled for 6 steps."}),
                "paint_megapixels": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 8.0, "step": 0.1, "tooltip": "Painting size; the result is scaled to the render canvas. 2 MP keeps faces detailed."}),
            },
            "optional": {
                "enhancer_clip": ("CLIP", {"lazy": True, "tooltip": "Qwen3.5 9B (Load CLIP): looks at each keyframe to see which of your people are in it (when you name two or more), and runs the optional enhancer."}),
                "extra_instruction": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional words added to every keyframe's instruction, e.g. 'Elon Musk wears a black t-shirt'."}),
                "sam_model": ("MODEL", {"tooltip": "SAM 3.1 (Load Checkpoint sam3.1_multiplex_fp16): segments each repainted person so only that person is pasted back. Without it an ellipse around the head is used."}),
            },
        }

    RETURN_TYPES = ("VIGGLE_PLAN", "IMAGE", "STRING")
    RETURN_NAMES = ("plan", "painted_keyframes", "report")
    FUNCTION = "paint"
    CATEGORY = "SECourses/Viggle Remake"
    DESCRIPTION = "Paints every keyframe of the plan with MiniMax H3 Image edit: the source frame plus your photos -> the target frame."

    def check_lazy_status(self, plan, painter_model, clip, image_vae, enhance, seed, steps, paint_megapixels,
                          enhancer_clip=None, extra_instruction="", sam_model=None):
        from .minimax_h3_image_nodes import ENHANCE_MODES
        needs = plan.get("keyframes") and not plan.get("own_refs") and (
            enhance != ENHANCE_MODES[2] or (plan["mode"] == "swap" and cast_lines(plan["cast"]) and (
                not plan.get("people") or (not plan.get("auto_cast") and not all(plan["people"].values())))))
        return ["enhancer_clip"] if needs and enhancer_clip is None else []

    def paint(self, plan, painter_model, clip, image_vae, enhance, seed, steps, paint_megapixels,
              enhancer_clip=None, extra_instruction="", sam_model=None):
        import nodes
        from .viggle_remake_cast import SMALL_FACE, person_crop, person_mask, paint_size
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning
        from .minimax_h3_image_nodes import enhance_prompt

        plan = json.loads(json.dumps(plan))
        if plan.get("own_refs"):
            refs = [pil_to_tensor(Image.open(p)) for p in plan["ref_frames"]]
            return (plan, refs[0], "Your gallery images are the reference frames: nothing to paint.")
        cond = np.load(plan["cond"], mmap_mode="r")
        W, H = plan["canvas"]
        scale = math.sqrt(paint_megapixels * 1e6 / (W * H))
        pw, ph = max(256, round(W * scale / 32) * 32), max(256, round(H * scale / 32) * 32)
        photos = [pil_to_tensor(Image.open(p)) for p in plan["photos"]]
        out_dir = Path(plan["work"]) / f"paint_{hashlib.sha1(json.dumps(['cast6', plan.get('people'), seed, steps, enhance, paint_megapixels, plan['cast'], plan.get('outfit'), extra_instruction]).encode()).hexdigest()[:10]}"
        out_dir.mkdir(exist_ok=True)
        lines, painted, previews = [], {}, []
        scorer = face_scorer() if plan["mode"] == "swap" and cast_lines(plan["cast"]) else None
        whole = plan.get("outfit", OUTFITS[0]) != OUTFITS[0]

        def edit(images, instruction, w, h, seed_):
            prompt, _ = enhance_prompt(enhance, enhancer_clip, instruction, images, seed_, "SEViggleRemakePaint")
            positive, latent = MiniMaxH3ImageConditioning.execute(
                clip=clip, prompt=prompt, width=w, height=h, vae=image_vae,
                images={f"image_{i + 1}": im for i, im in enumerate(images)}).args
            negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
            samples = nodes.common_ksampler(painter_model, seed_, int(steps), 1.0, "euler", "simple", positive, negative, latent)[0]
            image = image_vae.decode(samples["samples"])
            return image.reshape(-1, *image.shape[-3:])[:1].float().cpu(), prompt
        progress = comfy.utils.ProgressBar(max(1, len(plan["keyframes"])))
        for k, frame in enumerate(plan["keyframes"]):
            mm.throw_exception_if_processing_interrupted()
            target = out_dir / f"f{frame}.png"
            src = torch.from_numpy(np.asarray(cond[frame]).astype(np.float32) / 255.0)[None]
            people = (plan.get("people") or {}).get(str(frame)) or []
            if not target.exists() and people:
                # cast mode: every matched person in their own crop, pasted back through their SAM 3.1 mask
                t0 = time.perf_counter()
                current, prompts = src.clone(), []
                for j, m in enumerate(people):
                    l, t, r, b = person_crop(m["box"], W, H, whole)
                    crop = current[:, t:b, l:r].clone()
                    cw, ch = r - l, b - t
                    w_, h_ = paint_size(cw, ch, max(0.5, paint_megapixels / 2))
                    face = [m["box"][0] - l, m["box"][1] - t, m["box"][2] - l, m["box"][3] - t]
                    instruction = person_instruction(whole, m["box"][3] - m["box"][1] < SMALL_FACE) + (" " + extra_instruction.strip() if extra_instruction.strip() else "")
                    out, prompt = edit([lanczos(crop, w_, h_), photos[m["photo"] - 1]], instruction, w_, h_, int(seed) + k * 16 + j)
                    out = lanczos(out, cw, ch).clamp(0, 1)
                    mask = person_mask(sam_model, crop, face, whole)[None, ..., None]
                    current[:, t:b, l:r] = crop * (1 - mask) + out * mask
                    prompts.append(prompt)
                tensor_to_pil(current).save(target)
                (out_dir / f"f{frame}.txt").write_text("\n\n".join(prompts), encoding="utf-8")
                lines.append(f"f{frame} ({ts(frame)}): " + ", ".join(f"@image{m['photo']}" for m in people)
                             + f" by face, painted in {time.perf_counter() - t0:.1f} s")
            elif not target.exists() and plan.get("people") and (plan.get("auto_cast") or enhancer_clip is None):
                tensor_to_pil(src).save(target)
                (out_dir / f"f{frame}.txt").write_text("no matched face: the source frame", encoding="utf-8")
                lines.append(f"f{frame} ({ts(frame)}): no matched face, source frame kept")
            elif not target.exists():
                t0 = time.perf_counter()
                cast, ids, seen = plan["cast"], list(range(1, len(photos) + 1)), "everyone"
                lines_ = cast_lines(plan["cast"]) if plan["mode"] == "swap" else None
                if lines_:
                    faces = scorer(np.asarray(cond[frame]))[0] if scorer is not None else 0
                    visible = visible_lines(enhancer_clip, src, lines_, int(seed) + k, faces)
                    if visible is not None:
                        cast = " ".join(s for i, (s, r) in enumerate(lines_) if not r or i in visible)
                        ids = sorted({r[0] for i, (s, r) in enumerate(lines_) if r and i in visible})
                        seen = ", ".join(f"@image{r}" for r in ids) or "nobody"
                if not ids and lines_ and seen == "nobody":
                    tensor_to_pil(src).save(target)
                    (out_dir / f"f{frame}.txt").write_text("nobody to replace: the source frame", encoding="utf-8")
                    lines.append(f"f{frame} ({ts(frame)}): nobody to replace, source frame kept")
                    painted[str(frame)] = str(target)
                    previews.append(torch.cat([src, src], dim=2))
                    progress.update(k + 1)
                    continue
                images = [lanczos(src, pw, ph)] + [photos[i - 1] for i in ids]
                instruction = paint_instruction(plan, cast, ids) + (" " + extra_instruction.strip() if extra_instruction.strip() else "")
                prompt, _ = enhance_prompt(enhance, enhancer_clip, instruction, images, int(seed) + k, "SEViggleRemakePaint")
                positive, latent = MiniMaxH3ImageConditioning.execute(
                    clip=clip, prompt=prompt, width=pw, height=ph, vae=image_vae,
                    images={f"image_{i + 1}": im for i, im in enumerate(images)}).args
                negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
                samples = nodes.common_ksampler(painter_model, int(seed) + k, int(steps), 1.0, "euler", "simple",
                                                positive, negative, latent)[0]
                image = image_vae.decode(samples["samples"])
                image = image.reshape(-1, *image.shape[-3:])[:1].float().cpu()
                tensor_to_pil(lanczos(image, W, H).clamp(0, 1)).save(target)
                (out_dir / f"f{frame}.txt").write_text(prompt, encoding="utf-8")
                lines.append(f"f{frame} ({ts(frame)}): {seen}, painted in {time.perf_counter() - t0:.1f} s")
            else:
                lines.append(f"f{frame} ({ts(frame)}): reused {target.name}")
            painted[str(frame)] = str(target)
            previews.append(torch.cat([src, pil_to_tensor(Image.open(target))], dim=2))
            progress.update(k + 1)
        plan["painted"] = painted
        report = f"Painted {len(painted)} keyframe(s) at {pw}x{ph} -> {W}x{H}:\n" + "\n".join(lines)
        LOG.info("[Viggle Remake] %s", report)
        return (plan, torch.cat(previews) if previews else torch.zeros(1, 64, 64, 3), report)


def template_prompt(plan, win, pictures):
    """The six sections from the user's text, the window's shots and its pictures (format of the official examples)."""
    r0, r1 = win["render"]
    shots = win["shots"]
    shot_of = lambda f: next((i + 1 for i, (s, e) in enumerate(shots) if s <= f < e), 1)  # noqa: E731
    pic_lines = " ".join(f"<Picture {i + 1}> is a frame of the target video from [Shot {shot_of(f)}] at {ts(f - r0)}."
                         for i, f in enumerate(pictures)) if pictures else ""
    cut_times = [ts(s - r0) for s, _ in shots[1:]]
    shot_text = f"the {len(shots)} shot{'s' if len(shots) > 1 else ''}" + (f" and the cuts at {', '.join(cut_times)}" if cut_times else "")
    detail = []
    for i, (s, e) in enumerate(shots):
        picks = [f"<Picture {k + 1}>" for k, f in enumerate(pictures) if s <= f < e]
        lead = f"[Shot {i + 1}]" if i == 0 else f"[Shot {i + 1}] At {ts(s - r0)}, the shot cuts to the next camera setup."
        detail.append(f"{lead} The framing, camera movement, positions, gestures and timing are exactly those of <Video 1> "
                      f"from {ts(s - r0)} to {ts(e - r0)}" + (f"; the scene matches {' and '.join(picks)}." if picks else "."))
    if plan["mode"] == "edit":
        change = cast_for(plan["cast"], "prompt").rstrip(".")
        return "\n".join([
            "subject_definitions:",
            "<Video 1> is the source video for the target video edit.",
            *[f"<Picture {i + 1}> is a frame of the target video, exactly as the target video shows it at that moment." for i in range(len(pictures))],
            f"The edit: {change}.",
            "", "summary:",
            f"[video editing] The target video is an edited version of <Video 1> in which {change[0].lower() + change[1:] if change else 'the change is applied'}, "
            "with the same people, framing, camera motion and timing as <Video 1>.",
            "", "retention_analysis:",
            f"<Video 1> (source video editing): fully_preserved - {shot_text}, the camera, every person, their faces, clothes, positions and movements, everything except the edit.",
            *[f"<Picture {i + 1}> (target keyframe): fully_preserved - the target video passes through this exact frame." for i in range(len(pictures))],
            "", "detailed_description:",
            "The target video has the look, lighting, colour and camera style of <Video 1>, with the edit applied in every frame.",
            *detail,
            "", "overall_soundscape:", "The source soundtrack of <Video 1>, unchanged.",
            "", "non_diegetic_music:", "N/A"])
    cast = cast_for(plan["cast"], "prompt").strip()
    keep = plan.get("outfit", OUTFITS[0]) == OUTFITS[0]
    subjects = sorted({int(m.group(1)) for m in IMAGE_REF.finditer(plan["cast"])})
    subj_lines = [f"<Subject {k}> is the recast person of photo {k}, looking exactly as in the pictures." for k in subjects]
    return "\n".join([
        "subject_definitions:",
        "<Video 1> is the source video for the editing task.",
        *([pic_lines] if pic_lines else []),
        *subj_lines,
        f"{cast.rstrip('.')}.",
        "", "summary:",
        "[video editing + character replacement] The target video is an edited version of <Video 1> in which the people "
        "named above are recast, looking exactly as they do in the pictures. All other people, the place and the soundtrack "
        "are unchanged; the shots, cuts, camera, motion and timing of <Video 1> are kept.",
        "", "retention_analysis:",
        f"<Video 1> (source video editing): fully_preserved - {shot_text}, the camera framing and movement, the background, "
        f"the unchanged people{', the clothing' if keep else ''}, and the motion, gestures, mouth movements and timing of every performance.",
        *[f"<Picture {i + 1}> (appears in [Shot {shot_of(f)}]): reference - a frame of the target video. The people in it, their faces "
          f"and clothing, and the background, framing and lighting are taken from <Picture {i + 1}>." for i, f in enumerate(pictures)],
        *[f"<Subject {k}>: fully_preserved - the face, hair and identity stay identical in every frame, through every cut and head turn." for k in subjects],
        "", "detailed_description:",
        "The target video is a realistic live-action scene with the lighting, colour and camera style of <Video 1>.",
        *detail,
        "Every recast person keeps the same identity in every frame.",
        "", "overall_soundscape:", "The source soundtrack continues throughout, with the original voices and ambience.",
        "", "non_diegetic_music:", "As in <Video 1>." if plan.get("has_audio") else "N/A"])


def valid_prompt(text, pictures):
    text = (text or "").strip()
    start = text.find(SECTIONS[0])
    if start < 0:
        return None
    text = text[start:]
    pos = [text.find(s) for s in SECTIONS]
    if any(p < 0 for p in pos) or pos != sorted(pos):
        return None
    if any(f"<Picture {i + 1}>" not in text for i in range(pictures)):
        return None
    text = text.replace("dimly lit", "low-key lit").replace(" dim ", " low-key ")
    return text.encode("ascii", "ignore").decode()


class SEViggleRemakePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": ("VIGGLE_PLAN",),
                "prompt_mode": (PROMPT_MODES, {"tooltip": "Auto: Qwen3.5 9B watches each window (a contact sheet of its frames with times) and the painted pictures and writes the six-section prompt with the official guide; a malformed answer falls back to the template. Template: no language model, a sound generic prompt. My text: the gallery text is used verbatim as the six-section prompt of every window."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "writer_clip": ("CLIP", {"lazy": True, "tooltip": "Qwen3.5 9B (Load CLIP). Loaded only in Auto mode."}),
            },
        }

    RETURN_TYPES = ("VIGGLE_PLAN", "STRING")
    RETURN_NAMES = ("plan", "prompts")
    FUNCTION = "write"
    CATEGORY = "SECourses/Viggle Remake"

    def check_lazy_status(self, plan, prompt_mode, seed, writer_clip=None):
        return ["writer_clip"] if prompt_mode == PROMPT_MODES[0] and writer_clip is None else []

    def write(self, plan, prompt_mode, seed, writer_clip=None):
        plan = json.loads(json.dumps(plan))
        guide = (ASSETS / "short_guide.md").read_text(encoding="utf-8")
        example = (ASSETS / ("example_edit_prompt.txt" if plan["mode"] == "edit" else "example_prompt.txt")).read_text(encoding="utf-8")
        cond = np.load(plan["cond"], mmap_mode="r")
        texts = []
        for i, win in enumerate(plan["windows"]):
            mm.throw_exception_if_processing_interrupted()
            pictures = win["keyframes"] if not plan.get("own_refs") else []
            npics = len(pictures) if pictures else len(plan.get("ref_frames") or [])
            text, how = None, ""
            if prompt_mode == PROMPT_MODES[2]:
                text, how = valid_prompt(plan["cast"], 0) or plan["cast"], "your text"
            elif prompt_mode == PROMPT_MODES[0]:
                try:
                    text = valid_prompt(self.llm(writer_clip, plan, win, pictures, guide, example, cond, int(seed) + i), npics)
                    how = "Qwen3.5 9B" if text else ""
                except Exception as error:
                    LOG.warning("[Viggle Remake] prompt writer failed on window %d: %s", i, error)
                if not text:
                    LOG.warning("[Viggle Remake] window %d: the writer's answer was not a valid six-section prompt; using the template", i)
            if not text:
                text, how = template_prompt(plan, win, pictures), how or "template"
            win["prompt"] = text
            texts.append(f"=== window {i} ({how}) ===\n{text}")
        return (plan, "\n\n".join(texts))

    @staticmethod
    def llm(clip, plan, win, pictures, guide, example, cond, seed):
        from comfy_extras.nodes_textgen import TextGenerateV2
        r0, r1 = win["render"]
        real_end = min(r1, plan["real"])
        idx = list(np.linspace(r0, real_end - 1, num=min(12, real_end - r0)).round().astype(int))
        sheet = contact_sheet([np.asarray(cond[f]) for f in idx], idx, labels_from=r0)
        shots = win["shots"]
        shot_lines = "\n".join(f"  [Shot {k + 1}] {ts(s - r0)} - {ts(min(e, r1) - r0)}" for k, (s, e) in enumerate(shots))
        pic_lines = "\n".join(f"  <Picture {k + 1}> = image {k + 1}: a painted frame of the TARGET video at {ts(f - r0)}"
                              for k, f in enumerate(pictures))
        who = cast_for(plan["cast"], "prompt")
        kind = "video edit" if plan["mode"] == "edit" else "character swap"
        brief = (f"BRIEF ({kind}). The window is {r1 - r0} frames at 24 fps = {(r1 - r0) / FPS:.3f} s; times run from 00:00.000 "
                 f"at its first frame.\nShots:\n{shot_lines}\nPictures (in order):\n{pic_lines or '  none'}\n"
                 f"The user's request (@imageN = <Subject N>): {who}\n"
                 + ("Outfits: each recast person wears the original clothes of the person they replace, as the pictures show.\n"
                    if plan["mode"] == "swap" and plan.get("outfit", OUTFITS[0]) == OUTFITS[0] else "")
                 + f"The LAST image is a contact sheet of the SOURCE window (<Video 1>), frames in order with their times.\n"
                 "Write the six sections for this window now: describe the TARGET video as it plays, every <Picture k> named, "
                 "English, plain ASCII, no edit instructions, nothing before 'subject_definitions:' and nothing after the last section.")
        system = ("You write prompts for Viggle Remake, a video model that remakes a source video (<Video 1>) using painted "
                  "frames of the target video (<Picture N>).\n\n" + guide + "\n\nFORMAT EXAMPLE (copy its structure):\n" + example)
        images = {f"image{k + 1}": pil_to_tensor(Image.open(plan["painted"][str(f)])) for k, f in enumerate(pictures)}
        images[f"image{len(images) + 1}"] = pil_to_tensor(sheet)
        vision = {k: v if v.shape[1] * v.shape[2] <= 1.2e6 else lanczos(v, *[round(x * math.sqrt(1.2e6 / (v.shape[1] * v.shape[2])) / 32) * 32 for x in (v.shape[2], v.shape[1])])
                  for k, v in images.items()}
        sampling = {"sampling_mode": "on", "temperature": 0.7, "top_k": 20, "top_p": 0.9, "min_p": 0.0,
                    "repetition_penalty": 1.05, "presence_penalty": 0.0, "seed": int(seed) % 0xffffffffffffffff}
        result = TextGenerateV2.execute(clip=clip, prompt=brief, max_length=2048, sampling_mode=sampling, thinking=False,
                                        images=vision, system_prompt=system, mtp="4")
        answer = result.args[0]
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
        return answer


class SEViggleRemakeRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Viggle Remake Swap or Edit (INT8 ConvRot / GGUF), or MiniMax H3 FL2VA with the Viggle LoRA through a bypass LoRA loader. Optional LoRAs and speed nodes go before this input."}),
                "clip": ("CLIP", {"tooltip": "The MiniMax H3 Qwen3-VL 32B encoder (type minimax)."}),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
                "plan": ("VIGGLE_PLAN",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "output_size": (OUTPUT_SIZES, {"tooltip": "1080p: the render is scaled (Lanczos) to 1920 on the long edge at your video's aspect, as in the 1080p examples. Render size: the canvas itself. Source resolution: your video's own size."}),
                "filename_prefix": ("STRING", {"default": "video/Viggle_Remake/Remake"}),
            },
            "optional": {
                "keyframe_until": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Official 0.9: the pinned keyframes condition the first four of the six steps, then only the references remain."}),
                "video_crf": ("INT", {"default": 16, "min": 0, "max": 40}),
                "save_takes": ("BOOLEAN", {"default": False, "tooltip": "Also save each window's raw render (debugging)."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VIDEO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_path", "report")
    FUNCTION = "render"
    CATEGORY = "SECourses/Viggle Remake"
    OUTPUT_NODE = True
    DESCRIPTION = "Renders every window of the plan with Viggle Remake, joins them, scales to 1080p and keeps the source soundtrack."

    def render(self, model, clip, video_vae, audio_vae, plan, seed, output_size, filename_prefix,
               keyframe_until=0.9, video_crf=16, save_takes=False, unique_id=None):
        from comfy_extras.nodes_custom_sampler import BasicGuider, SamplerCustomAdvanced
        import comfy.samplers

        mode = plan["mode"]
        if type(model.get_model_object("diffusion_model")).__name__ != "MiniMaxH3Model":
            raise ValueError("Viggle Remake needs a MiniMax H3 model: the Viggle Remake Swap/Edit file or FL2VA + the Viggle LoRA")
        windows = plan["windows"]
        if any("prompt" not in w for w in windows):
            raise ValueError("Connect the plan through Viggle Remake Prompt first")
        cond = np.load(plan["cond"], mmap_mode="r")
        audio = torch.load(plan["audio"])
        sr = audio["sample_rate"]
        W, H = plan["canvas"]
        own_refs = plan.get("own_refs")
        ref_frames = [pil_to_tensor(Image.open(p)) for p in plan.get("ref_frames") or []] if own_refs else []
        m = keyframe_until_model(model, float(keyframe_until))
        sampler = comfy.samplers.sampler_object("euler")
        sigmas = torch.tensor(SIGMAS[mode])
        takes, report = [], {"mode": mode, "canvas": [W, H], "seed": int(seed), "frames": plan["real"], "windows": []}
        t_all = time.perf_counter()
        for i, win in enumerate(windows):
            mm.throw_exception_if_processing_interrupted()
            t0 = time.perf_counter()
            r0, r1 = win["render"]
            nf = r1 - r0
            source = torch.from_numpy(np.asarray(cond[r0:r1]).astype(np.float32) / 255.0)
            if own_refs:
                refs, pins = ref_frames[:4], []
            else:
                missing = [f for f in win["keyframes"] if str(f) not in plan["painted"]]
                if missing:
                    raise ValueError(f"Keyframes {missing} are not painted: connect the plan through Viggle Remake Paint")
                refs = [pil_to_tensor(Image.open(plan["painted"][str(f)])) for f in win["keyframes"]]
                pins = [f - r0 for f in win["keyframes"]]
            a0, a1 = round(r0 / FPS * sr), round(r1 / FPS * sr)
            wav = audio["waveform"][:, a0:a1]
            positive, latent = remake_conditioning(clip, video_vae, audio_vae, source, win["prompt"], refs, pins, nf,
                                                   audio={"waveform": wav[None], "sample_rate": sr})
            if "prefix_of" in win:
                prev = takes[win["prefix_of"]]
                latent = apply_prefix(video_vae, latent, torch.from_numpy(prev.astype(np.float32) / 255.0), PREFIX, int(win["prefix_at"]))
            guider = BasicGuider.execute(m, positive).args[0]
            noise = RemakeNoiseSource(seed, positive)
            LOG.info("[Viggle Remake] window %d/%d: frames %d-%d (%d), %d reference(s), pins %s%s", i + 1, len(windows), r0, r1, nf,
                     len(refs), pins, f", continues window {win['prefix_of']}" if "prefix_of" in win else "")
            out = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent).args[0]
            video_latent, _ = out["samples"].unbind()
            frames = video_vae.decode(video_latent.to(mm.intermediate_device()))
            frames = frames.reshape(-1, *frames.shape[-3:])[:nf]
            take = (frames.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy())
            if take.shape[1:3] != (H, W):
                raise RuntimeError(f"the render came back {take.shape[2]}x{take.shape[1]}, expected {W}x{H}")
            takes.append(take)
            if save_takes:
                self.write_mp4(take, Path(plan["work"]) / f"take_w{i}_s{seed}.mp4", W, H, None, 18)
            report["windows"].append({"render": [r0, r1], "own": win["own"], "keyframes": win["keyframes"],
                                      "prefix_of": win.get("prefix_of"), "seconds": round(time.perf_counter() - t0, 1)})
        # join: each window keeps its own frames
        joined = np.concatenate([takes[i][w["own"][0] - w["render"][0]:w["own"][1] - w["render"][0]] for i, w in enumerate(windows)])
        joined = joined[:plan["real"]]
        ow, oh = self.output_size(output_size, plan)
        output_root = folder_paths.get_output_directory()
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, output_root, ow, oh)
        os.makedirs(folder, exist_ok=True)
        base = os.path.join(folder, f"{filename}_{counter:05}_")
        self.write_mp4(joined, base + ".mp4", W, H, (ow, oh), int(video_crf), plan)
        report.update({"output": base + ".mp4", "output_size": [ow, oh], "total_seconds": round(time.perf_counter() - t_all, 1),
                       "soundtrack": "the source clip's own audio" if plan.get("has_audio") else "none (the source has no audio)"})
        text = json.dumps(report, indent=2)
        with open(base + ".json", "w", encoding="utf-8") as f:
            f.write(text)
        from comfy_api.input_impl import VideoFromFile
        return {"ui": {"images": [{"filename": os.path.basename(base + ".mp4"), "subfolder": subfolder, "type": "output",
                                   "format": "video/mp4"}], "animated": (True,), "text": [text]},
                "result": (VideoFromFile(base + ".mp4"), base + ".mp4", text)}

    @staticmethod
    def output_size(choice, plan):
        W, H = plan["canvas"]
        sw, sh = plan["src_size"]
        a = plan["aspect"]
        if choice == OUTPUT_SIZES[1]:
            return W, H
        if choice == OUTPUT_SIZES[2]:
            return sw - sw % 2, sh - sh % 2
        if a >= 1:
            return 1920, 2 * round(1920 / a / 2)
        return 2 * round(1920 * a / 2), 1920

    @staticmethod
    def write_mp4(frames, path, W, H, size, crf, plan=None):
        vf = []
        if size and tuple(size) != (W, H):
            vf = ["-vf", f"scale={size[0]}:{size[1]}:flags=lanczos,setsar=1"]
        # the video-only intermediate stays in the plan's temp folder (ComfyUI clears its temp directory at start)
        video_only = (str(Path(plan["work"]) / f"video_only_{int(time.time() * 1000)}.mp4")
                      if plan and plan.get("has_audio") else str(path))
        proc = subprocess.Popen([ffmpeg_bin(), "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *vf, "-c:v", "libx264", "-preset", "fast",
                                 "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", video_only],
                                stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=CREATE_NO_WINDOW)
        try:
            for k in range(0, len(frames), 48):
                proc.stdin.write(np.ascontiguousarray(frames[k:k + 48]).tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        err = proc.stderr.read().decode(errors="replace")
        if proc.wait():
            raise RuntimeError(f"ffmpeg encode failed: {err[-1500:]}")
        if plan and plan.get("has_audio"):
            seconds = len(frames) / FPS
            run([ffmpeg_bin(), "-y", "-v", "error", "-nostdin", "-i", video_only, "-ss", f"{plan['start']:.3f}",
                 "-t", f"{seconds:.4f}", "-i", plan["source"], "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                 "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(path)])


def register_routes():
    try:
        from aiohttp import web
        from server import PromptServer
    except ImportError:
        return
    if getattr(PromptServer, "instance", None) is None:  # imported without a running server (tests, scripts)
        return
    # SwarmUI's backend loads this pack twice (ComfyUI's custom_nodes and SwarmUI's DLNodes); aiohttp refuses a second
    # POST route on the same path and the whole server then fails to start
    if any(getattr(r, "path", None) == "/secourses/viggle_remake/find_people" for r in PromptServer.instance.routes):
        return

    @PromptServer.instance.routes.post("/secourses/viggle_remake/find_people")
    async def find_people_route(request):
        """{entry: gallery video entry} -> {people: [{id, count, embedding, thumb, frame}], seconds}."""
        import asyncio
        from .viggle_remake_cast import find_people
        body = await request.json()
        entry = body.get("entry") or {}
        try:
            path = gallery_module()._resolve_reference_entry(entry)
        except Exception as error:
            return web.json_response({"error": f"video not found: {error}"}, status=400)

        def work():
            w, h, duration, _ = probe(path)
            start = float(entry.get("trim_start") or 0)
            end = float(entry.get("trim_end")) if entry.get("trim_end") not in (None, "") else duration
            scale = min(1.0, 960 / max(w, h))
            sw, sh = max(2, round(w * scale / 2) * 2), max(2, round(h * scale / 2) * 2)
            raw = run([ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}",
                       "-i", str(path), "-an", "-vf", f"fps=3,scale={sw}:{sh}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            frames = np.frombuffer(raw, np.uint8).reshape(-1, sh, sw, 3)[:240]
            return find_people([(round(i * FPS / 3), f) for i, f in enumerate(frames)])

        t0 = time.perf_counter()
        try:
            people = await asyncio.get_running_loop().run_in_executor(None, work)
        except Exception as error:
            return web.json_response({"error": str(error)}, status=500)
        return web.json_response({"people": people, "seconds": round(time.perf_counter() - t0, 1)})


register_routes()

NODE_CLASS_MAPPINGS = {
    "SEViggleRemakePlan": SEViggleRemakePlan,
    "SEViggleRemakePaint": SEViggleRemakePaint,
    "SEViggleRemakePrompt": SEViggleRemakePrompt,
    "SEViggleRemakeRender": SEViggleRemakeRender,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SEViggleRemakePlan": "Viggle Remake 1 - Plan (cuts, windows, keyframes)",
    "SEViggleRemakePaint": "Viggle Remake 2 - Paint Keyframes (MiniMax H3 Image)",
    "SEViggleRemakePrompt": "Viggle Remake 3 - Write Prompts (Qwen3.5 9B)",
    "SEViggleRemakeRender": "Viggle Remake 4 - Render, Join, 1080p",
}

"""SenseNova Realita nodes: one picture and a script, a voice or a soundtrack to a talking video of any length.

The engine is in realita_stream.py. Three uses, chosen by the audio that is connected:

* no audio            - Realita writes picture and speech from the script (Ref2VA);
* voice reference     - the script is spoken in the voice of a short clip (RefA2VA);
* soundtrack          - the person performs a given recording, which is kept as it is (RefA2V).

A script is the official Realita JSON: {"global_text": ..., "segments": [{"end_frame": 84, "motion_text": ...}, ...]}.
"""

import json
import math
import os
import re
import time

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.latent_formats
import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import InputImpl

from . import realita_script as script_tools
from . import realita_stream as rs
from . import realita_words
from .avatarforever_nodes import send_panel_preview
from .h3_streaming_nodes import FFmpegWriter, fit_waveform, mux_audio, normalize_waveform, write_wav
from .longcat_avatar_nodes import DEFAULT_WHISPER, _entry_path, _load_audio_file, _load_image_file, mono_16k
from .vidu_s3_nodes import preview_ids

LOG = "[Realita]"
GB = 1024 ** 3
SAMPLE_RATE = 32000
HOP = 800
VOICE_SECONDS = 15  # the longest voice clip; the official ones have 3 to 6 s
AUDIO_WINDOW = 600    # latents (15 s) the driving audio encoder sees, ending at the current chunk
AUDIO_CONTEXT = 24    # latents on both sides of a decoded sound window
AUDIO_DECODE = 800    # latents (20 s) decoded at once
REFERENCE_SEED = 42
# How far back Realita hears in the first try of a part and in its repeats (see StreamPlan). Which words get lost depends on this
# much more than on the noise, so every repeat hears another stretch.
HEARING = ("segment", "anchor", "always", "segment", "always")
WORD_REPEATS = len(HEARING) - 1
MODES = ["Realita speaks the script", "speak in the voice of the audio", "lip-sync to the audio"]
SHAPES = ["exact width x height", "follow the photo"]
MODE_NAMES = {MODES[0]: "Ref2VA", MODES[1]: "RefA2VA", MODES[2]: "RefA2V"}
KV_PLACES = ["auto", "GPU", "system RAM"]
KV_TYPES = ["int8", "bf16"]
ENCODER_PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]


# ---------------------------------------------------------------------------
# script
# ---------------------------------------------------------------------------

def parse_script(text):
    """(global text, [(frames, motion text), ...]) of an official Realita script; the last segment also covers the tail."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"This looks like a Realita script in JSON, but it cannot be read: {error}. For normal use write only the words to say.") from None
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict) or not str(data.get("global_text", "")).strip() or not data.get("segments"):
        raise ValueError('A Realita script in JSON needs "global_text" and at least one entry in "segments". For normal use write only the words to say.')
    segments, previous = [], -1
    scale = rs.FPS / float(data.get("fps") or rs.FPS)
    for index, segment in enumerate(data["segments"]):
        end, motion = segment.get("end_frame"), str(segment.get("motion_text", "")).strip()
        if not isinstance(end, int) or end <= previous or not motion:
            raise ValueError(f"Realita segment {index + 1} needs a motion_text and an end_frame above {previous}.")
        segments.append((int((end - previous) * scale), motion))
        previous = end
    return str(data["global_text"]).strip(), segments


def is_script(text):
    text = text or ""
    return bool(re.match(r'\s*(\[\s*)?\{\s*"', text) or (re.match(r"\s*(\[\s*)?\{", text) and '"segments"' in text))


def segment_chunks(segments):
    """Start chunk of every segment and the chunk count, as the official build_segment_schedule."""
    starts, total = [], 0
    for index, (frames, _) in enumerate(segments):
        tail = rs.TAIL_FRAMES if index == len(segments) - 1 else 0
        starts.append(total)
        total += max(1, (frames - tail) // rs.CHUNK_FRAMES)
    return starts, total


# ---------------------------------------------------------------------------
# picture and sound
# ---------------------------------------------------------------------------

def canvas(width, height, photo=None):
    """Width and height in multiples of 32; with a photo size: the same area in the photo's shape, 9:16 to 16:9."""
    if photo is not None:
        area, ratio = width * height, min(max(photo[0] / photo[1], 9 / 16), 16 / 9)
        best = max(256, round((area * ratio) ** 0.5 / 32) * 32)
        width, height = best, area / best
    return max(256, round(width / 32) * 32), max(256, round(height / 32) * 32)


def prepare_picture(pil, width, height):
    """The official reference picture policy: never enlarged, 32-aligned, black borders only beyond 4:1."""
    pil = pil.convert("RGB")
    w, h = pil.size
    if w > 4 * h:
        h = math.ceil(w / 4)
    elif h > 4 * w:
        w = math.ceil(h / 4)
    if (w, h) != pil.size:
        dw, dh = w - pil.width, h - pil.height
        pil = ImageOps.expand(pil, border=(dw // 2, dh // 2, dw - dw // 2, dh - dh // 2), fill=(0, 0, 0))
    scale = min(1.0, math.sqrt(width * height / (w * h)))
    rh, rw = max(32, round(h * scale / 32) * 32), max(32, round(w * scale / 32) * 32)
    if rw > 4 * rh:
        rh = math.ceil(rw / 128) * 32
    elif rh > 4 * rw:
        rw = math.ceil(rh / 128) * 32
    if pil.size == (rw, rh):
        return pil
    fit = min(rw / w, rh / h)
    size = (min(rw, max(1, round(w * fit))), min(rh, max(1, round(h * fit))))
    canvas = Image.new("RGB", (rw, rh), (0, 0, 0))
    canvas.paste(pil.resize(size, Image.Resampling.LANCZOS), ((rw - size[0]) // 2, (rh - size[1]) // 2))
    return canvas


def to_pil(image):
    return Image.fromarray((image[0, :, :, :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())


def to_image(pil):
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)[None]


def encode_driving_audio(audio_vae, waveform, chunks, progress=None):
    """Clean audio latents of every chunk. A chunk is encoded from the 15 s that end with it, because the model was
    trained on sound whose future it cannot hear."""
    out = [None] * len(chunks)
    groups = {}
    for index, (_, _, a0, a1) in enumerate(chunks):
        if a1 > a0:
            start = max(0, a1 - AUDIO_WINDOW)
            groups.setdefault(a1 - start, []).append((index, start, a0, a1))
    for items in groups.values():
        for at in range(0, len(items), 4):
            mm.throw_exception_if_processing_interrupted()
            part = items[at:at + 4]
            batch = torch.stack([waveform[:, s * HOP:a1 * HOP] for _, s, _, a1 in part])
            latents = audio_vae.encode(batch.movedim(1, -1)).float()
            for row, (index, start, a0, a1) in enumerate(part):
                out[index] = latents[row:row + 1, ..., a0 - start:a1 - start].clone()
    return out


def decode_audio(audio_vae, latent):
    """Decode [1, 32, 2, T] in overlapping windows; returns [2, samples]."""
    total, parts = latent.shape[-1], []
    for a in range(0, total, AUDIO_DECODE):
        mm.throw_exception_if_processing_interrupted()
        b = min(total, a + AUDIO_DECODE)
        l0, l1 = max(0, a - AUDIO_CONTEXT), min(total, b + AUDIO_CONTEXT)
        wave = audio_vae.decode(latent[..., l0:l1]).movedim(-1, 1)[0].float().cpu()
        parts.append(wave[:, (a - l0) * HOP:(b - l0) * HOP])
    return torch.cat(parts, dim=-1)


def voice_clip(waveform, rate):
    """The start of a long recording, cut in the quietest moment: a voice reference stays in memory for the whole video."""
    if waveform.shape[-1] <= VOICE_SECONDS * rate:
        return waveform
    step = rate // 20
    level = waveform[..., :VOICE_SECONDS * rate].float().square().mean(0).reshape(-1, step).mean(1)
    end = (len(level) - 60 + int(level[-60:].argmin()) + 1) * step  # somewhere in the last 3 s
    print(f"{LOG} the voice clip has {waveform.shape[-1] / rate:.1f} s: its first {end / rate:.1f} s are used (3 to 6 s of clean speech are enough)", flush=True)
    return waveform[..., :end]


# ---------------------------------------------------------------------------
# memory plan
# ---------------------------------------------------------------------------

def activation_bytes(rows, prefix_rows, heads, head_dim):
    """Working memory of one pass, from measured peaks: hidden states, the fused MLP and the K/V work buffers."""
    width = heads * head_dim * 2
    return int(rows * width * 8 + (prefix_rows + rows) * width * 3 + 0.4 * GB)


def available_memory(device):
    """What this run can use: free VRAM plus what ComfyUI's own loaded models give back. VRAM held by other programs does not count."""
    if device.type != "cuda":
        return mm.get_total_memory(device)
    held = sum(m.model_loaded_memory() for m in mm.current_loaded_models if m.device == device)
    return min(mm.get_total_memory(device), mm.get_free_memory(device) + held)


def make_room(model, needed, device):
    """Clear the GPU for a run of minutes.

    ComfyUI frees just enough for the weights, so parts of the text encoder stay and the card is full to the last MB.
    Windows then moves GPU memory to shared RAM and every pass takes several times as long. Models that still fit next
    to this run with room to spare stay loaded.
    """
    if device.type != "cuda":
        return
    mine = [m for m in mm.current_loaded_models if m.model is not None and m.model.is_clone(model)]
    held = sum(m.model_loaded_memory() for m in mine)
    mm.free_memory(max(0, needed - held) + 8 * GB, device, keep_loaded=mine)
    mm.soft_empty_cache()


def plan_memory(total, weights, kv, working, place, reserve):
    """Where the K/V history lives and whether the weights stay on the GPU.

    History on the GPU is fastest. When it does not fit next to the weights it goes to pinned RAM (one layer at a time
    is copied ahead of the compute), because moving weights costs more than moving the history. When even the weights
    do not fit, ComfyUI streams them as for any other model.
    """
    budget = total - reserve - working
    if place == "auto":
        place = "GPU" if weights + kv <= budget else "system RAM"
    on_gpu = place == "GPU"
    return on_gpu, weights + (kv if on_gpu else 0) <= budget


# ---------------------------------------------------------------------------
# nodes
# ---------------------------------------------------------------------------

class SERealitaScript:
    @classmethod
    def INPUT_TYPES(cls):
        whisper = folder_paths.get_filename_list("audio_encoders")
        return {"required": {
            "text": ("STRING", {"forceInput": True, "tooltip": "From the prompt box. Realita speaks: the words to say; [raises his hand] before a sentence sets the gesture. "
                                "Lip-sync: optional directions, also at a time: 0:12 raises his hand. A finished Realita JSON script is used as written."}),
            "audio_use": (MODES, {"default": MODES[2], "tooltip": "What the connected audio is for. Without audio Realita speaks the text in a voice of its own."}),
            "language": (script_tools.LANGUAGES, {"default": "auto"}),
            "voice": ("STRING", {"default": "", "tooltip": "Realita speaks: describe the voice, e.g. a warm low-pitched male voice. Empty = it fits the person."}),
            "performance": ("STRING", {"default": "", "tooltip": "How the person performs in the whole video, e.g. speaks like an enthusiastic teacher."}),
            "gestures": (script_tools.GESTURE_LEVELS, {"default": "natural", "tooltip": "natural: face, head and some hand gestures. calm: small face movements only. lively: more hands and body."}),
            "speaking_speed": (list(script_tools.SPEEDS), {"default": "normal", "tooltip": "Realita speaks: how much time every sentence gets."}),
            "gesture_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "tooltip": "Another number gives another order of gestures."}),
            "transcribe": ("BOOLEAN", {"default": True, "label_on": "ON: Whisper writes the words of the recording (best)", "label_off": "OFF: sound only"}),
            "whisper_name": (whisper, {"default": DEFAULT_WHISPER, "tooltip": "Full Whisper large-v3 file. Loaded only for a lip-sync transcript."}),
            "describe": ("BOOLEAN", {"default": True, "label_on": "ON: Qwen3.5 9B describes the photo (best)", "label_off": "OFF: plain template"}),
        }, "optional": {
            "references": ("SECOURSES_REF_PACK", {"tooltip": "The gallery of the prompt box (folder batches pair name.txt with name.png and name.wav)."}),
            "picture": ("IMAGE",), "audio": ("AUDIO",),
            "describe_clip": ("CLIP", {"lazy": True, "tooltip": "Qwen3.5 9B (Load CLIP, type minimax). Loaded only when the photo is described."}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE", "AUDIO", MODES)
    RETURN_NAMES = ("script", "picture", "audio", "audio_use")
    FUNCTION = "write"
    CATEGORY = "SECourses/Realita"
    DESCRIPTION = "Writes the official SenseNova Realita script from plain words or from a recording, with a gesture for every few seconds. Copy the result to the prompt box to edit it."

    @classmethod
    def VALIDATE_INPUTS(cls, whisper_name):
        return True  # a missing Whisper file matters only for a lip-sync transcript, which names the file it needs

    def check_lazy_status(self, text, describe=True, **inputs):
        # an unconnected describe_clip is absent; a connected one that is not loaded yet is None
        return ["describe_clip"] if describe and not is_script(text) and "describe_clip" in inputs and inputs["describe_clip"] is None else []

    def write(self, text, audio_use, language="auto", voice="", performance="", gestures="natural", speaking_speed="normal", gesture_seed=0, transcribe=True,
              whisper_name=DEFAULT_WHISPER, describe=True, references=None, picture=None, audio=None, describe_clip=None):
        references = references if isinstance(references, dict) else {}
        for entry in [references.get("init_audio")] + list(references.get("audios") or [])[:1]:
            if entry:
                audio = _load_audio_file(_entry_path(entry))
                break
        for entry in [references.get("init_image")] + list(references.get("images") or [])[:1]:
            if entry:
                picture = _load_image_file(_entry_path(entry))
                break
        if picture is None:
            raise ValueError("Realita animates one photo: add it in PHOTO (or to the gallery of the prompt box).")
        mode = MODE_NAMES[audio_use] if audio is not None else "Ref2VA"
        text = (text or "").strip()
        if is_script(text):
            parse_script(text)
            return {"ui": {"text": [text]}, "result": (text, picture[:1], audio, audio_use)}

        if mode == "RefA2V":
            speech = mono_16k(audio)
            seconds = len(speech) / 16000
            words = []
            if transcribe:
                words, language = script_tools.transcribe(script_tools.whisper_path(whisper_name), speech, language)
                print(f"{LOG} transcript ({language}): {''.join(w[2] for w in words).strip()[:300]}", flush=True)
            general, timed = script_tools.timed_directions(text)
            segments = []
            for chunks, said, (start, end) in script_tools.audio_segments(words, seconds, [at for at, _ in timed]):
                segments.append((chunks, said, ", then ".join(cue for at, cue in timed if start <= at < end) or None))
            direction = " ".join(p for p in (performance.strip(), general) if p)
        else:
            language = script_tools.detect_language(text) if language == "auto" else language
            segments = script_tools.speech_segments(text, language, speaking_speed)
            direction = performance
        desc = None
        if describe and describe_clip is not None:
            desc = script_tools.describe_photo(describe_clip, picture)
        script = script_tools.build_script(mode, segments, desc, "English" if language == "auto" else language, voice, direction, gestures, gesture_seed)
        if mode == "RefA2V" and not transcribe:  # the words are unknown: let the sound alone drive the mouth
            for segment in script["segments"]:
                segment["motion_text"] = segment["motion_text"].replace(f"<Subject 1> stays silent", "<Subject 1> (S1) speaks in the voice of <Audio 1>, then waits")
        text = json.dumps(script, indent=1, ensure_ascii=False)
        return {"ui": {"text": [text]}, "result": (text, picture[:1], audio, audio_use)}


class SERealitaEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "MiniMax H3 text encoder (Qwen3-VL 32B, Load CLIP type minimax)."}),
            "script": ("STRING", {"forceInput": True, "tooltip": "Official Realita JSON script: global_text + segments (from Realita Script, or written by hand)."}),
            "picture": ("IMAGE", {"tooltip": "The one reference picture: the person, clothes and place."}),
            "width": ("INT", {"default": 1344, "min": 256, "max": 2048, "step": 32}),
            "height": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
            "audio_use": (MODES, {"default": MODES[2], "tooltip": "How the connected audio is used. Without audio Realita always speaks the script in a voice of its own."}),
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "The recording to lip-sync, or a short clip of the voice that speaks the script."}),
            "shape": (SHAPES, {"default": SHAPES[0], "tooltip": "exact: the video is width x height; when the photo has another shape, Realita shows more or less of the scene. "
                               "follow the photo: the same number of pixels in the shape of the photo (between 9:16 and 16:9), so it looks like your photo."}),
        }}

    RETURN_TYPES = ("REALITA_COND",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "SECourses/Realita"
    DESCRIPTION = "Encodes the script and the reference picture for SenseNova Realita."

    def encode(self, clip, script, picture, width, height, audio_use=MODES[2], audio=None, shape=SHAPES[0]):
        global_text, segments = parse_script(script)
        photo = to_pil(picture)
        width, height = canvas(width, height, photo.size if shape == SHAPES[1] else None)
        mode = MODE_NAMES[audio_use] if audio is not None else "Ref2VA"
        pil = prepare_picture(photo, width, height)
        items = [{"type": "image", "data": to_image(pil)}] + ([{"type": "audio"}] if mode == "RefA2VA" else [])

        def encode(tokens):
            cond = clip.encode_from_tokens_scheduled(tokens)
            return cond[0][0], {"minimax_token_tags": cond[0][1].get("minimax_token_tags")}

        texts = {}
        for _, motion in segments:
            if motion not in texts:
                mm.throw_exception_if_processing_interrupted()
                texts[motion] = encode(clip.tokenize(motion))
        return ({"mode": mode, "width": width, "height": height, "picture": to_image(pil), "audio": audio if mode != "Ref2VA" else None,
                 "global": encode(clip.tokenize(global_text, minimax_ref_items=items)), "segments": segments,
                 "prompts": [texts[motion] for _, motion in segments], "script": script},)


class SERealitaSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "SenseNova Realita V1 (diffusion_models). LoRA loaders work with it."}),
            "conditioning": ("REALITA_COND", {"tooltip": "From Realita Encode."}),
            "video_vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
            "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "4 is what Realita was distilled for."}),
            "history": (KV_PLACES, {"default": "auto", "tooltip": "Where the memory of the finished chunks is kept. auto: on the GPU when it fits next to "
                                    "the model, otherwise in system RAM. The video is the same."}),
            "history_type": (KV_TYPES, {"default": "int8", "tooltip": "int8: half the memory of bf16."}),
            "live_preview": (["latent", "off"], {"default": "latent"}),
            "crf": ("INT", {"default": 17, "min": 0, "max": 51}),
            "encoding_preset": (ENCODER_PRESETS, {"default": "fast"}),
            "filename_prefix": ("STRING", {"default": "video/Realita/Realita"}),
        }, "optional": {
            "check_words": ("BOOLEAN", {"default": True, "label_on": "ON: a part that lost words is made again (best)", "label_off": "OFF: every part is made once",
                                        "tooltip": "When Realita speaks: Whisper listens to every finished part. If words are missing or repeated, the part is made again, up to four times."}),
            "whisper_name": (folder_paths.get_filename_list("audio_encoders"), {"default": DEFAULT_WHISPER, "tooltip": "Full Whisper large-v3 file for the word check."}),
        }, "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"}}

    @classmethod
    def VALIDATE_INPUTS(cls, whisper_name=None):
        return True  # without the file the video is made without the word check

    RETURN_TYPES = ("VIDEO", "STRING", "AUDIO")
    RETURN_NAMES = ("video", "report", "audio")
    FUNCTION = "sample"
    OUTPUT_NODE = True
    CATEGORY = "SECourses/Realita"
    DESCRIPTION = ("SenseNova Realita: a picture + a script (+ a voice or a whole recording) to a talking 24 fps video of any length, written in "
                   "17-frame chunks with 4 steps each. Saves an MP4 with sound.")

    @torch.inference_mode()
    def sample(self, model, conditioning, video_vae, audio_vae, seed, steps=4, history="auto", history_type="int8", live_preview="latent", crf=17,
               encoding_preset="fast", filename_prefix="video/Realita/Realita", check_words=True, whisper_name=DEFAULT_WHISPER, unique_id=None, prompt=None):
        if rs.h3 is None or not isinstance(getattr(model.model, "diffusion_model", None), rs.h3.MiniMaxH3Model):
            raise ValueError("Realita: connect the SenseNova Realita model (a MiniMax H3 model) to model.")
        started = time.perf_counter()
        device = model.load_device
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        cond, mode = conditioning, conditioning["mode"]
        width, height = cond["width"], cond["height"]
        lat_h, lat_w = height // 16, width // 16

        # ---- length
        starts, chunk_count = segment_chunks(cond["segments"])
        waveform = None if cond["audio"] is None else normalize_waveform(cond["audio"], SAMPLE_RATE)
        saved_frames = None
        if mode == "RefA2V":
            seconds = waveform.shape[-1] / SAMPLE_RATE
            heard = (rs.align_frames(math.ceil(seconds * rs.FPS)) - rs.TAIL_FRAMES) // rs.CHUNK_FRAMES
            if heard < chunk_count or len(starts) == 1:
                chunk_count = heard
            saved_frames = min(chunk_count * rs.CHUNK_FRAMES + rs.TAIL_FRAMES, math.ceil(seconds * rs.FPS))
        frames = chunk_count * rs.CHUNK_FRAMES + rs.TAIL_FRAMES
        saved_frames = saved_frames or frames
        starts = [s for s in starts if s < chunk_count]
        plan = rs.StreamPlan(rs.video_latents(frames), lat_h, lat_w, rs.audio_latents(frames), starts, "always" if mode == "RefA2V" else HEARING[0])
        audio_t = plan.chunks[-1][3]
        print(f"{LOG} {mode}: {saved_frames} frames ({saved_frames / rs.FPS:.1f} s) at {width}x{height}, {len(plan)} chunks, {len(starts)} motion prompts", flush=True)

        # ---- references
        t0 = time.perf_counter()
        driving = voice = None
        if mode == "RefA2V":
            driving = encode_driving_audio(audio_vae, fit_waveform(waveform, audio_t * HOP), plan.chunks)
        elif mode == "RefA2VA":
            waveform = voice_clip(waveform, SAMPLE_RATE)
            voice = audio_vae.encode(waveform[None].movedim(1, -1)).float()
        picture = video_vae.encode(cond["picture"]).float()
        encode_seconds = time.perf_counter() - t0

        # ---- memory plan
        dm = model.model.diffusion_model
        attn, layers = dm.blocks[0].attn, len(dm.blocks)
        prompts = cond["prompts"][:len(starts)]
        fixed = cond["global"][0].shape[1] + picture.shape[3] * picture.shape[4] // 4 + (0 if voice is None else 2 * voice.shape[-1])
        rows = rs.slab_rows(plan, fixed, max(p[0].shape[1] for p in prompts))
        kv = rs.slab_bytes(rows, layers, attn.heads, attn.head_dim, history_type)
        chunk_rows = max(sum(plan.rows(c)) for c in range(len(plan)))
        working = activation_bytes(chunk_rows, rows, attn.heads, attn.head_dim)
        weights = model.model_size()
        make_room(model, weights + working, device)  # first, so that the plan sees what is really free
        total = available_memory(device)
        on_gpu, resident = plan_memory(total, weights, kv, working, history, mm.minimum_inference_memory() if cuda else 0)
        if resident and model.is_dynamic():
            model = model.clone(disable_dynamic=True)  # keeps the weights on the GPU between the passes
        staging = 0 if on_gpu else 2 * kv // layers
        extra = working + (kv if on_gpu else staging)
        mm.load_models_gpu([model], memory_required=extra)
        print(f"{LOG} weights {weights / GB:.1f} GB ({'stay on the GPU' if resident else 'streamed by ComfyUI'}), history {kv / GB:.1f} GB "
              f"{history_type} ({'GPU' if on_gpu else 'system RAM'}), working memory {working / GB:.1f} GB, {total / GB:.1f} GB available, "
              f"{mm.get_free_memory(device) / GB:.1f} GB free after loading", flush=True)

        # ---- output
        out_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), width, height)
        os.makedirs(out_folder, exist_ok=True)
        base = os.path.join(out_folder, f"{filename}_{counter:05}_")
        output, silent, wav = base + ".mp4", base + ".video_only.mp4", base + ".audio.wav"

        progress = comfy.utils.ProgressBar(len(plan), node_id=unique_id)
        panels = preview_ids(prompt, unique_id)
        run = rs.RealitaRun(model, plan, lat_h, lat_w, history_type, not on_gpu)
        tape, sound = rs.LatentTape(), []
        writer = checker = last_frame = None
        words = [realita_words.spoken_words(motion) for _, motion in cond["segments"][:len(starts)]]
        checked = {"parts": 0, "made_again": 0, "lost": {}, "added": {}, "shortened": 0, "seconds": 0.0}
        try:
            # ---- all chunks
            generator = torch.Generator("cpu")
            noise = lambda shape: torch.randn(tuple(shape), generator=generator).to(device)  # noqa: E731 - CPU noise: the same video on every GPU
            generator.manual_seed(seed)
            t0 = time.perf_counter()
            run.start(cond["global"], prompts, picture.to(device), None if voice is None else voice.to(device), noise(picture.shape))
            if check_words and driving is None and any(said for said, _ in words):
                path = folder_paths.get_full_path("audio_encoders", whisper_name)
                if path is None:
                    print(f"{LOG} no word check: {whisper_name} is not in models/audio_encoders", flush=True)
                else:
                    checker = realita_words.WordCheck(path, device)

            def make_part(first, stop):
                """The latents of the chunks of one motion prompt. The last chunk is not in the history yet."""
                made = []
                for chunk in range(first, stop):
                    clean = None if driving is None or driving[chunk] is None else driving[chunk].to(device)
                    video, audio = rs.sample_chunk(run, chunk, clean, steps, noise)
                    if chunk + 1 < stop:
                        run.commit(chunk, video, audio)
                    if os.environ.get("REALITA_DEBUG"):
                        print(f"{LOG} chunk {chunk}: pool {torch.cuda.memory_reserved(device) / GB:.1f} GB, used {torch.cuda.memory_allocated(device) / GB:.1f} GB, free {torch.cuda.mem_get_info(device)[0] / GB:.1f} GB, trims {run.trims}", flush=True)
                    made.append((video.cpu(), audio.cpu()))
                    preview = latent_preview_image(video) if live_preview != "off" else None
                    if preview is not None and panels:
                        send_panel_preview(panels, preview)
                        preview = None
                    progress.update_absolute(chunk + 1, preview=preview)
                return made

            for part, first in enumerate(starts):
                stop = starts[part + 1] if part + 1 < len(starts) else len(plan)
                said, language = words[part]
                if checker is None or not said:
                    made = make_part(first, stop)
                else:
                    state, tries = run.snapshot(part), []
                    while True:
                        plan.sound_from = HEARING[len(tries)]
                        made = make_part(first, stop)
                        t1, lost, added, open_end, last_frame = time.perf_counter(), [], "", False, None
                        try:
                            before = sound[-1:]  # the decoder needs some sound before the part
                            wave = decode_audio(audio_vae, torch.cat(before + [audio for _, audio in made], dim=-1))[:, sum(a.shape[-1] for a in before) * HOP:]
                            speech = mono_16k({"waveform": wave[None], "sample_rate": SAMPLE_RATE})
                            lost, added, end = checker.listen(speech, said, language)
                            if end and not lost and stop < len(plan):
                                keep = realita_words.quiet_border(speech, end, rs.CHUNK_FRAMES / rs.FPS, stop - first)
                                open_end = keep == 0
                                if 0 < keep < stop - first:  # every word is there: the part ends in the pause, before the voice begins again
                                    print(f"{LOG} part {part + 1}: ends {(stop - first - keep) * rs.CHUNK_FRAMES / rs.FPS:.1f} s earlier, before the voice begins again{added and ': ' + added}", flush=True)
                                    made = made[:keep]
                                if keep:
                                    added = ""
                            elif end and stop == len(plan):  # the video ends shortly after its last word, before the mouth opens again
                                kept = realita_words.closing(speech, end)
                                last_frame = first * rs.CHUNK_FRAMES + round(kept * rs.FPS)
                                if kept < len(speech) / 16000:
                                    added = ""
                        except mm.InterruptProcessingException:
                            raise
                        except Exception as error:  # the video is worth more than its check
                            print(f"{LOG} the word check stopped, the video goes on without it: {type(error).__name__}: {error}", flush=True)
                            checker = None
                        mm.load_models_gpu([model], memory_required=working)  # what had to make room comes back
                        checked["seconds"] += time.perf_counter() - t1
                        done = not (lost or added or open_end) or len(tries) == WORD_REPEATS
                        tries.append((lost, added, made, generator.get_state(), sum(len(word) for word in lost) + len(added) + 3 * open_end, plan.sound_from, last_frame))
                        if lost or added or open_end:
                            faults = "; ".join(filter(None, (lost and f"not heard: {', '.join(lost)}", added and f"said too much: {added}", open_end and "no pause at the end")))
                            print(f"{LOG} part {part + 1}: {faults}{'' if done else ' - made again'}", flush=True)
                        if done:
                            break
                        run.restore(state)
                    lost, added, best, after, _, plan.sound_from, last_frame = min(tries, key=lambda t: t[4])
                    cut = stop - first - len(best)
                    if cut:
                        plan.shorten(part, cut)
                        starts[part + 1:] = [s - cut for s in starts[part + 1:]]
                        stop -= cut
                        progress.total -= cut
                        checked["shortened"] += cut
                    if cut or best is not made:
                        made = best
                        generator.set_state(after)  # the video goes on as if the other tries had not happened
                        run.restore(state)
                        for chunk in range(first, stop - 1):
                            run.commit(chunk, *(t.to(device) for t in made[chunk - first]))
                    checked["parts"] += 1
                    checked["made_again"] += len(tries) - 1
                    if lost:
                        checked["lost"][part + 1] = lost
                    if added:
                        checked["added"][part + 1] = added
                if stop < len(plan):
                    run.commit(stop - 1, *(t.to(device) for t in made[-1]))
                if driving is None:
                    plan.sound_from = HEARING[0]
                for video, audio in made:
                    tape.push(video)
                    if driving is None:
                        sound.append(audio)
            saved_frames = min(saved_frames - checked["shortened"] * rs.CHUNK_FRAMES, last_frame or saved_frames)
            if cuda:
                torch.cuda.synchronize(device)
            sample_seconds = time.perf_counter() - t0
            sample_peak = torch.cuda.max_memory_allocated(device) / GB if cuda else None
            if checker is not None:
                print(f"{LOG} word check: {checked['parts']} parts, {checked['made_again']} made again, {len(checked['lost'])} still with missing words, {len(checked['added'])} with repeated words, {checked['seconds']:.1f} s", flush=True)
                checker.close()
            run.close()
            mm.soft_empty_cache()

            # ---- decode and save
            t0 = time.perf_counter()
            if driving is None:
                waveform = decode_audio(audio_vae, torch.cat(sound, dim=-1))
            writer = FFmpegWriter(silent, width, height, rs.FPS, crf, encoding_preset, frame_limit=saved_frames)
            rs.StreamVideoDecoder(video_vae, plan.chunks[-1][1], writer).push(tape, final=True)
            writer.close()
            waveform = fit_waveform(waveform, round(saved_frames / rs.FPS * SAMPLE_RATE))
            write_wav(wav, waveform, SAMPLE_RATE)
            mux_audio(silent, wav, output, saved_frames / rs.FPS, frames=saved_frames)
            decode_seconds = time.perf_counter() - t0
        except BaseException:
            if writer is not None:
                writer.abort()
            raise
        finally:
            run.close()
            checker = None
            for path in (silent, wav):
                if os.path.exists(path):
                    os.remove(path)

        report = {"mode": mode, "size": [width, height], "frames": saved_frames, "seconds": round(saved_frames / rs.FPS, 2), "chunks": len(plan),
                  "motion_prompts": len(starts), "steps": steps, "seed": seed,
                  "weights": "on the GPU" if resident else "streamed", "weights_gb": round(weights / GB, 2),
                  "history": "GPU" if on_gpu else "system RAM", "history_type": history_type, "history_gb": round(kv / GB, 2), "history_rows": rows,
                  "encode_seconds": round(encode_seconds, 2), "sample_seconds": round(sample_seconds, 2),
                  "pass_seconds": {k: round(v, 2) for k, v in run.seconds.items()}, "decode_seconds": round(decode_seconds, 2),
                  "pool_trims": run.trims, "word_check": None if checked["parts"] == 0 else {**checked, "seconds": round(checked["seconds"], 2)},
                  "total_seconds": round(time.perf_counter() - started, 2),
                  "sample_peak_vram_gb": None if sample_peak is None else round(sample_peak, 2),
                  "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / GB, 2) if cuda else None, "path": output}
        text = json.dumps(report, indent=2)
        with open(base + ".json", "w", encoding="utf-8") as handle:
            handle.write(json.dumps({**report, "script": json.loads(cond["script"])}, indent=1, ensure_ascii=False))
        print(f"{LOG} done in {report['total_seconds']:.1f} s (chunks {report['sample_seconds']:.1f} s, decode {report['decode_seconds']:.1f} s, "
              f"peak {report['peak_vram_gb']} GB) -> {output}", flush=True)
        ui = {} if panels else {"text": [text], "images": [{"filename": os.path.basename(output), "subfolder": subfolder, "type": "output"}], "animated": (True,)}
        return {"ui": ui, "result": (InputImpl.VideoFromFile(output), text, {"waveform": waveform[None], "sample_rate": SAMPLE_RATE})}


def latent_preview_image(video):
    """The newest latent frame as a small RGB picture."""
    fmt = comfy.latent_formats.MiniMaxH3Video()
    frame = video[0, :, -1].float()
    rgb = torch.einsum("chw,cr->hwr", frame, torch.tensor(fmt.latent_rgb_factors, device=frame.device)) + torch.tensor(fmt.latent_rgb_factors_bias, device=frame.device)
    pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu().numpy()
    return "JPEG", Image.fromarray(pixels), 512


NODE_CLASS_MAPPINGS = {"SERealitaScript": SERealitaScript, "SERealitaEncode": SERealitaEncode, "SERealitaSampler": SERealitaSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"SERealitaScript": "Realita Script (Words or Recording + Photo)", "SERealitaEncode": "Realita Encode (Script + Picture)", "SERealitaSampler": "Realita Sampler (Any Length)"}

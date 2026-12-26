"""MiniMax H3 through the Tela engine: the node behind the "Use Tela H3 engine" switch of the MiniMax H3 presets.

The presets keep their ComfyUI branch unchanged; a ComfySwitchNode (lazy, it runs only the selected branch) chooses between
that branch's output and this node's. With the switch on, ComfyUI loads no H3 model: this node prepares the same inputs the
ComfyUI branch uses (the reference gallery pack is replayed with the gallery's own helpers, so pictures, videos, audio and
'@' prompt tokens line up the same way), renders them on a warm `tela serve` (tela_runtime.py) and returns the MP4 as VIDEO
(or the PNG as IMAGE). Spark is Tela's sparse attention (faster); off renders dense.
Docs: docs/tela_h3.md. Tests: tests/test_tela_h3.py."""

import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

from . import tela_runtime as rt

FPS = 24
# Tela's MP4 is an intermediate: the presets slice it and save it again, so it is encoded near-lossless (Tela's own
# default is CRF 16), like the guide videos this node hands to Tela
TELA_MP4_CRF = 10
TURBO_4STEP_KNOTS = "1.0,0.947368,0.857143,0.666667,0.0"   # simple scheduler, 4 steps, shift 6 (lip-sync turbo presets)
REF2VA_4STEP_KNOTS = "1,0.972973,0.923077,0.8,0.0"         # simple scheduler, 4 steps, shift 12 (Ref2VA turbo)
DEFAULT_CHECKPOINT = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
DEFAULT_REF2VA_CHECKPOINT = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
DEFAULT_SPEED_LORA = "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors"
DEFAULT_REF2VA_SPEED_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
NONE = "None"
REF_PACK_TYPE = "SECOURSES_REF_PACK"
OPTIONAL_IMAGE_TYPE = "SECOURSES_OPTIONAL_IMAGE"
REFMOD_LABELS = {"image": "Picture", "video": "Video", "audio": "Audio"}
MAX_IMAGES, MAX_VIDEOS, MAX_AUDIOS = 9, 3, 3
# Tela's flow-matching samplers; the multistep ones (res_multistep, dpmpp_*, er_sde) window only with window_blend pin
SAMPLERS = ["euler", "lcm", "piflow", "res_2s", "res_multistep", "euler_ancestral", "er_sde", "dpmpp_2m", "dpmpp_2m_sde",
            "dpmpp_3m_sde"]
# samplers that carry a step history: Tela renders their windows only pinned (window_blend pin)
HISTORY_SAMPLERS = {"res_multistep", "er_sde", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde"}
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm")
VRAM_CHOICES = ["auto (like ComfyUI)", "tela auto", "6gb", "8gb", "10gb", "12gb", "16gb", "20gb", "24gb", "32gb", "48gb"]


def vram_budget_arg(choice):
    """Tela's --vram-budget for a choice: 'auto (like ComfyUI)' follows ComfyUI's launch headroom on the free VRAM
    measured now (after ComfyUI unloaded its models), with a 0.5 GB margin for Tela's own context."""
    if choice and not str(choice).startswith("auto"):
        return "auto" if choice == "tela auto" else str(choice)
    try:
        import torch
        import comfy.model_management as mm
        from comfy.cli_args import args as comfy_args
        device = mm.get_torch_device()
        free, _total = torch.cuda.mem_get_info(device)
        headroom = float(getattr(comfy_args, "vram_headroom", 0) or 0) * 1024 ** 3
        budget = int((free - headroom - 0.5 * 1024 ** 3) / 1024 ** 2)
        return f"{max(budget, 4096)}mb"
    except Exception as exc:  # noqa: BLE001 - CPU-only test runs and older ComfyUI
        rt.log(f"VRAM measurement unavailable ({exc}); Tela plans by itself")
        return "auto"
# Genjutsu (FoleyExtension genjutsu_nodes.METHODS / BACKGROUNDS): the methods Tela reproduces and their task LoRAs
GENJUTSU_TELA_METHODS = ("original Genjutsu", "Genjutsu + task LoRA", "face swap LoRA")
GENJUTSU_BACKGROUNDS = ("video (character replacement)", "image (motion transfer)")
CHARACTER_LORA = "minimax_h3_character_swap_v1.1_ref2va_fro.safetensors"
MOTION_LORA = "minimax_h3_motion_transfer_v1.0_ref2va.safetensors"
TRAINING_ADAPTER = "minimax_h3_ref2va_training_adapter_v2.safetensors"
FACE_SWAP_LORA = "SS_FaceSwap_MiniMax_H3_REF2VA.safetensors"


# ------------------------------------------------------------------------------------------------ small helpers
def grid_frames(frames):
    """Tela and the H3 model sample 17k+5 frames (at least 5); 1 is a still image."""
    frames = int(frames)
    if frames <= 1:
        return 1
    frames = max(5, frames)
    return frames + (5 - frames % 17) % 17


def audio_seconds(audio):
    if not audio or audio.get("waveform") is None:
        return 0.0
    return float(audio["waveform"].shape[-1]) / float(audio["sample_rate"])


def write_wav(audio, path):
    """AUDIO ({'waveform': [B, C, N] float, 'sample_rate'}) as a 32-bit float WAV of its first batch item."""
    wave = audio["waveform"]
    wave = wave[0] if wave.dim() == 3 else wave
    wave = wave.detach().float().cpu().numpy()  # [C, N]
    rate = int(audio["sample_rate"])
    channels = wave.shape[0]
    data = np.ascontiguousarray(wave.T, dtype="<f4").tobytes()
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 3, channels, rate, rate * channels * 4, channels * 4, 32)
    header += b"data" + struct.pack("<I", len(data))
    with open(path, "wb") as handle:
        handle.write(header + data)
    return path


def write_png(image, path, index=0):
    from PIL import Image
    array = np.clip(image[index].detach().float().cpu().numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(array[..., :3]).save(path, compress_level=1)
    return path


KEYFRAME_FITS = ["comfyui", "swarmui", "tela"]


def fit_keyframe(image, width, height, crop):
    """A first or last frame fitted to the canvas like the native nodes do it: ComfyUI's MiniMaxH3ImageToVideo stretches the
    first frame ("disabled") and cover-crops the last ("center"); SwarmUI's keyframes node stretches both. Lanczos, as theirs."""
    import comfy.utils
    if image is None or (image.shape[2] == width and image.shape[1] == height):
        return image
    samples = image[:1, ..., :3].movedim(-1, 1)
    return comfy.utils.common_upscale(samples, width, height, "lanczos", crop).movedim(1, -1)


def video_path(video, folder):
    """A file path for a VIDEO input: its own file when it has one, else a saved copy."""
    try:
        source = video.get_stream_source()
        if isinstance(source, str) and os.path.isfile(source):
            return source
    except Exception:  # noqa: BLE001 - other VIDEO implementations
        pass
    path = os.path.join(folder, "guide.mp4")
    video.save_to(path)
    return path


def lora_args(speed_lora, speed_strength, lora_mode, stack, extra, files=None):
    """Tela --lora values: the speed LoRA first, then a LORA_STACK ((name, model_strength, clip_strength), ...), then
    `extra` lines. Each LoRA is named by its file name (linked into the model folder through `files`, {name: path})."""
    args, report = ["--lora", "none"], []
    files = {} if files is None else files

    def add(name, strength, mode):
        if not name or name == NONE or float(strength) == 0.0:
            return
        path = rt.find_model("loras", name)
        if path is None:
            raise FileNotFoundError(f"LoRA not found in the ComfyUI loras folders: {name}")
        base = os.path.basename(path)
        files[base] = path
        spec = f"{base}:{float(strength):g}" + ("" if mode in ("", "auto") else f":{mode}")
        args.extend(["--lora", spec])
        report.append(f"{base} {float(strength):g}" + ("" if mode in ("", "auto") else f" {mode}"))

    add(speed_lora, speed_strength, lora_mode)
    for row in stack or []:
        if isinstance(row, (list, tuple)) and row:
            add(row[0], row[1] if len(row) > 1 else 1.0, "auto")
    for line in (extra or "").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, _, rest = line.partition(":")
            strength, _, mode = rest.partition(":")
            add(name.strip(), float(strength or 1.0), mode.strip() or "auto")
    return args, report


def gallery():
    """FoleyExtension's reference gallery module (loaded by ComfyUI), whose helpers prepare the pack for the native branch."""
    for module in list(sys.modules.values()):
        path = (getattr(module, "__file__", None) or "").replace("\\", "/")
        if path.endswith("FoleyExtension/reference_gallery_nodes.py"):
            return module
    raise RuntimeError("The Tela switch with a reference gallery needs the SECourses FoleyExtension nodes "
                       "(installed by the ComfyUI installer).")


def _refmod_nodes():
    """FoleyExtension's RefMod module (loaded by ComfyUI/SwarmUI), for shared root, selection and metadata parsing."""
    for module in list(sys.modules.values()):
        path = (getattr(module, "__file__", None) or "").replace("\\", "/")
        if path.endswith("FoleyExtension/refmod_nodes.py"):
            return module
    return None


def _parse_refmods(selection):
    rm = _refmod_nodes()
    if rm is not None:
        return rm.parse_selection(selection)
    if not selection or not str(selection).strip():
        return []
    rows = selection if isinstance(selection, list) else (
        json.loads(selection) if str(selection).lstrip().startswith("[")
        else [s.strip() for s in str(selection).splitlines() if s.strip()])
    active = []
    for slot, row in enumerate(rows, 1):
        row = {"file": row} if isinstance(row, str) else row
        if not isinstance(row, dict) or not row.get("enabled", True) or not row.get("file"):
            continue
        weight = float(row.get("strength", 1))
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError(f"RefMod row {slot}: strength must be between 0 and 1.")
        if weight == 0:
            continue
        name = str(row["file"]).strip().replace("\\", "/")
        if not name.lower().endswith(".safetensors"):
            name += ".safetensors"
        comp = str(row.get("components", "all")).lower()
        if comp not in ("all", "visual", "audio"):
            raise ValueError(f"RefMod row {slot}: components must be all, visual, or audio.")
        active.append({**row, "file": name, "strength": weight, "components": comp, "slot": row.get("slot", slot)})
    return active


def _resolve_refmod(name):
    rm = _refmod_nodes()
    if rm is not None:
        return str(rm.resolve_refmod(name))
    path = rt.find_model("refmods", name)
    if path is None:
        raise FileNotFoundError(f"RefMod '{name}' was not found. Put it in models/refmods and refresh the library.")
    return path


def prepare_refmods(selection, prompt, counts, work, files):
    """Turn RefMod rows into Tela --refmod specs, :prompt preview refs (0 ms VAE encode, so Qwen3-VL sees <Picture N>
    for embedded previews like ComfyUI's RefModClip) and rewritten @refmodN prompt tokens."""
    rows = _parse_refmods(selection)
    if not rows:
        return prompt, [], []
    from pathlib import Path
    from safetensors import safe_open
    from safetensors.torch import save_file

    rm = _refmod_nodes()
    counts = {"image": int(counts.get("image", 0)), "video": int(counts.get("video", 0)), "audio": int(counts.get("audio", 0))}
    specs, prompt_refs, slot_labels = [], [], {}
    for idx, row in enumerate(rows):
        path = _resolve_refmod(row["file"])
        with safe_open(path, framework="pt", device="cpu") as sf:
            hdr = sf.metadata() or {}
            if rm is not None:
                meta, members = rm.read_metadata(Path(path), hdr)
            else:
                raw = hdr.get("refmod_meta") or hdr.get("audio_refmod_meta")
                if not raw:
                    sidecar = os.path.splitext(path)[0] + ".json"
                    raw = open(sidecar, encoding="utf-8").read() if os.path.isfile(sidecar) else None
                meta = json.loads(raw) if raw else None
                if not isinstance(meta, dict):
                    raise ValueError(f"'{os.path.basename(path)}' has no RefMod metadata.")
                members = meta.get("members") if meta.get("kind") == "bundle" else [meta]
            bundle = meta.get("kind") == "bundle"
            comp = row["components"]
            kept = [(i, m) for i, m in enumerate(members)
                    if comp == "all" or (comp == "audio") == (m["kind"] == "audio")]
            if not kept:
                continue
            source = path
            if len(kept) < len(members):
                # Tela's --refmod takes no visual/audio filter, so write a filtered v5 bundle into work for this run.
                tensors, kept_meta = {}, []
                for new_i, (orig_i, member) in enumerate(kept):
                    tensors[f"ref_{new_i}"] = sf.get_tensor(f"ref_{orig_i}" if bundle else "latent")
                    kept_meta.append(member)
                source = os.path.join(work, f"{os.path.basename(work)}_rm{idx}.safetensors")
                save_file(tensors, source, metadata={"refmod_meta": json.dumps({
                    "_format_version": 5, "kind": "bundle", "name": meta.get("name", os.path.basename(path)),
                    "members": kept_meta})})
                flat = os.path.basename(source)
            else:
                # tela serve accepts only bare model identifiers (no path separators) for refmod over HTTP
                flat = re.sub(r"[^A-Za-z0-9._-]+", "_", row["file"])
                if flat in files and os.path.abspath(files[flat]) != os.path.abspath(source):
                    flat = f"rm{idx}_{flat}"
            files[flat] = source
            strength = float(row["strength"])
            specs.append(flat if strength >= 1.0 else f"{flat}:{strength:g}")
            keys = set(sf.keys())
            for orig_i, member in kept:
                kind = member["kind"]
                preview_key = f"ref_{orig_i}_enc_0" if bundle else "enc_0"
                if kind != "audio" and preview_key in keys:
                    preview = os.path.join(work, f"refmod_{idx}_{orig_i}.jpg")
                    with open(preview, "wb") as out_f:
                        out_f.write(sf.get_tensor(preview_key).numpy().tobytes())
                    counts["image"] += 1
                    prompt_refs.append(preview + ":prompt")
                    label = f"<Picture {counts['image']}>"
                else:
                    counts[kind] += 1
                    label = f"<{REFMOD_LABELS[kind]} {counts[kind]}>"
                slot_labels.setdefault(row["slot"], []).append(label)

    def replace(match):
        slot = int(match.group(1))
        if slot not in slot_labels:
            raise ValueError(f"@refmod{slot} has no enabled reference. Enable that row or remove its prompt token.")
        return " and ".join(slot_labels[slot])

    return re.sub(r"(?<![\w@])@refmod\s*(\d+)(?!\w)", replace, prompt or "", flags=re.I), specs, prompt_refs


def ffmpeg():
    return os.environ.get("FFMPEG") or "ffmpeg"


def encode_video(frames_tensor, fps, path, audio_source=None, audio_start=0.0, audio_seconds_=None):
    """Frames [T, H, W, 3] in 0..1 as a high-quality H.264 MP4, with an optional soundtrack window from a file."""
    t, h, w = int(frames_tensor.shape[0]), int(frames_tensor.shape[1]), int(frames_tensor.shape[2])
    cmd = [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if audio_source:
        cmd += ["-ss", f"{audio_start:.3f}", "-i", audio_source]
    cmd += ["-map", "0:v"] + (["-map", "1:a?", "-c:a", "aac", "-b:a", "256k"] if audio_source else [])
    if audio_source and audio_seconds_:
        cmd += ["-t", f"{audio_seconds_:.3f}"]
    # yuv420p needs even sides: an odd guide (Genjutsu sizes it by pixel area) gets one edge pixel repeated
    cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:color=black,format=yuv420p",
            "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        for i in range(t):
            proc.stdin.write(np.clip(frames_tensor[i].detach().float().cpu().numpy() * 255 + 0.5, 0, 255).astype(np.uint8)[..., :3].tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode(errors="replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write the reference video {path}: {err[-800:]}")
    return path


def trim_video(source, path, start, frames, size, fps=24):
    """A reference video window (start, frames at fps) scaled to `size`, with its soundtrack, as H.264 MP4."""
    w, h = size
    cmd = [ffmpeg(), "-v", "error", "-y", "-ss", f"{max(0.0, start):.3f}", "-i", source, "-t", f"{frames / fps:.3f}",
           "-vf", f"fps={fps},scale={w}:{h}:flags=lanczos", "-frames:v", str(frames), "-c:v", "libx264", "-crf", "10",
           "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", path]
    subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return path


def split_ref(ref):
    """(file path, ':size' or '') of a ref written as `path` or `path:WxH|Xmp` (a Windows drive colon stays in the path)."""
    if not os.path.isfile(ref) and ":" in ref:
        head, _, tail = ref.rpartition(":")
        if os.path.isfile(head):
            return head, ":" + tail
    return ref, ""


def mux_audio(video, wav, path):
    """`video` with `wav` as its only soundtrack, padded or cut to the video's length (the picture is copied)."""
    cmd = [ffmpeg(), "-v", "error", "-y", "-i", video, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
           "-af", "apad", "-shortest", "-c:a", "aac", "-b:a", "256k", path]
    subprocess.run(cmd, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return path


def split_continuation(value):
    """(image, context frames, audio) of a continuation input: an IMAGE, or SECourses Batch Continuation Frame's
    {'image', 'context_frames'[, 'audio']} (0: the image is a plain first frame; 1: the previous video's last frame;
    5, 22, 39 or 56: that many final frames, with their soundtrack when 'audio' is set)."""
    if isinstance(value, dict) and set(value).issubset({"image", "context_frames", "audio"}):
        image = value.get("image")
        return image, int(value.get("context_frames", 1 if image is not None else 0) or 0), value.get("audio")
    return value, 1 if value is not None else 0, None


def extend_arg(extend, audio_mode, work):
    """Tela's --extend value for a multi-frame continuation: the context frames as an MP4 with their soundtrack, given at
    frame 0 as keyframe conditioning (:soft) like ComfyUI's MiniMaxH3AddGuide, also beside a forced soundtrack. Tela's
    default hard lock takes a clip's sound only on 39 + 51k frame spans and never with forced audio."""
    sound = extend["audio"] if audio_mode != "none" else None
    wav = write_wav(sound, os.path.join(work, "context_audio.wav")) if sound is not None else None
    clip = encode_video(extend["frames"], FPS, os.path.join(work, "context.mp4"), wav, 0.0, audio_seconds(sound) or None)
    return rt.relative(clip) + ":soft" + ("" if wav else ":no-audio")


def core_ref_size(size, width, height, ref_image_size):
    """The size ComfyUI's MiniMaxH3ReferenceToVideo resizes a prepared reference image to (comfy_extras/nodes_minimax_h3)."""
    w, h = size
    scale = min(1.0, math.sqrt((width * height) / (w * h))) if ref_image_size == "match" else min(1.0, 2048 / min(w, h))
    return max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)


def genjutsu_loras(method, background):
    """The task LoRAs SECoursesH3GenjutsuApply loads (each at 1.0), or a refusal for a method Tela cannot reproduce."""
    if not method:
        return []
    if method not in GENJUTSU_TELA_METHODS:
        raise ValueError(f"The Genjutsu method '{method}' holds or anchors the clip inside ComfyUI's latent and cannot run on "
                         f"Tela. Use {', '.join(GENJUTSU_TELA_METHODS)}, or turn off 'Use Tela H3 engine'.")
    if method == "original Genjutsu":
        return []
    if method == "face swap LoRA":
        return [FACE_SWAP_LORA]
    return [CHARACTER_LORA] if background in ("", None, GENJUTSU_BACKGROUNDS[0]) else [TRAINING_ADAPTER, MOTION_LORA]


def pack_plan(pack, width, height, length, ref_image_size, prompt_override, continuation, last_frame, work, raw_without_refs=False,
              init_video=False):
    """The gallery pack as the native Auto adapter (SECoursesMiniMaxH3Auto) would use it: route, model prompt, refs (files
    with sizes, in <Picture N> / <Video N> / <Audio N> order), first and last frame, and a multi-frame continuation
    ('extend': the context frames and their sound). Refuses what Tela cannot reproduce."""
    g = gallery()
    prompt = pack.get("prompt") or ""
    if prompt_override is not None and str(prompt_override).strip():
        prompt = str(prompt_override)
    refmod_rows = _parse_refmods(pack.get("refmods"))
    continuation, context, context_audio = split_continuation(continuation)
    if context > 1:
        context = g._continuation_context_frame_count(context)
    if pack.get("init_image"):
        continuation = g._load_reference_image(g._resolve_reference_entry(pack["init_image"]), int(width), int(height))
        context = 0
    extend = None
    if continuation is not None and context > 1:
        # the Auto adapter anchors these frames (and their sound) at frame 0 with MiniMaxH3AddGuide instead of a first
        # frame or a continuation picture; Tela's --extend locks them the same way
        if last_frame is not None:
            raise ValueError("The last frame cannot be combined with a multi-frame continuation context.")
        if int(length) <= context:
            raise ValueError(f"The generated video must be longer than its {context}-frame continuation context. Increase "
                             "the duration or choose a shorter context.")
        extend, continuation = {"frames": continuation, "audio": context_audio}, None
    has_refs = bool(refmod_rows) or any(pack.get(kind) for kind in ("images", "videos", "audios"))
    if last_frame is not None and has_refs:
        raise ValueError("The last frame works with text or a first frame (FL2VA), not with image, video or audio references.")
    plan = {"route": "fl2va", "refs": [], "refmods": [], "refmod_files": {}, "first_frame": None,
            "last_frame": last_frame, "guide_video": False, "extend": extend}
    if not has_refs and raw_without_refs and not pack.get("batch") and not init_video:
        # the presets' normal route (no references, no folder batch, no init video) sends the prompt as typed, with the
        # start image as the first frame (MiniMaxH3ImageToVideo's first_frame) and the end image as the last
        plan.update(prompt=prompt, first_frame=continuation)
        return plan
    if not has_refs:
        prompt = g.translate_reference_tokens(prompt, 0, 0, 0, 0)
        if last_frame is not None and not g._has_keyframe_alignment(prompt):
            prompt = g._keyframe_alignment_line(continuation is not None, length) + "\n\n" + prompt
        elif continuation is not None and not g._has_keyframe_alignment(prompt):
            prompt = g.FIRST_FRAME_ALIGNMENT_LINE + "\n\n" + prompt
        plan.update(prompt=prompt, first_frame=continuation)
        return plan
    images, image_map = g.select_prompt_media_references(prompt, pack.get("images") or [], MAX_IMAGES, "image")
    videos, video_map = g.select_prompt_media_references(prompt, pack.get("videos") or [], MAX_VIDEOS, "video")
    audios, audio_map = g.select_prompt_media_references(prompt, pack.get("audios") or [], MAX_AUDIOS, "audio")
    fps = max(1.0, float(pack.get("video_fps", 24.0)))
    max_seconds = max(1.0, float(pack.get("max_seconds", 15.0)))
    refs = []
    for index, spec in enumerate(g._prepare_image_references(images, width, height, ref_image_size)):
        tw, th = spec["target_size"]
        image = g._load_reference_image(spec["path"], tw, th)
        fw, fh = core_ref_size((int(image.shape[2]), int(image.shape[1])), width, height, ref_image_size)
        refs.append(f"{write_png(image, os.path.join(work, f'ref_image_{index + 1}.png'))}:{fw}x{fh}")
    videos_with_audio = 0
    specs = g._prepare_video_references(videos, fps, max_seconds, length,
                                        max_pixels=width * height if pack.get("downscale_videos", True) else None)
    for index, spec in enumerate(specs):
        target = os.path.join(work, f"ref_video_{index + 1}.mp4")
        if spec.get("frames") is not None:
            encode_video(spec["frames"][: spec["max_frames"]], fps, target, spec["path"] if spec["has_audio"] else None,
                         spec["trim_start"], spec["audio_seconds"])
        else:
            trim_video(spec["path"], target, spec["trim_start"], spec["max_frames"], spec["target_size"], int(round(fps)))
        videos_with_audio += 1 if spec["has_audio"] else 0
        refs.append(target)
    for index, entry in enumerate(audios):
        start, seconds = g._entry_trim_window(entry, max_seconds)
        audio = g._load_reference_audio(g._resolve_reference_entry(entry), seconds, trim_start=start)
        refs.append(write_wav(audio, os.path.join(work, f"ref_audio_{index + 1}.wav")))
    translated = g.translate_reference_tokens(prompt, len(images), len(videos), len(audios), videos_with_audio,
                                              audio_number_map=audio_map, image_number_map=image_map,
                                              video_number_map=video_map)
    if continuation is not None:
        number = len(images) + 1
        if number > MAX_IMAGES:
            raise ValueError("Last-frame continuation needs one Ref2VA image slot. Use at most eight other image references.")
        image = continuation if not isinstance(continuation, dict) else continuation.get("image")
        fw, fh = core_ref_size((int(image.shape[2]), int(image.shape[1])), width, height, ref_image_size)
        refs.insert(len(images), f"{write_png(image, os.path.join(work, 'continuation.png'))}:{fw}x{fh}")
        translated = (f"At 0.00 seconds, <Picture {number}> is the exact starting frame. "
                      "Continue its action and camera motion seamlessly.\n\n" + translated)
    refmod_files = {}
    counts = {"image": len(images) + (1 if continuation is not None else 0),
              "video": len(videos), "audio": len(audios) + videos_with_audio}
    translated, refmod_specs, refmod_prompt_refs = prepare_refmods(refmod_rows, translated, counts, work, refmod_files)
    refs.extend(refmod_prompt_refs)
    plan.update(route="ref2va", prompt=translated, refs=refs, refmods=refmod_specs, refmod_files=refmod_files,
                guide_video=bool(specs))
    return plan


def image_pack_plan(pack, prompt, width, height, size_mode, work):
    """MiniMax H3 Image (stills): the gallery images (image 1 is edited) at the reference size ComfyUI's
    MiniMaxH3ImageConditioning encodes them (short edge within 1024-2048), and the result size SEH3ImageGalleryEncode picks."""
    from .fibo2_nodes import gallery_images
    from .minimax_h3_image_nodes import SIZE_MODES, result_size
    if pack.get("h3_source"):
        raise ValueError("The Tela engine does text to image and gallery edits. Switch USE TELA H3 ENGINE off for Image to image, Inpaint and Outpaint.")
    images = gallery_images(pack)
    if len(images) > 16:
        raise ValueError("MiniMax H3 Image takes at most 16 images.")
    mode = next((m for m in SIZE_MODES if m.lower().startswith(str(size_mode).lower())), SIZE_MODES[0])
    width, height = result_size(mode, pack.get("h3_image_aspect"), images[0] if images else None, width, height)
    refs = []
    for index, image in enumerate(images):
        h, w = int(image.shape[1]), int(image.shape[2])
        short = min(w, h)
        scale = min(max(short, 1024), 2048) / short
        fw, fh = max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)  # comfy_extras _size_short_edge
        refs.append(f"{write_png(image, os.path.join(work, f'image_{index + 1}.png'))}:{fw}x{fh}")
    text = pack.get("prompt") or ""
    if prompt is not None and str(prompt).strip():
        text = str(prompt)
    return {"route": "image", "prompt": text, "refs": refs, "first_frame": None, "last_frame": None, "guide_video": False,
            "extend": None, "size": (width, height)}


# ------------------------------------------------------------------------------------------------ the node
class SECoursesTelaH3:
    """Renders MiniMax H3 with Tela (dense or Spark) from the same inputs the preset's ComfyUI branch uses."""

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        h3 = [n for n in folder_paths.get_filename_list("diffusion_models") if "h3" in n.lower()]
        checkpoints = sorted(set(h3 + [DEFAULT_CHECKPOINT, DEFAULT_REF2VA_CHECKPOINT]))
        loras = [NONE] + sorted(set(folder_paths.get_filename_list("loras") + [DEFAULT_SPEED_LORA, DEFAULT_REF2VA_SPEED_LORA]))
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "The prompt (a connected preset prompt replaces it). With a reference gallery, its '@' tokens are translated like the ComfyUI branch does."}),
            "width": ("INT", {"default": 832, "min": 32, "max": 16384, "step": 32}),
            "height": ("INT", {"default": 1248, "min": 32, "max": 16384, "step": 32}),
            "frames": ("INT", {"default": 0, "min": 0, "max": 3600, "tooltip": "0: from the audio length (rounded up to the 17k+5 grid), 1: a still image."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "spark": ("BOOLEAN", {"default": True, "label_on": "SPARK (FASTER)", "label_off": "DENSE", "tooltip": (
                "Tela's Spark sparse attention: faster (on an RTX A6000 at 832x1248, 4 steps: 20 s per clip second against 32 s "
                "dense) with the same identity and lip sync in our 30-clip test. Off renders every attention block (dense).")}),
            "checkpoint": (checkpoints, {"default": DEFAULT_CHECKPOINT, "tooltip": "FL2VA DiT (text, first frame, first + last frame, audio). INT8 checkpoints run INT8; INT4 ones W4A8."}),
            "speed_lora": (loras, {"default": DEFAULT_SPEED_LORA}),
            "speed_lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            "sampler": (SAMPLERS, {"default": "euler", "tooltip": "res_multistep, er_sde and the dpmpp samplers keep a step history: their windows (window_frames, or Tela's own when VRAM is short) render pinned."}),
            "sigmas": ("STRING", {"default": TURBO_4STEP_KNOTS, "tooltip": "FL2VA sigma schedule (Tela --knots), ending in 0.0. Empty: Tela's default."}),
            "shift": ("STRING", {"default": "6/3", "tooltip": "FL2VA video/audio flow shift."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 20.0, "step": 0.1}),
            "audio_mode": (["forced", "generate", "none"], {"default": "forced", "tooltip": "forced: the input audio is the soundtrack and drives the lips (lock soundtrack + guide). generate: the model makes the audio."}),
        }, "optional": {
            "first_frame": ("IMAGE",),
            "audio": ("AUDIO",),
            "noise": ("NOISE", {"tooltip": "A RandomNoise node: its seed replaces the seed widget, so the preset's seed drives both engines."}),
            "references": (REF_PACK_TYPE, {"tooltip": "The SECourses Reference Gallery pack: decides FL2VA or Ref2VA and the '@' tokens like the ComfyUI branch."}),
            "continuation_frame": (OPTIONAL_IMAGE_TYPE, {"tooltip": "The preset's first image / continuation frame (SECourses Batch Continuation Frame)."}),
            "last_frame": ("IMAGE",),
            "tela_refs": ("TELA_REFS", {"tooltip": "References from MiniMax H3 - Tela Reference nodes, in <Picture N> / <Video 1> order."}),
            "guide_video": ("VIDEO",),
            "lora_stack": ("LORA_STACK",),
            "negative_prompt": ("STRING", {"forceInput": True}),
            "init_video": ("SECOURSES_INIT_VIDEO", {"tooltip": "The preset's init video (only decides the prompt route, as its Auto Route node does)."}),
            "genjutsu_method": ("STRING", {"forceInput": True, "tooltip": "The Genjutsu node's method: picks the same task LoRAs."}),
            "genjutsu_background": ("STRING", {"forceInput": True}),
            "ref2va_checkpoint": (checkpoints, {"default": DEFAULT_REF2VA_CHECKPOINT}),
            "ref2va_speed_lora": (loras, {"default": DEFAULT_REF2VA_SPEED_LORA}),
            "ref2va_sigmas": ("STRING", {"default": REF2VA_4STEP_KNOTS}),
            "ref2va_shift": ("STRING", {"default": "12/3"}),
            "ref_image_size": (["match", "max"], {"default": "match"}),
            "prompt_rules": (["auto adapter", "raw without references"], {"default": "auto adapter", "tooltip": "auto adapter: like SECourses MiniMax H3 Auto (tokens translated, first-frame alignment line). raw without references: like the presets' normal text/image-to-video route, the prompt as typed when no reference, batch or init video is used."}),
            "lora_mode": (["auto", "fold", "branch", "ref"], {"default": "auto"}),
            "extra_loras": ("STRING", {"multiline": True, "default": "", "tooltip": "One per line: file.safetensors:strength[:fold|branch|ref]"}),
            "quant": (["auto", "int8", "w4a8", "bf16"], {"default": "auto"}),
            "image_size_mode": (["Auto", "Exact"], {"default": "Auto", "tooltip": "Stills from an H3-Image checkpoint: Auto = the enhancer's aspect ratio (edits keep image 1's shape) at the width x height megapixels, as the ComfyUI branch; Exact = width x height."}),
            "image_vae": (["official", "auto"], {"default": "official", "tooltip": "Stills from an H3-Image checkpoint: official = minimax_h3_image_vae_fp16 (as the ComfyUI branch); auto prefers the Ostris VAE when installed."}),
            "window_frames": ("INT", {"default": 0, "min": 0, "max": 3600, "tooltip": "0: one pass (Tela windows by itself only when VRAM is short). Else temporal windows of this many frames."}),
            "window_overlap": ("INT", {"default": 39, "min": 0, "max": 400}),
            "window_blend": (["auto", "average", "pin"], {"default": "auto"}),
            "vram_budget": (VRAM_CHOICES, {"default": VRAM_CHOICES[0], "tooltip": (
                "auto: after ComfyUI unloads its models, Tela gets the free VRAM measured right then minus ComfyUI's own "
                "--vram-headroom (the launcher sets 1 GB on a GPU that drives a display, 0.5 GB otherwise) and a 0.5 GB margin; "
                "what does not fit is streamed from RAM block by block and a long clip is rendered in windows, so 8 GB to 96 GB "
                "cards all work. tela auto: Tela's own plan. A size caps Tela's VRAM (for a GPU you share with other apps).")}),
            "after_render": (["keep warm", "free VRAM", "stop server"], {"default": "keep warm", "tooltip": (
                "keep warm: the next Tela run starts at once (the server keeps the model in VRAM; ComfyUI's Unload Models "
                "button also stops it). free VRAM: releases most of it. stop server: frees everything.")}),
            "extra_server_args": ("STRING", {"default": "", "tooltip": "Advanced: more `tela serve` flags, separated by spaces."}),
            "decode_frames": ("BOOLEAN", {"default": False, "tooltip": "Also return every frame as IMAGE (needs RAM); off returns the first frame."}),
            "keyframe_fit": (KEYFRAME_FITS, {"default": "comfyui", "tooltip": (
                "A first or last frame whose size differs from width x height, fitted before Tela sees it. comfyui: as the "
                "presets' ComfyUI branch (MiniMaxH3ImageToVideo: first frame stretched, last frame cover-cropped). swarmui: as "
                "SwarmUI's keyframes node (both stretched). tela: passed as is (Tela fits it itself).")}),
            "refmods": ("STRING", {"multiline": True, "default": "", "tooltip": (
                "Optional RefMods (JSON list from MiniMax H3 RefMods or one filename per line). Gallery packs carry their own.")}),
        }}

    RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("video", "images", "audio", "report")
    FUNCTION = "run"
    CATEGORY = "SECourses/MiniMax H3 Tela"
    DESCRIPTION = "MiniMax H3 on the Tela C++/CUDA engine, dense or Spark. ComfyUI loads no H3 model while it runs."

    def run(self, **inputs):
        """render(), its failures named by error type, the code lines that raised them and the Tela log, so a report
        that carries only the error text still shows the cause (a MemoryError, for one, has no text of its own)."""
        import comfy.model_management as mm
        try:
            return self.render(**inputs)
        except (mm.InterruptProcessingException, mm.OOM_EXCEPTION):
            raise  # ComfyUI's own cancel and out-of-memory handling
        except Exception as exc:  # noqa: BLE001 - re-raised with its cause chained
            raise RuntimeError(failure_report(exc)) from exc

    def render(self, prompt, width, height, frames, seed, spark, checkpoint, speed_lora, speed_lora_strength, sampler, sigmas,
               shift, cfg, audio_mode, first_frame=None, audio=None, noise=None, references=None, continuation_frame=None,
               last_frame=None, tela_refs=None, guide_video=None, lora_stack=None, negative_prompt="",
               ref2va_checkpoint=DEFAULT_REF2VA_CHECKPOINT, ref2va_speed_lora=DEFAULT_REF2VA_SPEED_LORA,
               ref2va_sigmas=REF2VA_4STEP_KNOTS, ref2va_shift="12/3", ref_image_size="match", prompt_rules="auto adapter",
               lora_mode="auto", extra_loras="",
               quant="auto", image_size_mode="Auto", image_vae="official", init_video=None, genjutsu_method="",
               genjutsu_background="", window_frames=0, window_overlap=39, window_blend="auto", vram_budget=VRAM_CHOICES[0],
               after_render="keep warm", extra_server_args="", decode_frames=False, keyframe_fit="comfyui", refmods=""):  # noqa: C901
        import comfy.model_management as mm

        # inputs and the output live under the server's working folder and reach Tela as relative paths
        rt.prune_io()
        work = os.path.join(rt.io_dir(), time.strftime("%Y%m%d") + "_" + uuid.uuid4().hex[:10])
        os.makedirs(work, exist_ok=True)
        if noise is not None and getattr(noise, "seed", None) is not None:
            seed = int(noise.seed)
        width, height = int(width), int(height)
        seconds = audio_seconds(audio)
        frames = int(frames)
        if frames == 0:
            frames = math.ceil(seconds * FPS - 1e-9) if seconds > 0 else 121
        frames = grid_frames(frames)
        image_mode = frames == 1

        image_route = image_mode and "image" in os.path.basename(checkpoint).lower() and "ref2va" not in checkpoint.lower()
        if references is not None and image_route:
            plan = image_pack_plan(references, prompt, width, height, image_size_mode, work)
            width, height = plan["size"]
        elif references is not None:
            if first_frame is not None and continuation_frame is None:
                continuation_frame = first_frame
            has_init_video = False
            if init_video is not None:
                try:
                    has_init_video = gallery()._init_video_path(init_video) is not None
                except Exception:  # noqa: BLE001
                    has_init_video = bool(init_video)
            pack = references if not (refmods and str(refmods).strip()) else {
                **references, "refmods": _parse_refmods(references.get("refmods")) + _parse_refmods(refmods)}
            plan = pack_plan(pack, width, height, frames, ref_image_size, prompt, continuation_frame, last_frame, work,
                             raw_without_refs=prompt_rules == "raw without references", init_video=has_init_video)
        else:
            refs = tela_refs_files(tela_refs, work)
            if guide_video is not None:
                refs.append(video_path(guide_video, work))
            first, context, context_audio = split_continuation(continuation_frame)
            extend = None
            if first_frame is not None:
                first = first_frame
            elif first is not None and context > 1:
                extend, first = {"frames": first, "audio": context_audio}, None
            refmod_files = {}
            is_vid = lambda r: split_ref(r)[0].lower().endswith(VIDEO_EXTENSIONS)
            counts = {"image": sum(not _is_audio(r) and not is_vid(r) for r in refs),
                      "video": sum(is_vid(r) for r in refs),
                      "audio": sum(_is_audio(r) for r in refs)}
            prompt_out, refmod_specs, refmod_prompt_refs = prepare_refmods(refmods, prompt, counts, work, refmod_files)
            refs.extend(refmod_prompt_refs)
            visual = [r for r in refs if not _is_audio(r)]
            plan = {"route": "ref2va" if refmod_specs or (visual and first is None) else "fl2va", "prompt": prompt_out,
                    "refs": refs, "refmods": refmod_specs, "refmod_files": refmod_files, "first_frame": first,
                    "last_frame": last_frame, "extend": extend, "guide_video": any(is_vid(r) for r in refs)}
        ref2va = plan["route"] == "ref2va"
        dit_name = ref2va_checkpoint if ref2va else checkpoint
        dit = rt.find_model("diffusion_models", dit_name)
        if dit is None:
            raise FileNotFoundError(f"Checkpoint not found in the ComfyUI diffusion_models folders: {dit_name}")
        image_checkpoint = "image" in os.path.basename(dit).lower() and "ref2va" not in os.path.basename(dit).lower()
        if quant == "auto":
            quant = "w4a8" if "int4" in os.path.basename(dit).lower() else "int8"
        lora_files = {}
        task = [f"{name}:1.0" for name in genjutsu_loras(genjutsu_method, genjutsu_background)]
        lora_flags, lora_report = lora_args(ref2va_speed_lora if ref2va else speed_lora, speed_lora_strength,
                                            lora_mode, lora_stack, "\n".join(task + [extra_loras or ""]), lora_files)
        extra = {"diffusion_models": {os.path.basename(dit): dit}, "loras": lora_files}
        if plan.get("refmod_files"):
            extra["refmods"] = dict(plan["refmod_files"])
        view = rt.model_view(image_mode=image_mode and image_checkpoint, extra=extra)
        args = ["--models", os.path.relpath(view, rt.io_dir()).replace("\\", "/"), "--checkpoint", os.path.basename(dit),
                "--quant", f"dit={quant}", *lora_flags, "--spark", "on" if spark else "off", "--preload-codecs", "on",
                "--vram-budget-choice", str(vram_budget)]  # replaced by the measured budget when the server starts
        if not image_checkpoint:
            knots = ref2va_sigmas if ref2va else sigmas
            args += ["--quant", "vae-video-dec=int8", "--sampler", sampler, "--cfg", f"{float(cfg):g}",
                     "--shift", (ref2va_shift if ref2va else shift) or "6/3"]
            if knots and knots.strip():
                args += ["--knots", knots.replace(" ", "")]
                # Tela 0.5.21: Spark's reused reblock order loses the subject from the 4th window on in few-step windowed
                # renders (and Tela windows by itself when VRAM is short); off costs about 1% DiT time
                if spark and len([k for k in knots.split(",") if k.strip()]) - 1 <= 4:
                    args += ["--spark-reblock-reuse", "off"]
            if int(window_frames) > 0 and not image_mode:
                args += ["--window-frames", str(int(window_frames)), "--window-overlap", str(int(window_overlap))]
            # Tela's auto blend averages the windows of a render with a guide, which it refuses for samplers with a step
            # history, also in the windows it makes by itself when VRAM is short
            blend = "pin" if window_blend == "auto" and sampler in HISTORY_SAMPLERS else window_blend
            if blend != "auto" and not image_mode:
                args += ["--window-blend", blend]
        elif image_mode:
            # the official 2D VAE as the ComfyUI branch uses it (a path relative to the server's folder), or Tela's choice
            official = os.path.join(view, "vae", rt.IMAGE_VAES[1])
            args += ["--image-vae", os.path.relpath(official, rt.io_dir()).replace("\\", "/") if image_vae == "official" else "auto"]
        args += [a for a in (extra_server_args or "").split() if a]

        out = os.path.join(work, "tela.png" if image_mode else "tela.mp4")
        body = {"prompt": plan["prompt"], "size": f"{width}x{height}", "frames": frames, "seed": int(seed) % (2 ** 64)}
        if not image_checkpoint:
            body["sampler"] = sampler
        if not image_mode:
            body["crf"] = TELA_MP4_CRF
        if negative_prompt and str(negative_prompt).strip():
            body["prompt_neg"] = str(negative_prompt)
        first_image, last_image = plan.get("first_frame"), plan.get("last_frame")
        if not image_mode and keyframe_fit != "tela":
            first_image = fit_keyframe(first_image, width, height, "disabled")
            last_image = fit_keyframe(last_image, width, height, "center" if keyframe_fit == "comfyui" else "disabled")
        if first_image is not None:
            body["first_frame"] = rt.relative(write_png(first_image, os.path.join(work, "first_frame.png")))
        if last_image is not None:
            body["last_frame"] = rt.relative(write_png(last_image, os.path.join(work, "last_frame.png")))
        refs = list(plan["refs"])
        if not image_mode:
            if audio is not None and seconds > 0 and audio_mode != "none":
                wav = write_wav(audio, os.path.join(work, "audio.wav"))
                split = [split_ref(r) for r in refs]
                video_refs = [i for i, (path, _) in enumerate(split) if path.lower().endswith(VIDEO_EXTENSIONS)]
                if plan.get("guide_video") and audio_mode == "forced" and len(video_refs) == 1:
                    # with one guide video Tela forces the guide's own soundtrack, so the input audio becomes that
                    # soundtrack; with several it forces one standalone audio file
                    i = video_refs[0]
                    path, size = split[i]
                    refs[i] = mux_audio(path, wav, os.path.join(work, "guide_with_audio.mp4")) + size
                else:
                    refs.append(wav)
                body["audio"] = audio_mode
            else:
                # without input audio Tela generates it; a guide video's soundtrack stays a reference only
                body["audio"] = "none" if audio_mode == "none" else "generate"
            if plan.get("extend") is not None:
                body["extend"] = extend_arg(plan["extend"], body["audio"], work)
        if refs:
            body["refs"] = [self._ref(r, work) for r in refs]
        if plan.get("refmods"):
            body["refmod"] = list(plan["refmods"])

        # ComfyUI's own models leave the GPU first; the Tela server is the only H3 engine on it while this runs
        _TELA_UNLOAD_GUARD[0] = True
        try:
            mm.unload_all_models()
            mm.soft_empty_cache(True)
            rt.SERVER.ensure(args, late_args=lambda: ["--vram-budget", vram_budget_arg(vram_budget)])
        finally:
            _TELA_UNLOAD_GUARD[0] = False
        started = time.time()
        if image_mode:
            reply = rt.SERVER.image(body, out, interrupted=mm.processing_interrupted)
        else:
            import comfy.utils
            bar = comfy.utils.ProgressBar(100)
            reply = rt.SERVER.render(body, out, interrupted=mm.processing_interrupted, progress=bar.update_absolute)
        if reply is None:
            raise mm.InterruptProcessingException()
        if after_render == "free VRAM":
            rt.SERVER.free()
        elif after_render == "stop server":
            rt.SERVER.stop()
        shape = f"{reply.get('frames')} frames {reply.get('width')}x{reply.get('height')}" if not image_mode else f"still {reply.get('size')}"
        dit_ms = float((reply.get("tela") or {}).get("dit_ms") or 0)
        build = "custom binary" if os.environ.get("SECOURSES_TELA_BIN") else rt.cuda_build()
        report = (f"Tela {rt.TELA_VERSION} {build} {'Spark' if spark else 'dense'} | {plan['route'].upper()} | "
                  f"{os.path.basename(dit)} {quant} | {', '.join(lora_report) or 'no LoRA'} | {shape} | "
                  f"{time.time() - started:.1f} s" + (f" (DiT {dit_ms / 1000:.1f} s)" if dit_ms else ""))
        rt.log(report)
        if plan["prompt"] != prompt:
            rt.log("prompt for the model: " + plan["prompt"][:600])
        return {"ui": {"text": [report]}, "result": self._outputs(out, image_mode, decode_frames, report)}

    @staticmethod
    def _ref(ref, work):
        """A ref (`path` or `path:size`) as Tela's relative form, the file placed under the work folder."""
        path, size = split_ref(ref)
        return rt.relative(rt.place(path, work)) + size

    @staticmethod
    def _outputs(out, image_mode, decode_frames, report):
        import torch
        from comfy_api.latest import InputImpl
        silent = {"waveform": torch.zeros(1, 1, 1), "sample_rate": 48000}
        if image_mode:
            from PIL import Image
            image = torch.from_numpy(np.asarray(Image.open(out).convert("RGB"), dtype=np.float32) / 255.0)[None]
            return (InputImpl.VideoFromComponents(_components(image, silent)), image, silent, report)
        video = InputImpl.VideoFromFile(out)
        components = video.get_components()
        images = components.images if decode_frames else components.images[:1]
        return (video, images, components.audio if components.audio is not None else silent, report)


def failure_report(exc):
    """The error text of a failed Tela render: type, message, the innermost code lines and the Tela server log's tail."""
    text = str(exc).strip()
    where = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}"
                       for f in reversed(traceback.extract_tb(exc.__traceback__)[-3:]))
    lines = [f"Tela H3 failed: {type(exc).__name__}: {text or '(no message)'}", f"raised at {where}"]
    tail = rt.SERVER.tail(12).strip()
    if tail and tail.splitlines()[-1] not in text:
        lines.append("Tela server log, last lines:\n" + tail)
    if rt.SERVER.log_path:
        lines.append(f"Full Tela log: {rt.SERVER.log_path}")
    return "\n".join(lines)


def _components(images, audio):
    from comfy_api.latest import Types
    from fractions import Fraction
    return Types.VideoComponents(images=images, audio=audio, frame_rate=Fraction(FPS))


def _is_audio(ref):
    lower = ref.lower()
    return any(lower.endswith(e) or (e + ":") in lower for e in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"))


class SECoursesTelaH3Reference:
    """Appends one reference (an image, a video or an audio clip) to a TELA_REFS list. Tela numbers images as
    <Picture 1..N> and a video as <Video 1> in the order of the list; chain one node per reference."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {
            "previous": ("TELA_REFS",),
            "image": ("IMAGE",),
            "video": ("VIDEO",),
            "audio": ("AUDIO",),
            "size": ("STRING", {"default": "", "tooltip": "Optional reference size: WxH or Xmp (for example 0.92mp). Empty: Tela's default."}),
        }}

    RETURN_TYPES = ("TELA_REFS",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    CATEGORY = "SECourses/MiniMax H3 Tela"

    def add(self, previous=None, image=None, video=None, audio=None, size=""):
        refs = list(previous or [])
        for kind, value in (("image", image), ("video", video), ("audio", audio)):
            if value is not None:
                refs.append({"kind": kind, "value": value, "size": (size or "").strip()})
        return (refs,)


def tela_refs_files(refs, folder):
    """TELA_REFS entries as files (images as PNG, videos as MP4 paths, audio as WAV) with their optional sizes."""
    files = []
    for index, ref in enumerate(refs or []):
        kind, value, size = ref.get("kind"), ref.get("value"), ref.get("size") or ""
        if kind == "image":
            for i in range(value.shape[0]):
                path = write_png(value, os.path.join(folder, f"ref_{index}_{i}.png"), i)
                files.append(path + (f":{size}" if size else ""))
        elif kind == "video":
            sub = os.path.join(folder, f"ref_{index}")
            os.makedirs(sub, exist_ok=True)
            files.append(video_path(value, sub) + (f":{size}" if size else ""))
        elif kind == "audio":
            files.append(write_wav(value, os.path.join(folder, f"ref_{index}.wav")))
        elif kind == "path" and value:
            files.append(str(value) + (f":{size}" if size else ""))
    return files


# ComfyUI's "Unload Models" / "Free model and node cache" (comfy.model_management.unload_all_models) also stops the
# warm Tela server, so its VRAM is released the way users already release ComfyUI's; this node's own unload call
# before a render does not.
_TELA_UNLOAD_GUARD = rt._SHARED.__dict__.setdefault("GUARD", [False])  # shared by every loaded copy


def _install_unload_hook():
    import comfy.model_management as mm
    current = mm.unload_all_models
    if getattr(current, "_secourses_tela", 0) >= rt.HOOK_VERSION:
        return
    original = getattr(current, "_secourses_original", current)

    def unload_all_models(*args, **kwargs):
        result = original(*args, **kwargs)
        if not _TELA_UNLOAD_GUARD[0] and rt.SERVER.alive():
            rt.log("ComfyUI unloaded its models: stopping the warm Tela server too")
            rt.SERVER.stop()
        return result

    unload_all_models._secourses_tela = rt.HOOK_VERSION
    unload_all_models._secourses_original = original
    mm.unload_all_models = unload_all_models


def _install_load_hook():
    """ComfyUI loading models that do not fit beside a warm Tela server (for example the same preset with the Tela switch
    off) stops the server first, so ComfyUI never runs short of VRAM because of it."""
    import comfy.model_management as mm
    current = mm.load_models_gpu
    if getattr(current, "_secourses_tela", 0) >= rt.HOOK_VERSION:
        return
    original = getattr(current, "_secourses_original", current)

    def load_models_gpu(models, memory_required=0, *args, **kwargs):
        if rt.SERVER.alive() and not _TELA_UNLOAD_GUARD[0]:
            try:
                need = int(memory_required or 0) + sum(int(m.model_size()) for m in models if hasattr(m, "model_size"))
                # the device's real free VRAM, as the Tela server sees it: inside ComfyUI, dynamic VRAM intercepts CUDA's
                # memory queries (aimdo), so neither ComfyUI's estimate nor torch's reports the Tela process's memory
                free = int(rt.SERVER.call("/health", timeout=10).get("vram_free_mb", 0)) * 1024 ** 2
                if free < need + 2 * 1024 ** 3:
                    rt.log(f"ComfyUI needs {need / 1024 ** 3:.1f} GB with {free / 1024 ** 3:.1f} GB free: stopping the warm Tela server")
                    rt.SERVER.stop()
                    mm.soft_empty_cache(True)
            except Exception as exc:  # noqa: BLE001 - never block ComfyUI's own loading
                rt.log(f"VRAM check failed ({exc}); stopping the warm Tela server to be safe")
                rt.SERVER.stop()
        return original(models, memory_required, *args, **kwargs)

    load_models_gpu._secourses_tela = rt.HOOK_VERSION
    load_models_gpu._secourses_original = original
    mm.load_models_gpu = load_models_gpu


try:
    _install_unload_hook()
    _install_load_hook()
except Exception as exc:  # noqa: BLE001 - outside ComfyUI (tests)
    rt.log(f"unload hook not installed: {exc}")


NODE_CLASS_MAPPINGS = {"SECoursesTelaH3": SECoursesTelaH3, "SECoursesTelaH3Reference": SECoursesTelaH3Reference}
NODE_DISPLAY_NAME_MAPPINGS = {"SECoursesTelaH3": "MiniMax H3 - Tela Engine (Dense / Spark)",
                              "SECoursesTelaH3Reference": "MiniMax H3 - Tela Reference"}

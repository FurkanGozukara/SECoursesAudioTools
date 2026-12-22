"""Vidu S3 Avatar Mini nodes: a portrait + an audio track (+ a timed prompt) to a long lip-synced video.

Native ComfyUI port of shengshu-ai/Vidu-S3 (engine/apps/validate_transformers.py, --task avatar --variant mini):

* T5Gemma-9B encoder captions, one per prompt segment (a JSON timeline switches the prompt per 0.5 s chunk);
* 48 kHz DAC latents + wav2vec2-base features on the 8 + 50/s token grid (1/6 s of silence leads);
* the 19B backbone writes 0.5 s chunks (3 latent frames, 3 Euler steps) autoregressively with a rolling KV cache
  (2 sink chunks + the last 5);
* the 13B refiner upscales every chunk 2x in latent space in one step, fed back with the previous decoded frame;
* the LightVAE decoder streams 24 fps frames. Frame 0 is the portrait; the audio starts at frame 1.
"""

import json
import math
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import comfy.latent_formats
import comfy.ldm.modules.attention as comfy_attention
import comfy.model_base
import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.supported_models_base
import comfy.utils
import folder_paths
from comfy.audio_encoders.wav2vec2 import Wav2Vec2Model
from comfy.ldm.wan.vae import CausalConv3d
from comfy.ldm.wan.vae2_2 import Decoder3d, count_conv3d, unpatchify
from comfy.text_encoders.spiece_tokenizer import SPieceTokenizer
from comfy_api.latest import InputImpl

from .avatarforever_nodes import AvatarPreview, send_panel_preview
from .h3_streaming_nodes import FFmpegWriter, mux_audio, write_wav
from .longcat_avatar_nodes import ATTENTION_MODES, _entry_path, _load_audio_file, _load_image_file, kitchen_long_attention
from .realita_script import ask_without_copying
from .vidu_s3_model import (BODY_AUDIO, HEAD_AUDIO, BackboneState, DACAudioEncoder, RefinerState, T5GemmaEncoder,
                            ViduS3Backbone, ViduS3Refiner)

try:
    import comfy_kitchen
except ImportError:  # older ComfyUI installs: only the int8 attention choice needs it
    comfy_kitchen = None

LOG = "[Vidu-S3]"
FPS = 24
SAMPLE_RATE = 48000
HEAD_SAMPLES = 8000  # 1/6 s of silence before the audio (8 DAC tokens)
CHUNK_TOKENS = 25  # 0.5 s
DEFAULT_BACKBONE = "Vidu_S3_Avatar_Mini_INT8_ConvRot.safetensors"
DEFAULT_REFINER = "Vidu_S3_Avatar_Refiner_INT8_ConvRot.safetensors"
DEFAULT_TEXT = "Vidu_S3_T5Gemma_9B_Encoder_INT8_ConvRot.safetensors"
DEFAULT_DAC = "Vidu_S3_DAC_Audio_Encoder_FP32.safetensors"
DEFAULT_WAV2VEC = "Vidu_S3_Wav2Vec2_Base_960h_FP32.safetensors"
DEFAULT_LIGHTVAE = "Vidu_S3_LightVAE_Decoder.safetensors"
FULL_DECODER = "none - full Wan 2.2 VAE decoder"
# Official backbone area presets (engine/apps/media.py): side of the square with the same area. The refiner doubles it.
RESOLUTIONS = {"384": 384, "512": 512, "768": 768, "360p": 480, "480p": 640, "540p": 720, "720p": 960, "1080p": 1440}


# ----------------------------------------------------------------------------- model loading

class ViduS3Config(comfy.supported_models_base.BASE):
    unet_config = {}
    unet_extra_config = {}
    latent_format = comfy.latent_formats.Wan22
    memory_usage_factor = 2.0
    supported_inference_dtypes = [torch.bfloat16]

    def get_model(self, state_dict, prefix="", device=None):
        return ViduS3Model(self, device=device)


class ViduS3Model(comfy.model_base.BaseModel):
    def __init__(self, model_config, device=None):
        unet = ViduS3Refiner if model_config.unet_config.get("role") == "refiner" else ViduS3Backbone
        super().__init__(model_config, comfy.model_base.ModelType.FLOW, device=device, unet_model=unet)
        self.role = model_config.unet_config.get("role")


def load_vidu_model(path):
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    metadata = metadata or {}
    sd, metadata = comfy.utils.convert_old_quants(sd, "", metadata=metadata)
    for prefix in ("model.diffusion_model.", "diffusion_model."):
        if any(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}
            break
    if "vidu_blocks.0.x_modulation" not in sd:
        raise ValueError("Select a converted Vidu S3 file (Vidu_S3_Avatar_Mini_* backbone or Vidu_S3_Avatar_Refiner_*). "
                         "The official sharded folders must be converted first.")
    try:
        config = dict(json.loads(metadata.get("vidu_s3", "{}")).get("config", {}))
    except (TypeError, ValueError):
        config = {}
    config["role"] = "refiner" if "upscaler.initial_conv.weight" in sd else "backbone"
    config["num_layers"] = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("vidu_blocks."))
    model_config = ViduS3Config(config)
    quant = comfy.utils.detect_layer_quantization(sd, "")
    if quant:
        model_config.quant_config = quant
    load_device = mm.get_torch_device()
    offload_device = mm.unet_offload_device()
    manual_cast = mm.unet_manual_cast(None if quant else torch.bfloat16, load_device, [torch.bfloat16])
    model_config.set_inference_dtype(torch.bfloat16, manual_cast, device=load_device)
    model = model_config.get_model(sd, "")
    # The classic (non-dynamic) patcher: the sampler's own KV cache and activations would make dynamic VRAM evict and
    # re-stream every weight on every step (15x slower, measured on A6000). The classic loader keeps the weights resident
    # and, on a smaller GPU, loads as much as fits next to the memory the sampler reserves and streams only the rest.
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=load_device, offload_device=offload_device,
                                               fast_disk=comfy.storage.state_dict_fast_disk(sd))
    if not mm.is_device_cpu(offload_device):
        model.to(offload_device)
    model.load_model_weights(sd, "", assign=patcher.is_dynamic())
    return patcher


class SEViduS3Loader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_name": (folder_paths.get_filename_list("diffusion_models"), {"default": DEFAULT_BACKBONE,
                           "tooltip": "Vidu S3 Avatar Mini backbone (19B) or the Avatar refiner (13B). INT8 ConvRot files need about half "
                                      "the memory of BF16 and run faster. The role is detected from the file."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "SECourses/Vidu S3"
    DESCRIPTION = ("Loads a Vidu S3 Avatar Mini backbone or the Avatar refiner as a normal ComfyUI model: low-VRAM offload, "
                   "dynamic VRAM and LoRA loaders work with it. No downloads.")

    def load(self, model_name):
        patcher = load_vidu_model(folder_paths.get_full_path_or_raise("diffusion_models", model_name))
        patcher.model_options["vidu_checkpoint"] = model_name
        return (patcher,)


class ViduS3TextEncoder:
    """T5Gemma-9B encoder with its SentencePiece model, managed like a ComfyUI text encoder."""

    def __init__(self, path):
        sd = comfy.utils.load_torch_file(path)
        if "spiece_model" not in sd or "encoder.layers.0.self_attn.q_proj.weight" not in sd:
            raise ValueError("Select Vidu_S3_T5Gemma_9B_Encoder_*.safetensors (the converted T5Gemma encoder with its tokenizer).")
        self.tokenizer = SPieceTokenizer(sd.pop("spiece_model"), add_bos=False, add_eos=False)
        load_device = mm.text_encoder_device()
        offload_device = mm.text_encoder_offload_device()
        quant = comfy.utils.detect_layer_quantization(sd, "")
        if quant:
            # INT8 weights, BF16 math: each layer's weight is dequantized for its matmul. The encoder runs once per prompt
            # segment, so INT8 activations would save under a second but move the video measurably (parity te_effect).
            ops = comfy.ops.mixed_precision_ops(quant, torch.bfloat16, full_precision_mm=True,
                                                disabled=comfy.ops.get_disabled_quant_formats(load_device))
        else:
            ops = comfy.ops.manual_cast
        layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers."))
        model = T5GemmaEncoder({"num_hidden_layers": layers}, dtype=torch.bfloat16, device=offload_device, operations=ops)
        self.patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device,
                                                            fast_disk=comfy.storage.state_dict_fast_disk(sd))
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=self.patcher.is_dynamic())
        missing = [k for k in missing if not k.endswith(("weight_scale", "comfy_quant"))]
        if missing or unexpected:
            raise ValueError(f"T5Gemma encoder keys do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")

    def encode(self, text):
        ids = self.tokenizer(text)["input_ids"][:4096]
        if not ids:
            raise ValueError("Vidu S3: a prompt segment is empty.")
        mm.load_model_gpu(self.patcher)
        model = self.patcher.model
        hidden = model(torch.tensor(ids, dtype=torch.long, device=self.patcher.load_device))
        return hidden.cpu()


class SEViduS3TextEncoderLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text_encoder_name": (folder_paths.get_filename_list("text_encoders"), {"default": DEFAULT_TEXT,
                             "tooltip": "T5Gemma-9B encoder (BF16 or INT8 ConvRot) with its SentencePiece tokenizer inside the file."})}}

    RETURN_TYPES = ("VIDU_TEXT_ENCODER",)
    FUNCTION = "load"
    CATEGORY = "SECourses/Vidu S3"
    DESCRIPTION = "Loads the T5Gemma-9B text encoder of Vidu S3 (one file, tokenizer included). No downloads."

    def load(self, text_encoder_name):
        return (ViduS3TextEncoder(folder_paths.get_full_path_or_raise("text_encoders", text_encoder_name)),)


# ----------------------------------------------------------------------------- audio features

def sinc_resample(waveform, orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99):
    """Windowed-sinc resampler of the official wav2vec path (torchaudio's default kernel)."""
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig_freq, new_freq = int(orig_freq) // gcd, int(new_freq) // gcd
    length = waveform.shape[-1]
    work = waveform.reshape(-1, 1, length).float()
    device = work.device
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, device=device, dtype=torch.float32)
    t = torch.arange(0, -new_freq, -1, device=device, dtype=torch.float32)[:, None, None] / new_freq + idx[None, None, :] / orig_freq
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernels = torch.where(t == 0, torch.tensor(1.0, device=device), torch.sin(t) / t) * window * (base_freq / orig_freq)
    work = F.pad(work, (width, width + orig_freq))
    resampled = F.conv1d(work, kernels, stride=orig_freq).transpose(1, 2).reshape(work.shape[0], -1)
    resampled = resampled[..., :int(math.ceil(new_freq * length / orig_freq))]
    return resampled.reshape(*waveform.shape[:-1], resampled.shape[-1])


W2V_KERNELS, W2V_STRIDES = (10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)


def _w2v_frames(samples):
    for kernel, stride in zip(W2V_KERNELS, W2V_STRIDES):
        samples = (samples - kernel) // stride + 1
    return max(samples, 0)


def _pad_to_frames(audio, frames):
    """Pad just enough samples for the wav2vec conv stack to emit `frames` frames."""
    length = audio.shape[-1]
    while _w2v_frames(length) < frames:
        length += 1
    return F.pad(audio, (0, length - audio.shape[-1]))


def resolve_size(side, width, height):
    """Official avatar backbone size: the image aspect at the preset area, multiples of 16 (h, w)."""
    ratio = width / height
    h = math.sqrt(side * side / ratio)
    return max(16, round(h / 16) * 16), max(16, round(h * ratio / 16) * 16)


RESOLUTION_CHOICES = [f"{key}{' - official default' if key == '512' else ''} - output {2 * resolve_size(side, 16, 9)[1]}x"
                      f"{2 * resolve_size(side, 16, 9)[0]} at 16:9" for key, side in RESOLUTIONS.items()]


class ViduS3AudioEncoder:
    """DAC (64 channels) + wav2vec2-base (768 channels) features, aligned on the 50 tokens/s grid."""

    def __init__(self, dac_path, wav2vec_path):
        sd = comfy.utils.load_torch_file(dac_path)
        if "proj_out.weight" not in sd or "latents_std" not in sd:
            raise ValueError("Select Vidu_S3_DAC_Audio_Encoder_FP32.safetensors as the DAC audio encoder.")
        self.dac = DACAudioEncoder()
        self.dac.load_state_dict(sd, strict=True)
        self.dac.eval()
        sd = comfy.utils.state_dict_prefix_replace(comfy.utils.load_torch_file(wav2vec_path), {"wav2vec2.": ""})
        if sd.get("encoder.layer_norm.bias") is None or sd["encoder.layer_norm.bias"].shape[0] != 768:
            raise ValueError("Select the wav2vec2-base-960h file (Vidu_S3_Wav2Vec2_Base_960h_FP32.safetensors).")
        self.wav2vec = Wav2Vec2Model(embed_dim=768, num_heads=12, num_layers=12, conv_norm=False, conv_bias=False,
                                     do_normalize=False, do_stable_layer_norm=False, dtype=torch.bfloat16,
                                     device=torch.device("cpu"), operations=comfy.ops.manual_cast)
        missing, unexpected = self.wav2vec.load_state_dict(sd, strict=False)
        missing = [k for k in missing if k != "masked_spec_embed"]
        if missing:
            raise ValueError(f"wav2vec2 keys do not match: missing {missing[:4]}")
        # The official encoder runs every weight in BF16, the positional convolution included.
        self.dtype = torch.bfloat16
        self.wav2vec.to(self.dtype).eval()

    def features(self, body, device):
        """body [2, 48000 * D] fp32 -> [8 + 50 D, 832] fp32 (DAC, then wav2vec)."""
        mm.free_memory(3 * 1024 ** 3, device)
        self.dac.to(device)
        self.wav2vec.to(device)
        try:
            head = body.new_zeros(2, HEAD_SAMPLES)
            stride = self.dac.downsampling_ratio
            tokens = body.shape[-1] // stride
            pieces = [self.dac(head[None].to(device))]
            for start in range(0, tokens, CHUNK_TOKENS):
                stop = start + CHUNK_TOKENS
                left = max(0, (start - 5) * stride)
                right = min(body.shape[-1], (stop + 5) * stride)
                latent = self.dac(body[None, :, left:right].to(device))
                drop = start - left // stride
                pieces.append(latent[..., drop:drop + CHUNK_TOKENS])
            dac = torch.cat(pieces, dim=2)[0].T
            full = torch.cat((head, body), dim=-1).to(device)
            target = round(full.shape[-1] / SAMPLE_RATE * 50)
            mono = _pad_to_frames(sinc_resample(full.mean(dim=0, keepdim=True), SAMPLE_RATE, 16000), target)
            mono = (mono - mono.mean()) / torch.sqrt(mono.var(unbiased=False) + 1e-7)
            speech = self.wav2vec(mono[None].to(self.dtype))[0][0, :target].float()
            if speech.shape[0] != dac.shape[0]:
                raise ValueError(f"Vidu S3 audio features are misaligned ({dac.shape[0]} DAC, {speech.shape[0]} wav2vec tokens).")
            return torch.cat((dac.float(), speech), dim=-1).cpu()
        finally:
            self.dac.to("cpu")
            self.wav2vec.to("cpu")


class SEViduS3AudioEncoderLoader:
    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return {"required": {
            "dac_name": (files, {"default": DEFAULT_DAC, "tooltip": "Vidu S3 48 kHz DAC audio encoder (64-channel latents)."}),
            "wav2vec_name": (files, {"default": DEFAULT_WAV2VEC, "tooltip": "wav2vec2-base-960h speech features."}),
        }}

    RETURN_TYPES = ("VIDU_AUDIO_ENCODER",)
    FUNCTION = "load"
    CATEGORY = "SECourses/Vidu S3"
    DESCRIPTION = "Loads the two Vidu S3 audio feature models (DAC + wav2vec2-base, about 0.7 GB). No downloads."

    def load(self, dac_name, wav2vec_name):
        return (ViduS3AudioEncoder(folder_paths.get_full_path_or_raise("audio_encoders", dac_name),
                                   folder_paths.get_full_path_or_raise("audio_encoders", wav2vec_name)),)


# ----------------------------------------------------------------------------- prompt timeline

def parse_timeline(prompt):
    """Official prompt timeline (engine/timeline.py): plain text, or JSON [{time_range|start/end, prompt}, ...]."""
    text = prompt.strip()
    data = text
    if text.startswith(("[", "{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = text  # not JSON after all: use it as one plain prompt
    if isinstance(data, str):
        return [(0.0, math.inf, data)]
    if isinstance(data, dict):
        if "time_range" not in data and not {"start", "end", "prompt"} <= data.keys():
            return [(0.0, math.inf, json.dumps(data, ensure_ascii=False))]
        data = [data]
    segments = []
    for index, item in enumerate(data):
        if isinstance(item, dict):
            item = dict(item)
            if {"start", "end", "prompt"} <= item.keys():
                start, end, value = item["start"], item["end"], item["prompt"]
            elif "time_range" in item:
                start, end = item.pop("time_range")
                value = item["prompt"] if set(item) == {"prompt"} else json.dumps(item, ensure_ascii=False)
            else:
                raise ValueError(f"Vidu S3 prompt timeline item {index} needs start/end/prompt or time_range.")
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            start, end, value = item
        else:
            raise ValueError(f"Vidu S3 prompt timeline item {index} has an unsupported shape.")
        segments.append((float(start), float(end), str(value)))
    segments.sort(key=lambda s: s[0])
    return segments


class SEViduS3PromptEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": ("VIDU_TEXT_ENCODER",),
            "prompt": ("STRING", {"multiline": True, "forceInput": True,
                                  "tooltip": "A plain prompt, or a JSON timeline [{\"time_range\": [0, 4], \"prompt\": \"...\"}, ...]: "
                                             "the prompt switches at the segment start (0.5 s steps)."}),
        }}

    RETURN_TYPES = ("VIDU_PROMPTS",)
    FUNCTION = "encode"
    CATEGORY = "SECourses/Vidu S3"
    DESCRIPTION = "Encodes the Vidu S3 prompt (or each segment of a prompt timeline) with T5Gemma-9B. Reused while the text stays the same."

    def encode(self, text_encoder, prompt):
        segments = parse_timeline(prompt)
        encoded, cache = [], {}
        for start, end, text in segments:
            if text not in cache:
                cache[text] = text_encoder.encode(text)
            encoded.append({"start": start, "end": end, "hidden": cache[text], "tokens": int(cache[text].shape[0]),
                            "text": text})
        return (encoded,)


# ----------------------------------------------------------------------------- easy prompt + inputs

MOUTH = {
    "speech": ("While speaking, <Subject1>'s mouth opens naturally, narrows, and briefly closes. The lips occasionally round "
               "slightly or protrude gently, while the jaw rises and falls through a moderate range. These mouth shapes flow "
               "naturally into one another and remain clearly visible, without a fixed sequence, and the mouth does not stay "
               "frozen in a single shape."),
    "singing": ("While singing, <Subject1>'s mouth opens wide on sustained notes, rounds on long vowels and closes briefly "
                "between phrases, while the jaw rises and falls through a broad, rhythmic range. These mouth shapes flow "
                "naturally into one another and remain clearly visible, and the mouth does not stay frozen in a single shape."),
}
VISUAL_STYLE = ("A photorealistic, naturally lit video with soft, even light on the face that keeps the eyes bright and "
                "skin texture visible, matching the look of the first frame.")
OVERLAYS = "No subtitles, watermarks, graphics, or other overlays are visible in the frame."
DEFAULT_ACTION = ("<Subject1> looks warmly into the lens and talks to the camera with natural facial expressions, small "
                  "head movements and relaxed shoulders.")


def _segments(duration):
    """Official segmentation: one segment up to 5 s, otherwise 3-5 s segments summing to the duration (0.5 s grid)."""
    if duration <= 5:
        return [duration]
    count = math.ceil(duration / 5)
    base = max(3.0, math.floor(duration / count * 2) / 2)
    parts = [base] * count
    rest = duration - base * count
    i = 0
    while rest > 1e-6:
        parts[i] += 0.5
        rest -= 0.5
        i += 1
    return parts


def easy_prompt(action, duration, performance, references):
    """Wrap a short instruction into the official seven-section caption, one segment per 3-5 s."""
    action = action.strip() or DEFAULT_ACTION
    if action[-1] not in ".!?":
        action += "."
    images = "\n".join(f"<Image{i}>: Reference image {i}." for i in range(1, references + 1)) or "None"
    retention = ("\n".join(f"<Subject1>: <Image{i}> weak_reference - borrows the look shown in reference image {i}."
                           for i in range(1, references + 1)) or "None")
    timeline, start = [], 0.0
    for index, length in enumerate(_segments(duration)):
        opening = ("the camera stays fixed in the initial framing of <Subject1> against <Scene1>."
                   if index == 0 else "the camera holds the previous framing of <Subject1> against <Scene1>, and any "
                   "residual pose from the previous moment relaxes before the next action.")
        prompt = "\n\n".join((
            f"# Multimodal Input Description\n{images}",
            f"# Visual Style\n{VISUAL_STYLE}",
            "# Static Description\n<Subject1>: The person from the first frame, with the same face, hair, clothing and "
            "accessories.\n<Scene1>: The same setting from the first frame. The background, lights and decor stay in place.",
            f"# Retention Analysis\n{retention}",
            f"# Shot Overview\nIn <Scene1>: {action}",
            f"# Dynamic Description\nAt 0.0-{length:.1f} seconds, {opening} {action}\n\n{MOUTH[performance]}",
            f"# Frame Overlays\n{OVERLAYS}"))
        timeline.append({"time_range": [start, start + length], "prompt": prompt})
        start += length
    return json.dumps(timeline, ensure_ascii=False, indent=1)


DESCRIBE = """Look at this photo. A video model will animate the person in it to speak or sing, and needs a precise description of what the photo shows. Reply with exactly these four lines and nothing else:
SUBJECT: ...
SCENE: ...
STYLE: ...
FRAMING: ...

Format example (it describes a different photo; describe THIS photo):
SUBJECT: The man from the first frame, with short silver-grey hair, a clean-shaven face, round tortoiseshell glasses and blue eyes, wearing a navy suit jacket, a white shirt and a burgundy tie.
SCENE: The same office from the first frame: a tall window with a city view at screen-left, a dark wooden bookcase at screen-right, a green desk lamp and a laptop on the desk in the lower foreground.
STYLE: A photorealistic horizontal corporate interview recording, with soft daylight from the window on the left, a warm lamp glow and a softly blurred background.
FRAMING: eye-level horizontal medium shot, framing <Subject1> from just above the head to the waist

Rules: SUBJECT starts with "The man", "The woman", "The boy", "The girl" or "The person", exactly as the photo shows, then the hair, the face (glasses, beard, eye colour) and the clothing and accessories. SCENE names the place and its main objects with their positions (screen-left, screen-right, foreground). STYLE says what the image is (a photorealistic photo, an illustration, a 3D render, a painting), its look and its light. FRAMING gives the camera angle, the shot size and what the frame shows from top to bottom. Plain English, one line each, no names, nothing you cannot see."""
DESCRIBE_KEYS = ("SUBJECT", "SCENE", "STYLE", "FRAMING")
EXAMPLE_PHRASES = ("tortoiseshell", "burgundy tie", "city view", "wooden bookcase", "green desk lamp", "navy suit jacket", "warm lamp glow",
                   "window on the left", "corporate interview")
BLANK_FORM = """SUBJECT: The [man, woman, boy, girl or person] from the first frame, with [hair], [clean-shaven face, stubble or beard], [glasses] and [eye colour] eyes, wearing [clothing and accessories].
SCENE: The same [place] from the first frame: [main objects, each with its position].
STYLE: A [photorealistic, drawn, painted or 3D rendered] ORIENTATION [kind of picture], with [light] and [look of the background].
FRAMING: [camera height] ORIENTATION [shot size], framing <Subject1> from [upper edge] to [the part of the body or the object at the lower edge of the picture]"""
SUBJECT_WORDS = {"man": "his", "boy": "his", "gentleman": "his", "woman": "her", "girl": "her", "lady": "her"}


def describe_photo(clip, image):
    """Qwen3.5 9B (or any TextGenerate-capable CLIP) describes the portrait: subject, scene, style and framing lines, or None."""
    from comfy_extras.nodes_textgen import TextGenerateV2
    frame = image[:1]
    h, w = frame.shape[1:3]
    scale = min(1.0, math.sqrt(1.0e6 / float(h * w)))
    if scale < 1.0:
        size = (max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32))
        pil = to_pil(frame).resize(size, Image.Resampling.LANCZOS)
        frame = torch.from_numpy(np.asarray(pil).astype(np.float32) / 255.0)[None]
    answer = ask_without_copying(DESCRIBE, EXAMPLE_PHRASES, BLANK_FORM.replace("ORIENTATION", "horizontal" if w > h else "vertical" if h > w else "square"), lambda prompt: TextGenerateV2.execute(
        clip=clip, prompt=prompt, max_length=420, sampling_mode={"sampling_mode": "off"}, thinking=False, images={"image1": frame}).args[0])
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    found = {}
    for key in DESCRIBE_KEYS:
        match = re.search(rf"^\s*\**{key}\**\s*:\s*(.+?)\s*$", answer, flags=re.M)
        if match:
            found[key] = match.group(1).strip().strip("*").strip()
    if len(found) < 4 or not found["SUBJECT"].lower().startswith("the "):
        print(f"[Vidu-S3] the photo description was not usable, the plain template is used. Answer: {answer[:400]!r}", flush=True)
        return None
    noun = re.match(r"the\s+(\w+)", found["SUBJECT"].lower()).group(1)
    found["POS"] = SUBJECT_WORDS.get(noun, "their")
    for key in ("SUBJECT", "SCENE", "STYLE"):
        if found[key][-1] not in ".!?":
            found[key] += "."
    found["FRAMING"] = found["FRAMING"].rstrip(". ")
    if "<Subject1>" not in found["FRAMING"]:
        found["FRAMING"] = re.sub(r"\b(the|a) (man|woman|boy|girl|person)\b", "<Subject1>", found["FRAMING"], count=1, flags=re.I)
    return found


BEATS = {
    "speech": (
        ("faces the camera and begins speaking in a calm, confident tone",
         "<Subject1> looks directly into the lens with a friendly, attentive expression, natural blinks and a slight lift of "
         "{pos} brows on the first words. {Pos} head stays centered at the same height and distance, with only small, natural "
         "tilts and gentle nods that follow the rhythm of {pos} sentences. {Pos} shoulders stay relaxed and level.",
         "At short pauses {pos} lips meet softly before {pos} next words."),
        ("continues talking to the camera with focused, sincere emphasis",
         "<Subject1> keeps {pos} eyes on the lens with a focused, sincere expression, {pos} brows drawing together slightly on "
         "important words and relaxing again between phrases, with natural blinks. {Pos} head stays centered, making a small "
         "affirming nod on a key phrase and then settling level again. {Pos} shoulders stay still and relaxed.",
         "At the pauses between sentences {pos} lips meet softly with a small breath."),
        ("finishes speaking and settles into a calm, attentive closed-lip smile toward the camera",
         "<Subject1> keeps talking to the lens with a calm, confident expression and natural blinks. On the final words {pos} "
         "expression softens, and after the last word {pos} lips close and {pos} jaw settles into a relaxed resting "
         "expression with a slight smile, {pos} eyes still on the lens and {pos} shoulders relaxed.",
         "Once silent, {pos} lips stay relaxed and gently closed.")),
    "singing": (
        ("faces the camera and begins singing with warm feeling",
         "<Subject1> sings toward the lens with an open, expressive face, natural blinks and {pos} brows lifting on the higher "
         "notes. {Pos} head sways gently with the rhythm and {pos} shoulders move slightly with each breath.",
         "Between phrases {pos} lips close briefly for a breath."),
        ("keeps singing with growing emotion",
         "<Subject1> sings with deeper emotion, {pos} eyes on the lens or closing briefly on long notes, {pos} brows rising and "
         "relaxing with the melody. {Pos} head tilts and sways softly with the beat, and {pos} shoulders stay loose.",
         "Between phrases {pos} lips close briefly with a quick breath."),
        ("sings the last phrase and settles into a calm, satisfied expression",
         "<Subject1> carries the final phrase with feeling, {pos} brows lifting on the last long note. After the final note "
         "{pos} lips close and {pos} face settles into a calm, satisfied expression, {pos} eyes back on the lens.",
         "Once the song ends, {pos} lips stay relaxed and gently closed.")),
}


def detailed_prompt(desc, action, duration, performance, references):
    """The detailed per-segment timeline (the shape that kept faces truest in our tests): the photo's own subject, scene,
    style and framing in every segment, a beginning, middle and ending beat, and the official mouth description."""
    pos = desc["POS"]
    fill = lambda text: text.replace("{pos}", pos).replace("{Pos}", pos.capitalize())
    action = (action or "").strip()
    if action and action[-1] not in ".!?":
        action += "."
    images = "\n".join(f"<Image{i}>: Reference image {i}." for i in range(1, references + 1)) or "None"
    retention = ("\n".join(f"<Subject1>: <Image{i}> weak_reference - borrows the look shown in reference image {i}."
                           for i in range(1, references + 1)) or "None")
    static = (f"# Static Description\n<Subject1>: {desc['SUBJECT']}\n<Scene1>: {desc['SCENE']} The background, lights and "
              "decor stay in place.")
    parts = _segments(duration)
    beats = BEATS[performance]
    timeline, start = [], 0.0
    for index, length in enumerate(parts):
        if len(parts) == 1:
            beat = (beats[0][0], beats[0][1] + " " + beats[2][1].split(". ", 1)[1], beats[2][2])
        else:
            beat = beats[0] if index == 0 else beats[2] if index == len(parts) - 1 else beats[1]
        camera = (f"the camera stays fixed in the initial {desc['FRAMING']}, with the framing and background unchanged throughout."
                  if index == 0 else f"the camera holds the same {desc['FRAMING']} without any movement or reframing.")
        overview = f"In <Scene1>, <Subject1> {beat[0]}." + (f" {action}" if action else "")
        behaviour = action if action else fill(beat[1])
        prompt = "\n\n".join((
            f"# Multimodal Input Description\n{images}",
            f"# Visual Style\n{desc['STYLE']}",
            static,
            f"# Retention Analysis\n{retention}",
            f"# Shot Overview\n{overview}",
            f"# Dynamic Description\nAt 0.0-{length:.1f} seconds, {camera}\n\n{behaviour}\n\n{MOUTH[performance]} {fill(beat[2])}",
            f"# Frame Overlays\n{OVERLAYS}"))
        timeline.append({"time_range": [start, start + length], "prompt": prompt})
        start += length
    return json.dumps(timeline, ensure_ascii=False, indent=1)


def _audio_seconds(audio):
    return audio["waveform"].shape[-1] / float(audio["sample_rate"])


class SEViduS3Inputs:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("STRING", {"forceInput": True, "tooltip": "From the prompt box. A short instruction is wrapped into the "
                                 "official seven-section caption; a full seven-section prompt or a JSON timeline is used as written."}),
            "performance": (["speech", "singing"], {"default": "speech"}),
        }, "optional": {"references": ("SECOURSES_REF_PACK", {"tooltip": "The reference gallery (soundtrack, photo, up to 3 "
                                                              "references). Optional when audio and image are connected."}),
                        "audio": ("AUDIO",), "image": ("IMAGE",),
                        "auto_describe": ("BOOLEAN", {"default": True, "label_on": "ON: Qwen3.5 9B describes your photo (best)",
                                                      "label_off": "OFF: plain template", "tooltip":
                                                      "ON with the prompt writer connected: Qwen3.5 9B looks at your photo and writes "
                                                      "who it shows (man or woman, hair, glasses, beard, clothes), the place, the style "
                                                      "and the framing into every segment of the prompt, which keeps the face true to "
                                                      "the photo. Your scene prompt, if any, is kept. A full seven-section prompt or "
                                                      "JSON timeline is always used as written."}),
                        "describe_clip": ("CLIP", {"lazy": True, "tooltip": "Qwen3.5 9B INT8 ConvRot (Load CLIP, type minimax). "
                                                   "Loaded only while auto_describe is ON."})}}

    def check_lazy_status(self, scene, performance="speech", auto_describe=True, **inputs):
        # An unconnected describe_clip is absent here (older workflows); a connected one not evaluated yet is None.
        text = (scene or "").strip()
        full = text.startswith(("[", "{")) or "# Dynamic Description" in text
        wanted = auto_describe and not full and "describe_clip" in inputs and inputs["describe_clip"] is None
        return ["describe_clip"] if wanted else []

    RETURN_TYPES = ("STRING", "AUDIO", "IMAGE", "IMAGE")
    RETURN_NAMES = ("prompt", "audio", "image", "reference_images")
    FUNCTION = "build"
    CATEGORY = "SECourses/Vidu S3"
    DESCRIPTION = ("Joins the prompt box, the soundtrack, the portrait and up to 3 reference images for Vidu S3 Avatar. "
                   "Folder batches pair name.txt with name.png/jpg and name.wav/mp3 automatically.")

    def build(self, scene, references=None, performance="speech", audio=None, image=None, auto_describe=True,
              describe_clip=None):
        references = references if isinstance(references, dict) else {}
        if references.get("init_audio"):
            audio = _load_audio_file(_entry_path(references["init_audio"]))
        if audio is None:
            for entry in references.get("audios") or []:
                audio = _load_audio_file(_entry_path(entry))
                break
        if audio is None:
            raise ValueError("Vidu S3 Avatar needs a soundtrack: upload it in 1. SOUNDTRACK (or pair name.wav with name.txt in a folder batch).")
        gallery = [_load_image_file(_entry_path(entry)) for entry in references.get("images") or []]
        if references.get("init_image"):
            image = _load_image_file(_entry_path(references["init_image"]))
        elif image is None and gallery:
            image = gallery.pop(0)
        if image is None:
            raise ValueError("Vidu S3 Avatar animates a portrait: upload it in 2. PHOTO (or add it to the gallery).")
        refs = gallery[:3]
        text = (scene or "").strip()
        for i in range(1, 4):
            for token in (f"@image{i}", f"@img{i}", f"<image{i}>"):
                text = text.replace(token, f"<Image{i}>")
        if not text.startswith(("[", "{")) and "# Dynamic Description" not in text:
            duration = max(0.5, math.ceil(_audio_seconds(audio) * 2) / 2)
            desc = None
            if auto_describe and describe_clip is not None:
                try:
                    desc = describe_photo(describe_clip, image)
                except Exception as error:
                    print(f"[Vidu-S3] the photo description failed ({error}); the plain template is used.", flush=True)
            if desc:
                print(f"[Vidu-S3] photo described: {desc['SUBJECT']}", flush=True)
                text = detailed_prompt(desc, text, duration, performance, len(refs))
            else:
                text = easy_prompt(text, duration, performance, len(refs))
        return {"ui": {"text": [text]}, "result": (text, audio, image, refs or None)}


# ----------------------------------------------------------------------------- video helpers

def reference_size(side, width, height):
    ratio = math.sqrt(side * side / float(width * height))
    return max(1, round(height * ratio / 16)) * 16, max(1, round(width * ratio / 16)) * 16


def to_pil(image):
    return Image.fromarray((image[0, :, :, :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy())


def resized(pil, height, width, resample=Image.Resampling.BICUBIC):
    return torch.from_numpy(np.asarray(pil.resize((width, height), resample), dtype=np.float32) / 255.0)[None]


def encode_image(vae, pixels, latent_format):
    """[1, H, W, 3] in 0..1 -> normalized Wan 2.2 latent [1, 48, 1, H/16, W/16]."""
    return latent_format.process_in(vae.encode(pixels).float())


class StreamingDecoder:
    """Wan 2.2 (or LightVAE) decoder fed chunk by chunk, keeping one causal cache (the Wan VAE feat_map pattern)."""

    def __init__(self, conv2, decoder, dtype, device, latent_format):
        self.conv2, self.decoder, self.dtype, self.device = conv2, decoder, dtype, device
        self.latent_format = latent_format
        self.feat_map = [None] * count_conv3d(decoder)
        self.first = True

    def __call__(self, latent):
        """normalized [1, 48, T, h, w] -> frames [T', 3, H, W] in [-1, 1] fp32."""
        x = self.conv2(self.latent_format.process_out(latent.float()).to(self.device, self.dtype))
        outs = []
        for i in range(x.shape[2]):
            outs.append(self.decoder(x[:, :, i:i + 1], feat_cache=self.feat_map, feat_idx=[0], first_chunk=self.first))
            self.first = False
        frames = unpatchify(torch.cat(outs, dim=2), patch_size=2)
        return frames[0].float().clamp_(-1, 1).transpose(0, 1)


def light_vae(path, device, dtype):
    sd = comfy.utils.load_torch_file(path)
    if "conv2.weight" not in sd or "decoder.conv1.weight" not in sd:
        raise ValueError("Select Vidu_S3_LightVAE_Decoder.safetensors as the light decoder.")
    dim = sd["decoder.conv1.weight"].shape[0] // 4
    decoder = Decoder3d(dim, 48, [1, 2, 4, 4], 2, [], [True, True, False], 0.0)
    conv2 = CausalConv3d(48, 48, 1)
    decoder.load_state_dict({k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}, strict=True)
    conv2.load_state_dict({k[len("conv2."):]: v for k, v in sd.items() if k.startswith("conv2.")}, strict=True)
    return conv2.to(device, dtype).eval(), decoder.to(device, dtype).eval()


def preview_ids(prompt, sampler_id):
    return [node_id for node_id, node in (prompt or {}).items()
            if node.get("class_type") in ("SEAvatarForeverPreview", "SELongCatAvatarPreview")
            and node.get("inputs", {}).get("video") == [str(sampler_id), 0]]


def _frame_preview(frame):
    """frame [3, H, W] in [-1, 1] -> ComfyUI progress preview."""
    image = Image.fromarray(((frame.permute(1, 2, 0) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy())
    return ("JPEG", image, 768)


# ----------------------------------------------------------------------------- sampler

class SEViduS3AvatarSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Vidu S3 Avatar Mini backbone (Vidu S3 Model Loader)."}),
            "prompts": ("VIDU_PROMPTS",),
            "audio_encoder": ("VIDU_AUDIO_ENCODER",),
            "vae": ("VAE", {"tooltip": "Wan 2.2 VAE (wan2.2_vae.safetensors): encodes the portrait and the refiner feedback frames."}),
            "audio": ("AUDIO",),
            "image": ("IMAGE", {"tooltip": "The portrait: first frame and identity. A video's last frame continues that video."}),
            "resolution": (RESOLUTION_CHOICES, {"default": RESOLUTION_CHOICES[1],
                           "tooltip": "Official backbone area presets (official default 512). The refiner doubles width and height; "
                                      "the shape follows the portrait. Higher presets need much more VRAM and time."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "refiner_2x": ("BOOLEAN", {"default": True, "label_on": "ENABLED (official, 2x sharper)", "label_off": "DISABLED (backbone size, faster)",
                                       "tooltip": "Official recipe: the 13B refiner upscales every 0.5 s chunk 2x. Off decodes the backbone latents directly."}),
            "light_decoder": ([FULL_DECODER] + folder_paths.get_filename_list("vae"), {"default": DEFAULT_LIGHTVAE,
                              "tooltip": "Official LightVAE decoder (fast, low VRAM). The full Wan 2.2 decoder is slower and needs more VRAM."}),
            "vram_saver": ("BOOLEAN", {"default": False, "label_on": "ENABLED (KV cache in system RAM, lowest VRAM)",
                                       "label_off": "DISABLED (KV cache on the GPU)",
                           "tooltip": "The backbone remembers the last 19 frames as keys and values: about 8 GB at 512, 19 GB at 768, "
                                      "27 GB at 720p. ENABLED keeps them in system RAM and copies one layer at a time to the GPU, so "
                                      "that VRAM stays free for the model: the same video. On a 32 GB GPU at 512 it is slower; at 768 "
                                      "and above, and on GPUs with 24 GB or less, it is as fast or faster. Switch it on there."}),
            "attention": (ATTENTION_MODES, {"default": "auto", "tooltip": "auto uses ComfyUI's attention (SageAttention with our launchers). "
                          "int8 (comfy kitchen) runs long attention with comfy-kitchen's INT8 kernel."}),
            "audio_start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01}),
            "duration_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100000.0, "step": 0.01, "tooltip": "0 = the whole audio."}),
            "crf": ("INT", {"default": 17, "min": 0, "max": 51}),
            "encoding_preset": (["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"], {"default": "fast"}),
            "filename_prefix": ("STRING", {"default": "video/Vidu_S3_Avatar/Vidu_S3"}),
        }, "optional": {
            "refiner": ("MODEL", {"tooltip": "Vidu S3 Avatar refiner (Vidu S3 Model Loader). Needed with refiner 2x on."}),
            "reference_images": ("IMAGE", {"tooltip": "Up to 3 reference images (clothing, props, background); name them <Image1>... in the prompt."}),
            "mouth_enhancement": ("BOOLEAN", {"default": False, "label_on": "ENABLED (CodeFormer mouth)", "label_off": "DISABLED",
                                              "tooltip": "Aligned CodeFormer mouth-only restoration of every frame before export."}),
            "mouth_fidelity": ("FLOAT", {"default": .9, "min": 0, "max": 1, "step": .01}),
            "mouth_blend": ("FLOAT", {"default": .7, "min": 0, "max": 1, "step": .01}),
            "mouth_model": ("STRING", {"default": "codeformer.pth"}),
            "mouth_detector": ("STRING", {"default": "models/buffalo_l/det_10g.onnx"}),
            "live_preview": (["latent", "off"], {"default": "latent"}),
        }, "hidden": {"unique_id": "UNIQUE_ID", "prompt": "PROMPT"}}

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "report")
    FUNCTION = "sample"
    OUTPUT_NODE = True
    CATEGORY = "SECourses/Vidu S3"
    DESCRIPTION = ("Vidu S3 Avatar Mini: portrait + audio (+ timed prompt, + up to 3 references) to a lip-synced 24 fps video of any length "
                   "(official 0.5 s autoregressive chunks, 2x refiner, LightVAE). Saves an MP4 with the original audio.")

    def sample(self, model, prompts, audio_encoder, vae, audio, image, resolution, seed, refiner_2x=True,
               light_decoder=DEFAULT_LIGHTVAE, vram_saver=False, attention="auto", audio_start_seconds=0.0,
               duration_seconds=0.0, crf=17, encoding_preset="fast", filename_prefix="video/Vidu_S3_Avatar/Vidu_S3",
               refiner=None, reference_images=None, mouth_enhancement=False, mouth_fidelity=.9, mouth_blend=.7,
               mouth_model="codeformer.pth", mouth_detector="models/buffalo_l/det_10g.onnx", live_preview="latent",
               unique_id=None, prompt=None):
        started = time.perf_counter()
        device = mm.get_torch_device()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        preset = resolution.split(" ")[0]
        if preset not in RESOLUTIONS or attention not in ATTENTION_MODES:
            raise ValueError("Vidu S3: invalid resolution or attention choice (the workflow widgets may be shifted).")
        if getattr(model.model, "role", None) != "backbone":
            raise ValueError("Vidu S3: connect the Avatar Mini backbone to model (the refiner goes to refiner).")
        if refiner_2x and (refiner is None or getattr(refiner.model, "role", None) != "refiner"):
            raise ValueError("Vidu S3: refiner 2x is on, so connect the Vidu S3 Avatar refiner model to refiner.")
        if attention.startswith("int8") and (comfy_kitchen is None or not comfy_kitchen.int8_attention_is_available()):
            raise ValueError("comfy-kitchen INT8 attention is not available on this GPU: choose auto or sage attention.")
        mouth = None
        if mouth_enhancement and mouth_blend != 0:
            from .codeformer_mouth import model_path
            model_path("facerestore_models", mouth_model)
            model_path("insightface", mouth_detector)
        latent_format = comfy.latent_formats.Wan22()

        # ---- audio: 48 kHz stereo, whole 0.5 s chunks
        rate = int(audio["sample_rate"])
        waveform = audio["waveform"][0].float().cpu()
        begin = round(audio_start_seconds * rate)
        end = waveform.shape[-1] if duration_seconds <= 0 else min(waveform.shape[-1], begin + round(duration_seconds * rate))
        clip = waveform[:, begin:end]
        if clip.shape[-1] == 0:
            raise ValueError("The selected audio range is empty.")
        seconds = clip.shape[-1] / rate
        body = clip if rate == SAMPLE_RATE else F.interpolate(clip[None], size=int(round(clip.shape[-1] * SAMPLE_RATE / rate)),
                                                               mode="linear", align_corners=False)[0]
        body = body.repeat(2, 1) if body.shape[0] == 1 else body[:2]
        chunks_body = max(1, math.ceil(body.shape[-1] / 24000))
        body = F.pad(body.clamp(-1, 1), (0, chunks_body * 24000 - body.shape[-1]))
        out_frames = min(1 + FPS * chunks_body // 2, 1 + math.ceil(seconds * FPS))
        t0 = time.perf_counter()
        features = audio_encoder.features(body, device)
        audio_seconds = time.perf_counter() - t0
        dac_tokens = features[:, :64].T[None]

        # ---- portrait and references
        side = RESOLUTIONS[preset]
        pil = to_pil(image[:1])
        h, w = resolve_size(side, *pil.size)
        head = encode_image(vae, resized(pil, h, w), latent_format)
        hr_reference = encode_image(vae, resized(pil, 2 * h, 2 * w), latent_format) if refiner_2x else None
        refs = []
        if reference_images is not None:
            items = list(reference_images) if isinstance(reference_images, (list, tuple)) else [reference_images[i:i + 1] for i in range(reference_images.shape[0])]
            for item in items[:3]:
                ref_pil = to_pil(item)
                rh, rw = reference_size(side, *ref_pil.size)
                refs.append(encode_image(vae, resized(ref_pil, rh, rw, Image.Resampling.BILINEAR), latent_format))
        out_h, out_w = (2 * h, 2 * w) if refiner_2x else (h, w)

        # ---- output
        output_dir = folder_paths.get_output_directory()
        out_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, output_dir, out_w, out_h)
        os.makedirs(out_folder, exist_ok=True)
        base = os.path.join(out_folder, f"{filename}_{counter:05}_")
        output, silent, wav = base + ".mp4", base + ".video_only.mp4", base + ".audio.wav"
        if mouth_enhancement and mouth_blend != 0:
            from .codeformer_mouth import CodeFormerMouth
            mouth = CodeFormerMouth(mouth_model, mouth_detector, mouth_fidelity, mouth_blend)
        writer = FFmpegWriter(silent, out_w, out_h, FPS, crf, encoding_preset, frame_limit=out_frames)

        chunks = 1 + chunks_body
        progress = comfy.utils.ProgressBar(1 + 4 * chunks_body, node_id=unique_id)
        panel_ids = preview_ids(prompt, unique_id)
        rgb_preview = AvatarPreview("latent", latent_format) if live_preview != "off" else None
        done = [0]

        def tick(preview_image=None):
            done[0] += 1
            if panel_ids:
                if preview_image is not None:
                    send_panel_preview(panel_ids, preview_image)
                progress.update_absolute(done[0])
            else:
                progress.update_absolute(done[0], preview=preview_image)

        previous_attention = None
        if attention == "sage":
            if hasattr(comfy_attention, "attention_sage"):
                previous_attention = comfy_attention.optimized_attention
                comfy_attention.optimized_attention = comfy_attention.attention_sage
        elif attention == "pytorch":
            previous_attention = comfy_attention.optimized_attention
            comfy_attention.optimized_attention = comfy_attention.attention_pytorch
        elif attention.startswith("int8"):
            previous_attention = comfy_attention.optimized_attention
            comfy_attention.optimized_attention = kitchen_long_attention(previous_attention)

        report = {"backbone": model.model_options.get("vidu_checkpoint"),
                  "refiner": refiner.model_options.get("vidu_checkpoint") if refiner_2x else None,
                  "resolution": preset, "backbone_size": [w, h], "output_size": [out_w, out_h], "seed": seed, "fps": FPS,
                  "audio_seconds": round(seconds, 3), "chunks": chunks, "saved_frames": out_frames, "vram_saver": vram_saver,
                  "attention": attention, "decoder": light_decoder, "references": len(refs),
                  "prompt_segments": [{"start": p["start"], "end": None if math.isinf(p["end"]) else p["end"], "tokens": p["tokens"]}
                                      for p in prompts]}
        print(f"{LOG} {seconds:.2f}s audio -> {chunks} chunks, backbone {w}x{h}, output {out_w}x{out_h}, refiner={refiner_2x}", flush=True)
        backbone_seconds = refine_seconds = 0.0
        try:
            # ---- backbone: all chunks (keeps only the low-resolution latents)
            t0 = time.perf_counter()
            dm_patcher = model
            grid = (h // 16, w // 16)
            tokens = grid[0] * grid[1]
            history_tokens = 19 * tokens
            kv_bytes = 0 if vram_saver else 24 * history_tokens * 4096 * 2 * 2
            activation = int(3 * tokens * 21760 * 2 * 2 + (history_tokens + 4 * tokens) * 4096 * 2 * 6 + 2 * 1024 ** 3)
            mm.load_models_gpu([dm_patcher], memory_required=kv_bytes + activation)
            dm = dm_patcher.model.diffusion_model
            reference_kv = dm.encode_references(refs, device) if refs else None
            state = BackboneState(dm, grid, seed, device, "cpu" if vram_saver else None)
            low_res, caption_kv, caption_index = [], None, None
            for chunk in range(chunks):
                mm.throw_exception_if_processing_interrupted()
                prompt_time = max(0, chunk - 1) * 0.5
                index = max([i for i, p in enumerate(prompts) if p["start"] <= prompt_time + 1e-6] or [0])
                if index != caption_index:
                    caption_kv = None
                    caption_kv = dm.encode_caption(prompts[index]["hidden"].to(device))
                    caption_index = index
                start = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
                count = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
                latent = state.step(features[start:start + count].to(device), caption_kv, reference_kv,
                                    head_latent=head if chunk == 0 else None,
                                    progress=None if chunk == 0 else (lambda: tick()))
                low_res.append(latent.cpu())
                preview_image = rgb_preview.decode(latent) if rgb_preview is not None else None
                if chunk == 0:
                    tick(preview_image)
                elif preview_image is not None and panel_ids:
                    send_panel_preview(panel_ids, preview_image)
                elif preview_image is not None:
                    progress.update_absolute(done[0], preview=preview_image)
            del state, caption_kv, reference_kv
            mm.soft_empty_cache()
            backbone_seconds = time.perf_counter() - t0

            # ---- refiner + streaming decode, one 0.5 s window at a time
            t0 = time.perf_counter()
            vae_dtype = vae.vae_dtype
            windows = [torch.cat(low_res[:2], dim=2), *low_res[2:]]
            out_tokens = (2 * grid[0]) * (2 * grid[1]) * 4 if refiner_2x else 0
            needed = [vae.patcher] + ([refiner] if refiner_2x else [])
            mm.load_models_gpu(needed, memory_required=int(out_tokens * 4096 * 2 * 16 + out_tokens * 256 * 4 * 8 + 3 * 1024 ** 3))
            if light_decoder == FULL_DECODER:
                stage = vae.first_stage_model
                decode = StreamingDecoder(stage.conv2, stage.decoder, vae_dtype, device, latent_format)
            else:
                conv2, decoder = light_vae(folder_paths.get_full_path_or_raise("vae", light_decoder), device, vae_dtype)
                decode = StreamingDecoder(conv2, decoder, vae_dtype, device, latent_format)
            refine = RefinerState(refiner.model.diffusion_model, seed) if refiner_2x else None
            reference = hr_reference
            written = 0
            for index, window in enumerate(windows):
                mm.throw_exception_if_processing_interrupted()
                if refine is not None:
                    mm.load_models_gpu(needed)
                    dac = dac_tokens[..., HEAD_AUDIO + index * BODY_AUDIO:HEAD_AUDIO + (index + 1) * BODY_AUDIO]
                    window = refine.step(window, dac, reference.to(device))
                frames = decode(window.to(device))
                if refine is not None and index + 1 < len(windows):
                    reference = encode_image(vae, ((frames[-1:] + 1) / 2).permute(0, 2, 3, 1), latent_format)
                tick(_frame_preview(frames[-1]) if live_preview != "off" else None)
                frames_u8 = ((frames.permute(0, 2, 3, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu()
                frames_u8 = frames_u8[:max(0, out_frames - written)]
                if len(frames_u8):
                    writer.write(mouth.process(frames_u8) if mouth is not None else frames_u8)
                    written += len(frames_u8)
                del frames, frames_u8
            refine_seconds = time.perf_counter() - t0
            writer.close()
            # Frame 0 is the portrait: the soundtrack starts one frame later (official mux).
            lead = torch.zeros(clip.shape[0], round(rate / FPS))
            write_wav(wav, torch.cat((lead, clip), dim=-1), rate)
            mux_audio(silent, wav, output, out_frames / FPS, frames=out_frames)
        except BaseException:
            writer.abort()
            raise
        finally:
            if previous_attention is not None:
                comfy_attention.optimized_attention = previous_attention
        for path in (silent, wav):
            if os.path.exists(path):
                os.remove(path)
        report.update({"audio_feature_seconds": round(audio_seconds, 2), "backbone_seconds": round(backbone_seconds, 2),
                       "refine_decode_seconds": round(refine_seconds, 2),
                       "mouth_enhancement": mouth.report if mouth is not None else {"enabled": False},
                       "total_seconds": round(time.perf_counter() - started, 2), "path": output,
                       "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1024 ** 3, 2) if device.type == "cuda" else None})
        text = json.dumps(report, indent=2)
        with open(base + ".json", "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"{LOG} done in {report['total_seconds']:.1f}s (backbone {report['backbone_seconds']:.1f}s, refiner + decode "
              f"{report['refine_decode_seconds']:.1f}s, peak VRAM {report['peak_vram_gb']} GB) -> {output}", flush=True)
        return {"ui": {} if panel_ids else {"text": [text], "images": [{"filename": os.path.basename(output),
                    "subfolder": subfolder, "type": "output"}], "animated": (True,)},
                "result": (InputImpl.VideoFromFile(output), text)}


NODE_CLASS_MAPPINGS = {
    "SEViduS3Loader": SEViduS3Loader,
    "SEViduS3TextEncoderLoader": SEViduS3TextEncoderLoader,
    "SEViduS3AudioEncoderLoader": SEViduS3AudioEncoderLoader,
    "SEViduS3PromptEncode": SEViduS3PromptEncode,
    "SEViduS3Inputs": SEViduS3Inputs,
    "SEViduS3AvatarSampler": SEViduS3AvatarSampler,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SEViduS3Loader": "Vidu S3 Model Loader (Avatar Mini backbone / refiner)",
    "SEViduS3TextEncoderLoader": "Vidu S3 Text Encoder Loader (T5Gemma 9B)",
    "SEViduS3AudioEncoderLoader": "Vidu S3 Audio Encoder Loader (DAC + wav2vec2)",
    "SEViduS3PromptEncode": "Vidu S3 Prompt Encode (plain or timeline)",
    "SEViduS3Inputs": "Vidu S3 Avatar Inputs (easy prompt + audio + photo + references)",
    "SEViduS3AvatarSampler": "Vidu S3 Avatar Mini - Photo + Audio To Long Lip Synch Video",
}

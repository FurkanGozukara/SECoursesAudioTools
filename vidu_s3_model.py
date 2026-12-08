"""Vidu S3 Avatar Mini (19B dense backbone + 13B refiner), ported for native ComfyUI loading.

Follows shengshu-ai/Vidu-S3 (engine/transformer, commit 8bbc0e7) and keeps its parameter names, so the
official shards load without renaming. Differences that do not change the arithmetic:

* attention runs through ComfyUI's optimized attention (SageAttention when ComfyUI was started with it,
  PyTorch SDPA otherwise) instead of the Sage/flash kernels, which do not run on every GPU;
* linears are ComfyUI ops: low-VRAM offload, dynamic VRAM, LoRA and native INT8 ConvRot work;
* the per-timestep AdaLN modulation only depends on the fixed Euler grid, so it is stored as tables
  (the official runtime computes the same tables at load time); the 4.8B AdaLN weights are not loaded;
* the caption and reference streams do not depend on the audio or the video, so their per-layer keys and
  values are computed once per prompt / reference set instead of once per 0.5 s chunk;
* RoPE, the refiner's fused modulation and its SwiGLU run as PyTorch ops with the same FP32 order.

Context parallel, CUDA graphs and the W4A8 / groupwise INT8 Triton kernels are not ported.
"""

from __future__ import annotations

import hashlib
import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ldm.modules.attention as comfy_attention
import comfy.model_management
import comfy.ops

BACKBONE_TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)
REFINER_TIMESTEPS = (0.0, 0.5)
HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3
ROPE_TOKEN_CHUNK = 32768
MLP_TOKEN_CHUNK = 32768


# ----------------------------------------------------------------------------------------------- helpers

def attention(q, k, v, heads):
    """q [Nq, H*D], k/v [Nk, H*D] (token-major) -> [Nq, H*D]."""
    return comfy_attention.optimized_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), heads)[0]


def rms_norm(x, weight=None, eps=1e-6):
    """Backbone RMSNorm: FP32 math, result in the input dtype."""
    if weight is not None:
        weight = weight.to(device=x.device, dtype=torch.float32)
    return F.rms_norm(x.float(), (x.shape[-1],), weight, eps=eps).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, width, dtype=None, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width, dtype=dtype, device=device), requires_grad=False)

    def forward(self, x):
        return rms_norm(x, self.weight)


class Rotary(NamedTuple):
    """Split-half RoPE over the first `width` channels: out = x*cos + x[perm]*sin (sin carries the sign)."""
    cos: torch.Tensor  # [N or 1, width] fp32
    sin: torch.Tensor  # [N or 1, width] fp32
    perm: torch.Tensor  # [width] long
    width: int


def _rotary_from_angles(angles, widths, device):
    cos, sin, perm, start = [], [], [], 0
    for angle, width in zip(angles, widths):
        c, s = torch.cos(angle), torch.sin(angle)
        cos.append(torch.cat((c, c), dim=-1))
        sin.append(torch.cat((-s, s), dim=-1))
        half = width // 2
        perm.append(torch.cat((torch.arange(start + half, start + width), torch.arange(start, start + half))))
        start += width
    return Rotary(torch.cat(cos, dim=-1), torch.cat(sin, dim=-1), torch.cat(perm).to(device), start)


def _frequencies(width, device, mode):
    index = torch.arange(width // 2, device=device, dtype=torch.float32)
    if mode == "exp2":
        return torch.exp2((-16.0 * index) * torch.tensor(1.0 / width, dtype=torch.float32, device=device))
    # "exp": exp(-2 i / w * ln 256), the refiner family's order
    return torch.exp(((-2.0 * index) * torch.tensor(1.0 / width, dtype=torch.float32, device=device)) * math.log(256))


def video_rotary(grids, start, head_dim, device, mode="exp2", pinned=False):
    """T/H/W split-half tables in frame/row/column raster order (widths D/4, 3D/8, 3D/8)."""
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    t_pos, y_pos, x_pos = [], [], []
    frame_start = start
    for frames, height, width in grids:
        n = frames * height * width
        index = torch.arange(n, device=device)
        t_pos.append(torch.zeros(n, device=device, dtype=torch.long) if pinned else index // (height * width) + frame_start)
        y_pos.append((index // width) % height)
        x_pos.append(index % width)
        frame_start += frames
    if not t_pos:
        empty = torch.empty((0, head_dim), device=device)
        return Rotary(empty, empty, torch.arange(head_dim, device=device), head_dim)
    positions = [torch.cat(p).float() for p in (t_pos, y_pos, x_pos)]
    angles = [p[:, None] * _frequencies(w, device, mode)[None] for p, w in zip(positions, widths)]
    return _rotary_from_angles(angles, widths, device)


def temporal_rotary(start, length, dim, device, mode="exp2", interpolation=1.0):
    """Audio RoPE on the first `dim` channels, positions (start + i) / interpolation."""
    position = (torch.arange(length, device=device) + start).float() * torch.tensor(
        1.0 / interpolation, dtype=torch.float32, device=device)
    angle = position[:, None] * _frequencies(dim, device, mode)[None]
    return _rotary_from_angles([angle], (dim,), device)


def apply_rotary(x, rope: Rotary, out_dtype=None):
    """x [N, H, D] -> rotated copy (FP32 math, one rounding), tail channels unchanged."""
    out_dtype = out_dtype or x.dtype
    out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    n, width = x.shape[0], rope.width
    for s in range(0, n, ROPE_TOKEN_CHUNK):
        e = min(n, s + ROPE_TOKEN_CHUNK)
        part = x[s:e, :, :width].float()
        cos = rope.cos if rope.cos.shape[0] == 1 else rope.cos[s:e]
        sin = rope.sin if rope.sin.shape[0] == 1 else rope.sin[s:e]
        rotated = part * cos[:, None] + part[..., rope.perm] * sin[:, None]
        out[s:e, :, :width] = rotated.to(out_dtype)
        if width < x.shape[-1]:
            out[s:e, :, width:] = x[s:e, :, width:].to(out_dtype)
    return out


def timestep_features(time, dtype, device):
    """Sinusoidal timestep features (128 cos + 128 sin, t * 1000)."""
    index = torch.arange(128, device=device, dtype=torch.float32)
    frequency = torch.exp(-math.log(10000) * index / 128)
    phase = (time * 1000).float()[:, None] * frequency
    return torch.cat((phase.cos(), phase.sin()), dim=-1).to(dtype)


class KV(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor


# ----------------------------------------------------------------------------------------------- backbone

class GatedMLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, device=None, operations=None):
        super().__init__()
        self.linear_fc1 = operations.Linear(hidden, 2 * ffn, bias=False, dtype=dtype, device=device)
        self.linear_fc2 = operations.Linear(ffn, hidden, bias=False, dtype=dtype, device=device)

    def _forward(self, x):
        gate, up = self.linear_fc1(x).chunk(2, dim=-1)
        return self.linear_fc2((F.silu(gate.float()) * up.float()).to(x.dtype))

    def forward(self, x):
        # Token rows are independent: large refiner windows run in slices to bound the 2x10880-wide activation.
        if x.shape[0] <= MLP_TOKEN_CHUNK:
            return self._forward(x)
        return torch.cat([self._forward(part) for part in x.split(MLP_TOKEN_CHUNK)])


class DenseAttention(nn.Module):
    def __init__(self, hidden, heads, last, reference_embeddings, dtype=None, device=None, operations=None):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        lin = lambda i, o: operations.Linear(i, o, bias=False, dtype=dtype, device=device)  # noqa: E731
        self.x_qkv, self.a_qkv, self.c_qkv = lin(hidden, 3 * hidden), lin(hidden, 3 * hidden), lin(hidden, 3 * hidden)
        norm = lambda: RMSNorm(self.head_dim, dtype=dtype, device=device)  # noqa: E731
        self.q_layernorm, self.k_layernorm = norm(), norm()
        self.a_q_layernorm, self.a_k_layernorm = norm(), norm()
        self.c_q_layernorm, self.c_k_layernorm = norm(), norm()
        self.x_proj, self.a_proj = lin(hidden, hidden), lin(hidden, hidden)
        self.c_proj = None if last else lin(hidden, hidden)
        self.r_embed = nn.Module()
        self.r_embed.weight = nn.Parameter(torch.empty(reference_embeddings, self.head_dim, dtype=dtype, device=device),
                                           requires_grad=False)

    def qkv(self, projection, x):
        return projection(x).unflatten(-1, (self.heads, 3, self.head_dim)).unbind(-2)

    def identity(self, index, device):
        return self.r_embed.weight.to(device)[index]


class DenseBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, last, reference_embeddings, steps, dtype=None, device=None, operations=None):
        super().__init__()
        self.self_attention = DenseAttention(hidden, heads, last, reference_embeddings, dtype, device, operations)
        self.x_mlp = GatedMLP(hidden, ffn, dtype, device, operations)
        self.a_mlp = GatedMLP(hidden, ffn, dtype, device, operations)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, dtype, device, operations)
        table = lambda *shape: nn.Parameter(torch.empty(*shape, dtype=dtype, device=device), requires_grad=False)  # noqa: E731
        self.x_modulation = table(steps, 4, hidden)
        self.a_modulation = table(4, hidden)
        self.c_modulation = table(4, hidden)

    # -- caption stream (self attention only): per-layer caption K/V, once per prompt
    def caption_step(self, caption):
        attn = self.self_attention
        cs, cg, cms, cmg = self.c_modulation.to(caption.device).unbind(0)
        cq, ck, cv = attn.qkv(attn.c_qkv, rms_norm(caption) * cs)
        cq, ck, cv = attn.c_q_layernorm(cq), attn.c_k_layernorm(ck), cv.contiguous()
        if self.c_mlp is not None:
            out = attention(cq.flatten(1), ck.flatten(1), cv.flatten(1), attn.heads)
            caption = caption + rms_norm(attn.c_proj(out)) * cg
            caption = caption + rms_norm(self.c_mlp(rms_norm(caption) * cms)) * cmg
        return caption, KV(ck.flatten(1), cv.flatten(1))

    # -- reference stream (self attention only): per-layer reference K/V (roped, identity added), once per set
    def reference_step(self, reference, rope, reference_ids):
        attn = self.self_attention
        rs, rg, rms, rmg = self.x_modulation[0].to(reference.device).unbind(0)
        rq, rk, rv = attn.qkv(attn.x_qkv, rms_norm(reference) * rs)
        rq = apply_rotary(attn.q_layernorm(rq), rope)
        rk, rv = apply_rotary(attn.k_layernorm(rk), rope), rv.contiguous()
        identity = attn.identity(reference_ids, reference.device).unsqueeze(1)
        rq, rk = rq + identity, rk + identity
        out = attention(rq.flatten(1), rk.flatten(1), rv.flatten(1), attn.heads)
        reference = reference + rms_norm(attn.x_proj(out)) * rg
        reference = reference + rms_norm(self.x_mlp(rms_norm(reference) * rms)) * rmg
        return reference, KV(rk.flatten(1), rv.flatten(1))

    # -- audio stream: attends to [history audio (re-roped), current audio, caption]
    def audio_step(self, audio, caption_kv, history, audio_rope, history_rope):
        attn = self.self_attention
        aas, ag, ams, amg = self.a_modulation.to(audio.device).unbind(0)
        aq, ak, av = attn.qkv(attn.a_qkv, rms_norm(audio) * aas)
        aq, ak, av = attn.a_q_layernorm(aq), attn.a_k_layernorm(ak), av.contiguous()
        raw = KV(ak.flatten(1), av.flatten(1))
        aq, ak = apply_rotary(aq, audio_rope), apply_rotary(ak, audio_rope)
        audio_kv = KV(ak.flatten(1), av.flatten(1))
        keys, values = [audio_kv.key, caption_kv.key], [audio_kv.value, caption_kv.value]
        if history is not None:
            keys.insert(0, apply_rotary(history.key.unflatten(-1, (attn.heads, attn.head_dim)), history_rope).flatten(1))
            values.insert(0, history.value)
        out = attention(aq.flatten(1), torch.cat(keys), torch.cat(values), attn.heads)
        audio = audio + rms_norm(attn.a_proj(out)) * ag
        audio = audio + rms_norm(self.a_mlp(rms_norm(audio) * ams)) * amg
        return audio, audio_kv, raw

    # -- video stream: attends to [references, history video (re-roped), current video, current audio, caption]
    def video_step(self, video, step, reference_kv, audio_kv, caption_kv, history, video_rope, history_rope):
        attn = self.self_attention
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].to(video.device).unbind(0)
        q, k, v = attn.qkv(attn.x_qkv, rms_norm(video) * scale)
        q, k, v = attn.q_layernorm(q), attn.k_layernorm(k), v.contiguous()
        current = KV(k.flatten(1), v.flatten(1))
        identity = attn.identity(0, video.device)
        q = apply_rotary(q, video_rope) + identity
        k = apply_rotary(k, video_rope) + identity
        keys, values = [], []
        if reference_kv is not None:
            keys.append(reference_kv.key)
            values.append(reference_kv.value)
        if history is not None:
            hk = apply_rotary(history.key.unflatten(-1, (attn.heads, attn.head_dim)), history_rope) + identity
            keys.append(hk.flatten(1))
            values.append(history.value)
        keys += [k.flatten(1), audio_kv.key, caption_kv.key]
        values += [v.flatten(1), audio_kv.value, caption_kv.value]
        out = attention(q.flatten(1), torch.cat(keys), torch.cat(values), attn.heads)
        video = video + rms_norm(attn.x_proj(out)) * gate
        video = video + rms_norm(self.x_mlp(rms_norm(video) * mlp_scale)) * mlp_gate
        return video, current


class ViduS3Backbone(nn.Module):
    """Vidu S3 Avatar Mini dense backbone (24 blocks, video / audio / caption streams)."""

    def __init__(self, hidden_size=4096, num_attention_heads=32, num_layers=24, ffn_hidden_size=10880,
                 video_channels=48, text_dim=3584, dac_channels=64, speech_channels=768, reference_embeddings=8,
                 rope_interpolate_factor=25 / 3, timesteps=BACKBONE_TIMESTEPS, sink_frame_num=4, kv_cache_max_frames=19,
                 dtype=None, device=None, operations=None, **kwargs):
        super().__init__()
        ops = operations
        self.dtype = dtype
        self.hidden, self.heads = hidden_size, num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.video_channels, self.dac_channels, self.speech_channels = video_channels, dac_channels, speech_channels
        self.rope_interpolate_factor = float(rope_interpolate_factor)
        self.timesteps = tuple(float(t) for t in timesteps)
        self.sink_chunks = 1 + (sink_frame_num - 1) // BODY_FRAMES
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // BODY_FRAMES
        self.patch_embed = nn.Sequential(ops.Linear(video_channels, hidden_size, dtype=dtype, device=device),
                                         RMSNorm(hidden_size, dtype=dtype, device=device))
        self.a_embed = nn.Sequential(ops.Linear(dac_channels + speech_channels, hidden_size, dtype=dtype, device=device),
                                     RMSNorm(hidden_size, dtype=dtype, device=device))
        self.c_embed = nn.Module()
        self.c_embed.y_proj = ops.Linear(text_dim, hidden_size, dtype=dtype, device=device)
        self.vidu_blocks = nn.ModuleList(
            DenseBlock(hidden_size, num_attention_heads, ffn_hidden_size, i == num_layers - 1, reference_embeddings,
                       len(self.timesteps), dtype, device, ops)
            for i in range(num_layers))
        self.final_layer = nn.Module()
        self.final_layer.linear = ops.Linear(hidden_size, video_channels, dtype=dtype, device=device)
        self.final_layer.scale = nn.Parameter(torch.empty(len(self.timesteps), hidden_size, dtype=dtype, device=device),
                                              requires_grad=False)

    def model_dtype(self):
        return torch.bfloat16

    # ---- conditions that only change with the prompt or the reference images
    def encode_caption(self, hidden):
        """hidden [T, 3584] -> per-layer caption KV."""
        caption = self.c_embed.y_proj(hidden.to(self.model_dtype()))
        out = []
        for block in self.vidu_blocks:
            caption, kv = block.caption_step(caption)
            out.append(kv)
        return out

    def encode_references(self, latents, device):
        """latents: list of [1, 48, 1, h, w] (normalized) -> per-layer reference KV, or None."""
        if not latents:
            return None
        grids = [tuple(r.shape[2:]) for r in latents]
        tokens = torch.cat([r[0, :, 0].flatten(1).T for r in latents]).to(device, self.model_dtype())
        rope = video_rotary(grids, 0, self.head_dim, device, "exp2", pinned=True)
        ids = torch.tensor([i for i, g in enumerate(grids, 1) for _ in range(math.prod(g))], device=device, dtype=torch.long)
        reference = self.patch_embed(tokens)
        out = []
        for block in self.vidu_blocks:
            reference, kv = block.reference_step(reference, rope, ids)
            out.append(kv)
        return out

    # ---- one 0.5 s chunk (or the 1-frame head)
    def audio_conditions(self, audio_features, caption_kv, history_audio, device):
        """audio_features [n, 832] -> (per-layer roped audio KV for the video stream, per-layer raw audio KV)."""
        n = audio_features.shape[0]
        history_len = 0 if history_audio is None else history_audio.tokens
        audio_rope = temporal_rotary(history_len, n, self.head_dim // 4, device, "exp2", self.rope_interpolate_factor)
        history_rope = temporal_rotary(0, history_len, self.head_dim // 4, device, "exp2", self.rope_interpolate_factor)
        audio = self.a_embed(audio_features.to(device, self.model_dtype()))
        audio_kv, raw = [], []
        for i, block in enumerate(self.vidu_blocks):
            audio, kv, r = block.audio_step(audio, caption_kv[i], None if history_audio is None else history_audio[i],
                                            audio_rope, history_rope)
            audio_kv.append(kv)
            raw.append(r)
        return audio_kv, raw

    def velocity(self, video, step, reference_kv, audio_kv, caption_kv, history_video, video_rope, history_rope, write):
        video = self.patch_embed(video)
        saved = []
        for i, block in enumerate(self.vidu_blocks):
            video, kv = block.video_step(video, step, None if reference_kv is None else reference_kv[i], audio_kv[i],
                                         caption_kv[i], None if history_video is None else history_video[i],
                                         video_rope, history_rope)
            if write:
                saved.append(kv)
        scale = self.final_layer.scale[step].to(video.device)
        return self.final_layer.linear(rms_norm(video) * scale), saved


class History:
    """K/V pieces of the cached chunks; one layer is gathered on the compute device when a block needs it."""

    def __init__(self, chunks, part, device):
        self.chunks, self.part, self.device = chunks, part, device
        self.tokens = sum(chunk[part][0].key.shape[0] for chunk in chunks)

    def __getitem__(self, layer):
        pieces = [chunk[self.part][layer] for chunk in self.chunks]
        return KV(torch.cat([p.key.to(self.device, non_blocking=True) for p in pieces]),
                  torch.cat([p.value.to(self.device, non_blocking=True) for p in pieces]))


def _store(kv_layers, device):
    if kv_layers[0].key.device == device:
        return kv_layers
    # Pinned host memory only when ComfyUI allows it (--disable-pinned-memory sets its budget to 0).
    pin = device.type == "cpu" and torch.cuda.is_available() and comfy.model_management.MAX_PINNED_MEMORY > 0

    def copy(t):
        out = torch.empty(t.shape, dtype=t.dtype, device=device, pin_memory=pin)
        out.copy_(t, non_blocking=pin)
        return out
    return [KV(copy(kv.key), copy(kv.value)) for kv in kv_layers]


class BackboneState:
    """Autoregressive KV cache: the head + first chunk stay (sink), the last 5 chunks roll.

    storage_device "cpu" keeps the cache in pinned host memory (lowest VRAM, one layer is copied in at a time)."""

    def __init__(self, model: ViduS3Backbone, grid, seed, device, storage_device=None):
        self.model, self.grid, self.device = model, tuple(grid), device
        self.storage = torch.device(storage_device) if storage_device is not None else device
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.chunks = []  # list of (video per-layer KV, raw audio per-layer KV)
        self.chunk_index = 0

    def step(self, audio_features, caption_kv, reference_kv, head_latent=None, progress=None):
        """Run one chunk. head_latent [1,48,1,h,w] for the prefill; returns the chunk latent [1,48,F,h,w] fp32."""
        m, device = self.model, self.device
        height, width = self.grid
        prefill = self.chunk_index == 0
        frames = 1 if prefill else BODY_FRAMES
        history_video = History(self.chunks, 0, device) if self.chunks else None
        history_audio = History(self.chunks, 1, device) if self.chunks else None
        history_frames = 0 if history_video is None else history_video.tokens // (height * width)
        history_rope = video_rotary([(history_frames, height, width)], 0, m.head_dim, device, "exp2")
        video_rope = video_rotary([(frames, height, width)], history_frames, m.head_dim, device, "exp2")
        audio_kv, raw_audio = m.audio_conditions(audio_features, caption_kv, history_audio, device)
        dtype = m.model_dtype()
        if prefill:
            video = head_latent[0, :, 0].flatten(1).T.to(device, dtype)
            _, new_video = m.velocity(video, 0, reference_kv, audio_kv, caption_kv, history_video, video_rope,
                                      history_rope, write=True)
            output = head_latent.to(dtype).float()
        else:
            noise = torch.randn((frames * height * width, m.video_channels), generator=self.generator,
                                device="cpu", dtype=torch.float32)
            video = noise.to(device, dtype).float()
            clean_sink = self.chunk_index < m.sink_chunks
            new_video = None
            for step in range(len(m.timesteps) - 1, 0, -1):
                s, t = m.timesteps[step - 1], m.timesteps[step]
                velocity, saved = m.velocity(video.to(dtype), step, reference_kv, audio_kv, caption_kv, history_video,
                                             video_rope, history_rope, write=not clean_sink and step == 1)
                if saved:
                    new_video = saved
                video = video + velocity * (s - t)
                if progress is not None:
                    progress()
            video = video.to(dtype)
            if clean_sink:
                _, new_video = m.velocity(video, 0, reference_kv, audio_kv, caption_kv, history_video, video_rope,
                                          history_rope, write=True)
            output = video.float().reshape(frames, height, width, m.video_channels).permute(3, 0, 1, 2).unsqueeze(0)
        self.chunks.append((_store(new_video, self.storage), _store(raw_audio, self.storage)))
        if len(self.chunks) > m.sink_chunks + m.window_chunks:
            self.chunks = self.chunks[:m.sink_chunks] + self.chunks[-m.window_chunks:]
        self.chunk_index += 1
        return output.contiguous()


# ----------------------------------------------------------------------------------------------- refiner

def _refiner_norm(x):
    value = x.float()
    return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)


def refiner_affine(x, modulation, residual=None, selector=None):
    """bf16(rms(x) * modulation) (+ bf16(residual + that)); modulation [H] or [2, H] picked per token."""
    if selector is not None:
        modulation = modulation[selector]
    delta = (_refiner_norm(x) * modulation.float()).to(torch.bfloat16)
    if residual is None:
        return delta
    return (residual.float() + delta.float()).to(torch.bfloat16)


class RefinerRMSNorm(nn.Module):
    def __init__(self, width, dtype=None, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width, dtype=dtype, device=device), requires_grad=False)

    def forward(self, x):
        return (_refiner_norm(x) * self.weight.to(device=x.device, dtype=torch.float32)).to(x.dtype)


class RefinerAttention(nn.Module):
    def __init__(self, hidden, heads, dtype=None, device=None, operations=None):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        lin = lambda i, o: operations.Linear(i, o, bias=False, dtype=dtype, device=device)  # noqa: E731
        self.x_qkv, self.x_proj = lin(hidden, 3 * hidden), lin(hidden, hidden)
        self.a_qkv, self.a_proj = lin(hidden, 3 * hidden), lin(hidden, hidden)
        norm = lambda: RefinerRMSNorm(self.head_dim, dtype=dtype, device=device)  # noqa: E731
        self.q_layernorm, self.k_layernorm = norm(), norm()
        self.a_q_layernorm, self.a_k_layernorm = norm(), norm()

    def forward(self, video, audio, video_rope, audio_rope):
        shape = (self.heads, 3, self.head_dim)
        q, k, v = self.x_qkv(video).unflatten(-1, shape).unbind(-2)
        q = apply_rotary(self.q_layernorm(q.float()), video_rope, torch.bfloat16)
        k = apply_rotary(self.k_layernorm(k.float()), video_rope, torch.bfloat16)
        aq, ak, av = self.a_qkv(audio).unflatten(-1, shape).unbind(-2)
        aq = apply_rotary(self.a_q_layernorm(aq.float()), audio_rope, torch.bfloat16)
        ak = apply_rotary(self.a_k_layernorm(ak.float()), audio_rope, torch.bfloat16)
        q = torch.cat((q, aq)).flatten(1)
        k = torch.cat((k, ak)).flatten(1)
        v = torch.cat((v, av)).flatten(1)
        out = attention(q, k, v, self.heads)
        n = video.shape[0]
        return self.x_proj(out[:n]), self.a_proj(out[n:])


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, dtype=None, device=None, operations=None):
        super().__init__()
        self.self_attention = RefinerAttention(hidden, heads, dtype, device, operations)
        self.x_mlp = GatedMLP(hidden, ffn, dtype, device, operations)
        self.a_mlp = GatedMLP(hidden, ffn, dtype, device, operations)
        self.x_modulation = nn.Parameter(torch.empty(2, 4, hidden, dtype=torch.float32, device=device), requires_grad=False)
        self.a_modulation = nn.Parameter(torch.empty(4, hidden, dtype=torch.float32, device=device), requires_grad=False)

    def forward(self, video, audio, selector, video_rope, audio_rope):
        xs, xg, xms, xmg = self.x_modulation.to(video.device).unbind(1)
        aas, ag, ams, amg = self.a_modulation.to(video.device).unbind(0)
        vx, ax = self.self_attention(refiner_affine(video, xs, selector=selector), refiner_affine(audio, aas),
                                     video_rope, audio_rope)
        video = refiner_affine(vx, xg, video, selector)
        video = refiner_affine(self.x_mlp(refiner_affine(video, xms, selector=selector)), xmg, video, selector)
        audio = refiner_affine(ax, ag, audio)
        audio = refiner_affine(self.a_mlp(refiner_affine(audio, ams)), amg, audio)
        return video, audio


class UpscaleBlock(nn.Module):
    def __init__(self, channels, device=None, operations=None):
        super().__init__()
        f32 = torch.float32
        self.conv1 = operations.Conv3d(channels, channels, 3, padding=1, dtype=f32, device=device)
        self.norm1 = operations.GroupNorm(32, channels, dtype=f32, device=device)
        self.conv2 = operations.Conv3d(channels, channels, 3, padding=1, dtype=f32, device=device)
        self.norm2 = operations.GroupNorm(32, channels, dtype=f32, device=device)

    def forward(self, x):
        hidden = F.silu(self.norm1(self.conv1(x)))
        return F.silu(x + self.norm2(self.conv2(hidden)))


class LatentUpscaler(nn.Module):
    """Learned 2x spatial latent upscaler (FP32)."""

    def __init__(self, in_channels, channels, blocks, device=None, operations=None):
        super().__init__()
        f32 = torch.float32
        self.initial_conv = operations.Conv3d(in_channels, channels, 3, padding=1, dtype=f32, device=device)
        self.initial_norm = operations.GroupNorm(32, channels, dtype=f32, device=device)
        self.res_blocks = nn.ModuleList(UpscaleBlock(channels, device, operations) for _ in range(blocks))
        self.upsampler = nn.Module()
        self.upsampler.conv = operations.Conv2d(channels, 4 * channels, 3, padding=1, dtype=f32, device=device)
        self.post_upsample_res_blocks = nn.ModuleList(UpscaleBlock(channels, device, operations) for _ in range(blocks))
        self.final_conv = operations.Conv3d(channels, in_channels, 3, padding=1, dtype=f32, device=device)

    def forward(self, x):
        batch, _, frames, _, _ = x.shape
        hidden = F.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = F.pixel_shuffle(self.upsampler.conv(hidden.transpose(1, 2).flatten(0, 1)), 2)
        hidden = hidden.unflatten(0, (batch, frames)).transpose(1, 2)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = F.interpolate(x.transpose(1, 2).flatten(0, 1), size=hidden.shape[-2:], mode="bilinear", align_corners=False)
        return self.final_conv(hidden) + skip.unflatten(0, (batch, frames)).transpose(1, 2)


class ViduS3Refiner(nn.Module):
    """Vidu S3 Avatar refiner: learned 2x latent upscaler + one t=0.5 step with joint video/DAC attention."""

    def __init__(self, hidden_size=4096, num_attention_heads=32, num_layers=24, ffn_hidden_size=10880,
                 video_channels=48, dac_channels=64, upscaler_channels=256, upscaler_blocks=4,
                 rope_interpolate_factor=25 / 3, dtype=None, device=None, operations=None, **kwargs):
        super().__init__()
        ops = operations
        self.dtype = dtype
        self.hidden, self.heads = hidden_size, num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        self.video_channels = video_channels
        self.rope_interpolate_factor = float(rope_interpolate_factor)
        self.patch_embed = nn.Sequential(ops.Linear(video_channels, hidden_size, dtype=dtype, device=device),
                                         RefinerRMSNorm(hidden_size, dtype=dtype, device=device))
        self.a_embed = nn.Sequential(ops.Linear(dac_channels, hidden_size, dtype=dtype, device=device),
                                     RefinerRMSNorm(hidden_size, dtype=dtype, device=device))
        self.vidu_blocks = nn.ModuleList(
            RefinerBlock(hidden_size, num_attention_heads, ffn_hidden_size, dtype, device, ops) for _ in range(num_layers))
        self.final_layer = nn.Module()
        self.final_layer.linear = ops.Linear(hidden_size, video_channels, dtype=dtype, device=device)
        self.final_layer.scale = nn.Parameter(torch.empty(2, hidden_size, dtype=torch.float32, device=device),
                                              requires_grad=False)
        self.upscaler = LatentUpscaler(video_channels, upscaler_channels, upscaler_blocks, device, ops)

    def velocity(self, state, audio_ref):
        """state [1, 48, F, H, W] fp32 (frame 0 = clean prefix), audio_ref [1, 64, n] -> velocity fp32."""
        _, _, frames, height, width = state.shape
        device = state.device
        video_rope = video_rotary(((frames, height, width),), 0, self.head_dim, device, "exp")
        audio_rope = temporal_rotary(0, audio_ref.shape[-1], self.head_dim // 4, device, "exp", self.rope_interpolate_factor)
        selector = (torch.arange(frames, device=device) >= 1).repeat_interleave(height * width).long()
        video = self.patch_embed(state[0].permute(1, 2, 3, 0).flatten(0, 2).to(torch.bfloat16))
        audio = self.a_embed(audio_ref[0].T.to(device, torch.bfloat16))
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_rope, audio_rope)
        scale = self.final_layer.scale.to(device)[selector]
        velocity = self.final_layer.linear((_refiner_norm(video) * scale).to(torch.bfloat16))
        return velocity.float().reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0)


def refiner_noise(seed, frame_index, shape, device):
    key = f"astra-windowed-refiner-v1:{seed}:{frame_index}".encode("ascii")
    noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2 ** 63
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)


class RefinerState:
    """Windowed refinement: [prev LR frame | 3 new LR frames] -> 2x, prefix = HR feedback latent."""

    def __init__(self, model: ViduS3Refiner, seed):
        self.model, self.seed = model, int(seed)
        self.previous_lr = self.dac_tail = None
        self.next_start = 0

    def step(self, window, dac, reference):
        """window [1,48,F,h,w] LR (first call: head + 1-3 frames), dac [1,64,25*body/3], reference HR [1,48,1,2h,2w]."""
        m = self.model
        device = reference.device
        first = self.previous_lr is None
        frames = window.shape[2]
        video = window.to(device, torch.float32)
        x = video if first else torch.cat((self.previous_lr, video), dim=2)
        audio = dac.to(device, torch.bfloat16)
        audio_in = audio if self.dac_tail is None else torch.cat((self.dac_tail, audio), dim=-1)
        first_new = self.next_start + int(first)
        state = m.upscaler(x)
        state[:, :, :1] = reference.to(device, torch.float32)
        new = state[:, :, 1:]
        for offset in range(new.shape[2]):
            frame = new[0, :, offset]
            frame.copy_(0.5 * frame + 0.5 * refiner_noise(self.seed, first_new + offset, frame.shape, device))
        velocity = m.velocity(state, audio_in)
        new.sub_(0.5 * velocity[:, :, 1:])
        self.previous_lr = video[:, :, -1:].clone()
        self.dac_tail = audio[..., -2:].clone()
        self.next_start += frames
        return state if first else new


# ----------------------------------------------------------------------------------------------- T5Gemma 9B encoder

class GemmaRMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6, dtype=None, device=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(width, dtype=dtype, device=device), requires_grad=False)

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + self.eps)
        return (value * (1.0 + self.weight.to(device=x.device, dtype=torch.float32))).type_as(x)


class T5GemmaLayer(nn.Module):
    def __init__(self, cfg, dtype=None, device=None, operations=None):
        super().__init__()
        hidden, heads, kv_heads, head_dim = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        lin = lambda i, o: operations.Linear(i, o, bias=False, dtype=dtype, device=device)  # noqa: E731
        self.self_attn = nn.Module()
        self.self_attn.q_proj, self.self_attn.k_proj = lin(hidden, heads * head_dim), lin(hidden, kv_heads * head_dim)
        self.self_attn.v_proj, self.self_attn.o_proj = lin(hidden, kv_heads * head_dim), lin(heads * head_dim, hidden)
        self.mlp = nn.Module()
        self.mlp.gate_proj, self.mlp.up_proj = lin(hidden, cfg["intermediate_size"]), lin(hidden, cfg["intermediate_size"])
        self.mlp.down_proj = lin(cfg["intermediate_size"], hidden)
        norm = lambda: GemmaRMSNorm(hidden, cfg["rms_norm_eps"], dtype, device)  # noqa: E731
        self.pre_self_attn_layernorm, self.post_self_attn_layernorm = norm(), norm()
        self.pre_feedforward_layernorm, self.post_feedforward_layernorm = norm(), norm()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.scaling = cfg["query_pre_attn_scalar"] ** -0.5

    def forward(self, x, cos, sin):
        n = x.shape[0]
        h = self.pre_self_attn_layernorm(x)
        a = self.self_attn
        q = a.q_proj(h).view(n, self.heads, self.head_dim).transpose(0, 1)
        k = a.k_proj(h).view(n, self.kv_heads, self.head_dim).transpose(0, 1)
        v = a.v_proj(h).view(n, self.kv_heads, self.head_dim).transpose(0, 1)
        rot = lambda t: torch.cat((-t[..., self.head_dim // 2:], t[..., :self.head_dim // 2]), dim=-1)  # noqa: E731
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        groups = self.heads // self.kv_heads
        k, v = k.repeat_interleave(groups, dim=0), v.repeat_interleave(groups, dim=0)
        # The official runtime used Transformers' SDPA path, which skips Gemma's logit soft-capping.
        out = F.scaled_dot_product_attention(q[None], k[None], v[None], scale=self.scaling)[0]
        h = a.o_proj(out.transpose(0, 1).reshape(n, -1))
        x = x + self.post_self_attn_layernorm(h)
        h = self.pre_feedforward_layernorm(x)
        m = self.mlp
        h = m.down_proj(F.gelu(m.gate_proj(h), approximate="tanh") * m.up_proj(h))
        return x + self.post_feedforward_layernorm(h)


T5GEMMA_9B = {"hidden_size": 3584, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 256,
              "intermediate_size": 14336, "num_hidden_layers": 42, "rms_norm_eps": 1e-6, "query_pre_attn_scalar": 256,
              "rope_theta": 10000.0, "vocab_size": 256000}


class T5GemmaEncoder(nn.Module):
    """Encoder half of google/t5gemma-9b-9b-prefixlm-it (bidirectional Gemma 2 layers)."""

    def __init__(self, config=None, dtype=None, device=None, operations=None):
        super().__init__()
        cfg = dict(T5GEMMA_9B, **(config or {}))
        self.cfg, self.dtype = cfg, dtype
        self.encoder = nn.Module()
        self.encoder.embed_tokens = operations.Embedding(cfg["vocab_size"], cfg["hidden_size"], dtype=dtype, device=device)
        self.encoder.layers = nn.ModuleList(T5GemmaLayer(cfg, dtype, device, operations) for _ in range(cfg["num_hidden_layers"]))
        self.encoder.norm = GemmaRMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"], dtype, device)

    def forward(self, input_ids):
        """input_ids [T] long -> last hidden state [T, 3584] (model dtype)."""
        cfg = self.cfg
        x = self.encoder.embed_tokens(input_ids, out_dtype=self.dtype)
        x = x * torch.tensor(cfg["hidden_size"] ** 0.5, dtype=x.dtype)
        head_dim = cfg["head_dim"]
        inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=x.device).float() / head_dim))
        freqs = torch.arange(x.shape[0], device=x.device).float()[:, None] * inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(x.dtype)[None], emb.sin().to(x.dtype)[None]
        for layer in self.encoder.layers:
            x = layer(x, cos, sin)
        return self.encoder.norm(x)


# ----------------------------------------------------------------------------------------------- DAC audio encoder

def _snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1), requires_grad=False)

    def forward(self, x):
        return _snake(x, self.alpha)


class _DACResidual(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(Snake1d(dim), nn.Conv1d(dim, dim, 7, dilation=dilation, padding=pad),
                                   Snake1d(dim), nn.Conv1d(dim, dim, 1))

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class _DACEncoderBlock(nn.Module):
    def __init__(self, dim, stride):
        super().__init__()
        self.block = nn.Sequential(_DACResidual(dim // 2, 1), _DACResidual(dim // 2, 3), _DACResidual(dim // 2, 9),
                                   Snake1d(dim // 2),
                                   nn.Conv1d(dim // 2, dim, 2 * stride, stride=stride, padding=math.ceil(stride / 2)))

    def forward(self, x):
        return self.block(x)


class DACAudioEncoder(nn.Module):
    """48 kHz stereo DAC encoder (weight norm folded) -> normalized 64-channel latents at 50 Hz."""

    def __init__(self, in_channels=2, latent_dim=128, d_model=128, strides=(4, 5, 6, 8), out_dim=64):
        super().__init__()
        self.encoder = nn.Module()
        blocks = [nn.Conv1d(in_channels, d_model, 7, padding=3)]
        width = d_model
        for stride in strides:
            width *= 2
            blocks.append(_DACEncoderBlock(width, stride))
        blocks += [Snake1d(width), nn.Conv1d(width, width, 3, padding=1)]
        self.encoder.block = nn.Sequential(*blocks)
        self.proj_out = nn.Conv1d(width, latent_dim, 1)
        self.out_dim = out_dim
        self.register_buffer("latents_mean", torch.zeros(out_dim))
        self.register_buffer("latents_std", torch.ones(out_dim))
        self.downsampling_ratio = math.prod(strides)

    def forward(self, audio):
        """audio [B, 2, L] fp32 at 48 kHz -> [B, 64, L/960] normalized latents."""
        latents = self.proj_out(self.encoder.block(audio)).chunk(2, dim=1)[0]
        return (latents - self.latents_mean.view(1, -1, 1)) / self.latents_std.view(1, -1, 1)

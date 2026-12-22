"""SenseNova Realita streaming engine on ComfyUI's native MiniMax H3 model.

Realita (https://github.com/OpenSenseNova/SenseNova-Realita) is a block-causal
MiniMax H3 Ref2VA finetune. Every chunk of 5 video latents (17 frames) and its
40 Hz audio latents is denoised in 4 steps while it attends to cached keys and
values of the global prompt, the reference picture / voice, the active motion
prompt and a short clean history; one more clean pass then adds the finished
chunk to that history. The history has a constant size, so the length of a
video is not limited by VRAM.

This module holds the parts without a node interface:

* StreamPlan   - chunk borders, rolling RoPE positions and the history policy;
* HistorySlab  - per-layer INT8 ConvRot (or BF16) K/V rows in fixed slots, on
                 the GPU or in pinned RAM with one layer of read-ahead;
* RealitaRun   - prefill, denoise and commit passes through the core H3 blocks;
* LatentTape / StreamVideoDecoder - decode finished frames as they appear.

Keys are cached before RoPE because the positions of the history move with the
current chunk. The chunk policy follows sensenova_realita/streaming.py and
kv_cache.py; storing the rows as INT8 follows ComfyUI pull request 18366.
"""

from __future__ import annotations

import bisect
import itertools
import math
import time

import psutil
import torch

import comfy.model_management as mm
import comfy.model_prefetch
import comfy.quant_ops

try:  # ComfyUI without MiniMax H3 support still imports the package
    from comfy.ldm.minimax import model as h3
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    from comfy.ldm.wan.model_animate2 import quantize_cache
except ImportError:  # pragma: no cover - depends on the ComfyUI version
    h3 = None

from .h3_streaming_nodes import IncrementalH3Decoder

FPS = 24
AUDIO_RATE = 40
CHUNK_LATENTS = 5
READ_ROWS = 2048
CHUNK_FRAMES = 17
TAIL_FRAMES = 5
LATEST_CHUNKS = 2          # full history: the previous chunk
AUDIO_LATEST_CHUNKS = 7    # audio-only history: the chunks before it
ROPE_MAX_OFFSET = 7
PROMPT_ORIGIN = 20480
MEDIA_ORIGIN = 30000
REFERENCE_T = 0.999        # noise level of the reference picture
VIDEO_SHIFT = 5.0
AUDIO_SHIFT = 3.0
STEPS = 4
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def align_frames(frames):
    """Smallest 17k + 5 frame count that covers `frames`, at least one full chunk."""
    chunks = max(1, math.ceil((int(frames) - TAIL_FRAMES) / CHUNK_FRAMES))
    return chunks * CHUNK_FRAMES + TAIL_FRAMES


def video_latents(frames):
    return (frames - TAIL_FRAMES) // CHUNK_FRAMES * CHUNK_LATENTS + 2


def audio_latents(frames):
    return round(frames / FPS * AUDIO_RATE)


def latent_times(count):
    """Start of every video latent on the 40 Hz time axis."""
    spans = [FRAME_RESCALE * FRAME_PER_TOKEN[i % 5] for i in range(count)]
    return list(itertools.accumulate(spans[:-1], initial=0.0))


def ceil_boundary(value):
    nearest = round(value)
    return nearest if math.isclose(value, nearest, rel_tol=0.0, abs_tol=1e-9) else math.ceil(value)


def build_chunks(latent_t, audio_t):
    """(video start, video stop, audio start, audio stop) of every chunk."""
    times = latent_times(latent_t)
    chunks, f0, a0 = [], 0, 0
    while f0 < latent_t:
        f1 = min(f0 + CHUNK_LATENTS, latent_t)
        a1 = audio_t if f1 == latent_t else min(ceil_boundary(times[f1]), audio_t)
        chunks.append((f0, f1, a0, a1))
        f0, a0 = f1, a1
    return chunks


def shifted_sigmas(steps, shift):
    base = [1.0 - i / steps for i in range(steps + 1)]
    return [shift * s / (1.0 + (shift - 1.0) * s) for s in base]


class StreamPlan:
    """Chunk positions and history policy for one video.

    segment_starts: the chunk every motion prompt starts at, first one 0.
    sound_from: how far back a chunk hears. "always": over the prompt switches, the official rule. "anchor": from the chunk before its
    segment. "segment": its own segment. When Realita speaks by itself it takes the speech of the segment before for words of the new
    one that are already said, and leaves them out.
    """

    def __init__(self, latent_t, lat_h, lat_w, audio_t, segment_starts=(0,), sound_from="always"):
        self.sound_from = sound_from
        starts = [int(s) for s in segment_starts]
        self.chunks = build_chunks(latent_t, audio_t)
        if starts != sorted(set(starts)) or not starts or starts[0] != 0 or starts[-1] >= len(self.chunks):
            raise ValueError(f"motion prompts must start at rising chunk numbers from 0 to {len(self.chunks) - 1}, got {starts}")
        self.segment_starts = starts
        self.frame, self.w_grid = h3._frame_grid(lat_h, lat_w)
        self.frame_rows = self.frame.shape[0]
        self.times = [MEDIA_ORIGIN + t for t in latent_times(latent_t)]

    def __len__(self):
        return len(self.chunks)

    def shorten(self, segment, count):
        """Leave out the last `count` chunks of a segment that is not the last one; everything after it moves forward."""
        frames = (len(self.chunks) - 1 - count) * CHUNK_FRAMES + TAIL_FRAMES  # the tail is a chunk of its own
        self.chunks = build_chunks(video_latents(frames), audio_latents(frames))
        self.segment_starts = [s - count if i > segment else s for i, s in enumerate(self.segment_starts)]

    def segment(self, chunk):
        return bisect.bisect_right(self.segment_starts, chunk) - 1

    def sink(self, segment):
        # every motion prompt is anchored on one clean chunk: the first one, then the chunk before each switch
        return max(self.segment_starts[segment] - 1, 0)

    def rows(self, chunk):
        """(video rows, audio rows)"""
        f0, f1, a0, a1 = self.chunks[chunk]
        return (f1 - f0) * self.frame_rows, 2 * (a1 - a0)

    def _time(self, chunk):
        return self.times[self.chunks[chunk][0]]

    def shift(self, chunk, current):
        """Time offset of `chunk` as seen from chunk `current`."""
        origin = self.sink(self.segment(current))
        shift = self._time(0) - self._time(origin)
        if chunk != origin and current - origin > ROPE_MAX_OFFSET:
            # past the trained window the current chunk stays in the last slot and the history slides with it
            shift += self._time(origin + ROPE_MAX_OFFSET) - self._time(current)
        return shift

    def positions(self, kind, chunk, current):
        f0, f1, a0, a1 = self.chunks[chunk]
        if kind == "video":
            grid = torch.empty(f1 - f0, self.frame_rows, 3, dtype=torch.float64)
            grid[:, :, 0] = torch.tensor(self.times[f0:f1], dtype=torch.float64)[:, None]
            grid[:, :, 1:] = self.frame[None]
            grid = grid.reshape(-1, 3)
        else:
            grid = h3._audio_grid(MEDIA_ORIGIN + a0, a1 - a0, float(self.w_grid[0]), float(self.w_grid[-1]))
        grid[:, 0] += self.shift(chunk, current)
        return grid

    def full_history(self, chunk):
        sink = self.sink(self.segment(chunk))
        return ({sink} if sink < chunk else set()) | set(range(max(0, chunk - LATEST_CHUNKS + 1), chunk))

    def audio_history(self, chunk):
        return set(range(max(0, chunk - AUDIO_LATEST_CHUNKS + 1), chunk))

    def history(self, chunk):
        """Committed (kind, chunk) entries that `chunk` attends to."""
        segment = self.segment(chunk)
        if chunk == self.segment_starts[segment]:
            sink = self.sink(segment)  # a prompt switch starts over from its anchor
            keys = [("video", sink), ("audio", sink)] if sink < chunk else []
        else:
            full = self.full_history(chunk)
            keys = [(kind, i) for i in sorted(full | self.audio_history(chunk)) for kind in ("video", "audio") if kind == "audio" or i in full]
        first = {"always": 0, "anchor": self.sink(segment), "segment": self.segment_starts[segment]}[self.sound_from]
        return [(kind, i) for kind, i in keys if kind == "video" or i >= first and self.chunks[i][3] > self.chunks[i][2]]

    def keeps(self, chunk, key):
        """Whether an entry is still needed after `chunk` was committed."""
        kind, i = key
        return i in self.full_history(chunk + 1) or (kind == "audio" and i in self.audio_history(chunk + 1))

    def slot_sizes(self):
        """{kind: (slots, rows per slot)} the committed chunks need at once."""
        committed = [self.rows(i) for i in range(len(self.chunks) - 1)]  # the last chunk is never committed
        if not committed:
            return {"video": (0, 0), "audio": (0, 0)}
        return {"video": (min(LATEST_CHUNKS, len(committed)), max(v for v, _ in committed)),
                "audio": (min(AUDIO_LATEST_CHUNKS, len(committed)), max(a for _, a in committed))}


# ---------------------------------------------------------------------------
# K/V history
# ---------------------------------------------------------------------------

def slab_rows(plan, fixed_rows, prompt_rows):
    sizes = plan.slot_sizes()
    return fixed_rows + prompt_rows + sum(count * rows for count, rows in sizes.values())


def slab_bytes(rows, layers, heads, head_dim, dtype="int8"):
    per_row = heads * (head_dim + 4) if dtype == "int8" else heads * head_dim * 2
    return 2 * layers * rows * per_row


def pin_history(tensors):
    """Page-lock the RAM history so that its copies run next to the compute; returns [(unpin function, tensor)].

    With --disable-pinned-memory (our launchers) ComfyUI pins nothing and every copy of the history would block the
    compute. That switch is about model weights, which stay pinned for the whole session. This block is locked here
    for one run only, within a part of the RAM (Windows allows about half). What does not fit works unpinned.
    """
    pinned = []
    if mm.MAX_PINNED_MEMORY > 0:
        for t in tensors:
            if mm.pin_memory(t):
                pinned.append((mm.unpin_memory, t))
        return pinned
    ram = psutil.virtual_memory()
    budget = min(ram.total * 0.4, ram.available - 4 * 1024 ** 3)
    for t in tensors:
        budget -= t.nbytes
        if budget < 0:
            break
        if torch.cuda.cudart().cudaHostRegister(t.data_ptr(), t.nbytes, 1) != 0:
            mm.discard_cuda_async_error()
            break
        pinned.append((_unpin, t))
    return pinned


def trim_pool(device, spare=1.5):
    """Give unused memory of PyTorch's pool back when the card is nearly full; True when it did.

    When a card runs over, Windows moves GPU memory to shared RAM and every pass takes several times as long.
    """
    if device.type != "cuda" or torch.cuda.mem_get_info(device)[0] > spare * 1024 ** 3:
        return False
    if torch.cuda.memory_reserved(device) - torch.cuda.max_memory_allocated(device) < 0.5 * 1024 ** 3:
        return False  # the pool holds what the next pass needs again
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return True


def _unpin(t):
    if torch.cuda.cudart().cudaHostUnregister(t.data_ptr()) != 0:
        mm.discard_cuda_async_error()


class HistorySlab:
    """All cached K/V rows of one stream, one contiguous block per layer.

    Row order: fixed conditions | motion prompt | video slots | audio slots.
    Attention does not depend on the order of its keys, so entries are read in
    slot order and the caller builds the positions in the same order.
    """

    def __init__(self, plan, fixed_rows, prompt_rows, layers, heads, head_dim, device, dtype="int8", offload=False, compute_dtype=torch.bfloat16):
        self.plan = plan
        self.layers, self.heads, self.head_dim = layers, heads, head_dim
        self.device, self.compute_dtype = torch.device(device), compute_dtype
        self.int8 = dtype == "int8"
        self.offload = bool(offload)
        self.prompt_start = fixed_rows
        self.entries = {}  # key -> (first row, rows)
        self.free = {}
        row = fixed_rows + prompt_rows
        for kind, (count, rows) in plan.slot_sizes().items():
            self.free[kind] = [row + i * rows for i in reversed(range(count))]
            if kind == "audio":
                self.audio_rows = (row, row + count * rows)
            row += count * rows
        self.rows = row
        self.params = None
        self.pinned = []
        self.staging = None
        self.pending = {}
        self.stream = None
        self.outgoing = None  # rows on their way to RAM: two fixed buffers, used in turn
        self.sent = [None, None]  # event of the last copy out of each
        self.out_layer, self.out_row = None, 0
        with comfy.model_prefetch.pause_malloc_graph():
            store = "cpu" if self.offload else self.device
            self.store = [self._allocate(store, self.rows) for _ in range(layers)]
            if self.offload:
                if self.device.type == "cuda":
                    self.pinned = pin_history(t for block in self.store for t in block)
                    self.staging = [self._allocate(self.device, self.rows) for _ in range(2)]
                    written = max(fixed_rows, prompt_rows, sum(size for _, size in plan.slot_sizes().values()))
                    self.outgoing = [self._allocate(self.device, written) for _ in range(2)]
                    self.stream = torch.cuda.Stream(device=self.device)

    def _allocate(self, device, rows):
        rows *= self.heads
        if self.int8:
            return (torch.empty((2, rows, self.head_dim), dtype=torch.int8, device=device), torch.empty((2, rows, 1), dtype=torch.float32, device=device))
        return (torch.empty((2, rows, self.head_dim), dtype=self.compute_dtype, device=device),)

    @property
    def bytes(self):
        return self.layers * sum(t.numel() * t.element_size() for t in self.store[0])

    # -- bookkeeping -------------------------------------------------------

    def add_fixed(self, key, first, rows):
        self.entries[key] = (first, rows)
        return self.entries[key]

    def claim(self, kind, chunk, rows):
        """Slot for a chunk being committed; entries the next chunk does not need make room."""
        for old in [k for k in self.entries if k[0] in ("video", "audio") and k[1] < chunk and not self.plan.keeps(chunk, k)]:
            self.free[old[0]].append(self.entries.pop(old)[0])
        self.entries[(kind, chunk)] = (self.free[kind].pop(), rows)
        return self.entries[(kind, chunk)]

    def order(self, keys):
        """Keys sorted by row, and the row ranges they cover merged into runs."""
        keys = sorted(keys, key=lambda k: self.entries[k][0])
        runs = []
        for key in keys:
            first, rows = self.entries[key]
            if runs and runs[-1][1] == first:
                runs[-1][1] = first + rows
            else:
                runs.append([first, first + rows])
        return keys, runs

    def snapshot(self):
        """State at the start of a part. The picture rows that the part needs (its anchor) stay in place until its last chunk is
        committed, so only the few audio rows are copied."""
        self.reset_prefetch()
        a, b = (row * self.heads for row in self.audio_rows)
        return dict(self.entries), {kind: list(rows) for kind, rows in self.free.items()}, [[t[:, a:b].to("cpu", copy=True) for t in block] for block in self.store]

    def restore(self, state):
        self.reset_prefetch()
        entries, free, audio = state
        self.entries, self.free = dict(entries), {kind: list(rows) for kind, rows in free.items()}
        a, b = (row * self.heads for row in self.audio_rows)
        for block, saved in zip(self.store, audio):
            for t, rows in zip(block, saved):
                t[:, a:b].copy_(rows)

    # -- data --------------------------------------------------------------

    def prefetch(self, layer):
        """Start copying one layer's rows to the GPU next to the running compute."""
        if self.staging is None or layer >= self.layers or layer in self.pending:
            return
        target = self.staging[layer % 2]
        # the compute already queued may still read this staging buffer
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for src, dst in zip(self.store[layer], target):
                dst.copy_(src, non_blocking=True)
        self.pending[layer] = target

    def reset_prefetch(self):
        if self.stream is not None:
            self.stream.synchronize()
        self.pending.clear()
        self.out_layer = None

    def _block(self, layer):
        if self.staging is None:
            return self.store[layer]
        self.prefetch(layer)
        block = self.pending.pop(layer)
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        return block

    def read(self, layer, runs, out_k, out_v):
        """Dequantize the row runs of one layer into the front of the K and V work buffers."""
        block = self._block(layer)
        h, d = self.heads, self.head_dim
        for index, out in enumerate((out_k, out_v)):
            at = 0
            # pieces of one size: temporary tensors that change their size with every pass make the memory pool grow
            for r0, r1 in ((a, min(a + READ_ROWS, end)) for start, end in runs for a in range(start, end, READ_ROWS)):
                rows = block[0][index, r0 * h:r1 * h]
                if self.int8:
                    if rows.device != out.device:  # CPU tests
                        rows = rows.to(out.device)
                    params = type(self.params)(**{**self.params.__dict__, "scale": block[1][index, r0 * h:r1 * h].to(out.device), "orig_shape": tuple(rows.shape)})
                    rows = comfy.quant_ops.TensorWiseINT8Layout.dequantize(rows, params)
                out[at:at + r1 - r0].copy_(rows.view(-1, h, d))
                at += r1 - r0

    def write(self, layer, first, k, v):
        """Store K (before RoPE) and V rows [rows, heads, dim] from row `first` on."""
        a, n = first * self.heads, k.shape[0] * self.heads
        target, at = self.store[layer], a
        if self.outgoing is not None:
            # to RAM on the copy stream while the compute goes on. The rows pass through fixed buffers, because the
            # memory pool cannot use tensors again that were handed to another stream (3 GB more per chunk).
            turn, main = layer % 2, torch.cuda.current_stream(self.device)
            if layer != self.out_layer:
                self.out_layer, self.out_row = layer, 0
                if self.sent[turn] is not None:
                    main.wait_event(self.sent[turn])
            target, at = self.outgoing[turn], self.out_row * self.heads
            self.out_row += k.shape[0]
        for index, t in enumerate((k, v)):
            if self.int8:
                data, params = quantize_cache(t.contiguous(), "int8")
                if self.params is None:
                    self.params = params
                scale = params.scale if torch.is_tensor(params.scale) else torch.tensor(params.scale)
                target[1][index, at:at + n].copy_(scale.view(-1, 1).expand(n, 1))
            else:
                data = t.reshape(n, self.head_dim)
            target[0][index, at:at + n].copy_(data)
        if self.outgoing is not None:
            self.stream.wait_stream(main)
            with torch.cuda.stream(self.stream):
                for src, dst in zip(target, self.store[layer]):
                    for index in range(2):
                        dst[index, a:a + n].copy_(src[index, at:at + n], non_blocking=True)
            self.sent[turn] = self.stream.record_event()

    def close(self):
        self.reset_prefetch()
        for unpin, t in self.pinned:
            unpin(t)
        self.pinned, self.store, self.staging, self.outgoing, self.entries = [], [], None, None, {}


# ---------------------------------------------------------------------------
# attention of one pass
# ---------------------------------------------------------------------------

class StreamAttention:
    """Replaces a block's self-attention: queries are the current rows, keys are the cached rows and the current rows."""

    def __init__(self, slab):
        self.slab = slab
        self.block = None
        self.layer = 0
        self.runs = []
        self.prefix = 0
        self.table = None
        self.store = ()  # (first slab row, first current row, rows)
        self.work = None  # K and V of the history and the current rows, one buffer for all passes

    def reserve(self, rows, dtype):
        with comfy.model_prefetch.pause_malloc_graph():
            self.work = torch.empty((2, rows, self.slab.heads, self.slab.head_dim), dtype=dtype, device=self.slab.device)

    def __call__(self, x, rope_freqs=None, transformer_options={}):
        attn = self.block.attn
        ck = comfy.quant_ops.ck
        s, h, d, p = x.shape[0], attn.heads, attn.head_dim, self.prefix
        q, k, v = attn.qkv_proj(x).split(h * d, dim=-1)
        q, k, v = q.view(1, s, h, d), k.view(1, s, h, d), v.view(s, h, d)
        rot = self.table.shape[-3] * 2
        current = self.table[:, p:]
        keys = values = None
        if p:
            if self.work is None or self.work.shape[1] < p + s or self.work.dtype != x.dtype:
                self.reserve(p + s, x.dtype)
            keys, values = self.work[0, :p + s], self.work[1, :p + s]
            self.slab.read(self.layer, self.runs, keys, values)
            self.slab.prefetch(self.layer + 1)
        if self.store:
            q, k = attn.q_norm(q), attn.k_norm(k)
            for first, at, rows in self.store:  # after the read: a new entry may take the slot of one this pass still used
                self.slab.write(self.layer, first, k[0, at:at + rows], v[at:at + rows])
            ck.apply_rope_split_half1_(q[..., :rot], current)
            ck.apply_rope_split_half1_(k[..., :rot], current)
        else:
            qw = mm.cast_to(attn.q_norm.weight, device=x.device)
            kw = mm.cast_to(attn.k_norm.weight, device=x.device)
            ck.rms_rope_split_half_(q, k, current, qw, kw, epsilon=attn.q_norm.eps, rot_dim=rot)
        if p:
            ck.apply_rope_split_half1_(keys[None, :p, :, :rot], self.table[:, :p])
            keys[p:].copy_(k[0])
            values[p:].copy_(v)
            k, v = keys, values
        else:
            k = k[0]
        q, k, v = (AttentionTensorContainer(t.transpose(0, 1).unsqueeze(0)) for t in (q[0], k, v))
        del keys, values
        out = optimized_attention(q, k, v, h, preferred_attention=getattr(attn, "comfy_attention", None), mask=None, skip_reshape=True,
                                  transformer_options=transformer_options)
        return attn.out_proj(out.squeeze(0))


# ---------------------------------------------------------------------------
# one stream
# ---------------------------------------------------------------------------

class RealitaRun:
    """Model passes of one video. All tensors in and out are normalized H3 latents."""

    def __init__(self, patcher, plan, lat_h, lat_w, kv_dtype="int8", kv_offload=False):
        self.patcher = patcher
        self.dm = patcher.model.diffusion_model
        self.device = patcher.load_device
        self.dtype = patcher.model.get_dtype_inference()
        self.plan = plan
        self.lat_h, self.lat_w = lat_h, lat_w
        self.kv_dtype, self.kv_offload = kv_dtype, kv_offload
        self.options = dict(patcher.model_options.get("transformer_options", {}))
        self.options.pop("patches_replace", None)
        self.slab = self.attention = None
        self.prompt = None
        self.fixed_positions = {}
        self.tables = {}
        self.seconds = {"denoise": 0.0, "commit": 0.0, "prefill": 0.0}
        self.passes = self.trims = 0

    # -- conditions --------------------------------------------------------

    def text_rows(self, cond):
        """Refined text states and their modality tags for one encoded prompt."""
        states, extra = cond
        rows = self.dm.preprocess_text_embeds(states.to(device=self.device, dtype=self.dtype))[0].contiguous()
        tags = extra.get("minimax_token_tags")
        tags = torch.ones(rows.shape[0], dtype=torch.long) if tags is None else tags.view(-1).long().cpu()
        if tags.shape[0] != rows.shape[0]:
            raise ValueError("the text tags do not match the text states of the MiniMax H3 encoder")
        return rows, tags

    def start(self, global_cond, prompt_conds, picture, voice=None, noise=None):
        """Create the cache and store the conditions that stay for the whole video.

        picture: reference latent [1, 24, 1, h, w]; voice: reference audio latent [1, 32, 2, T] or None;
        noise: noise of the picture latent, for the model's trained reference noise level.
        """
        dm = self.dm
        self.prompts = [self.text_rows(cond) for cond in prompt_conds]
        text, tags = self.text_rows(global_cond)
        n = text.shape[0]
        lh, lw = picture.shape[3], picture.shape[4]
        rows = h3.patchify_video(picture.float(), dm.patch_size).to(self.device)
        if noise is not None:
            rows = REFERENCE_T * rows + (1.0 - REFERENCE_T) * h3.patchify_video(noise.float(), dm.patch_size).to(self.device)
        parts = [dm.video_patch_proj(rows).to(self.dtype)]
        positions = torch.empty(rows.shape[0], 3, dtype=torch.float64)
        positions[:, 0] = n
        positions[:, 1:] = h3._frame_grid(lh, lw)[0]
        positions = [positions]
        segments = [(0, rows.shape[0], REFERENCE_T, 0)]
        if voice is not None:
            sound = h3.pack_audio(voice.float()).to(self.device)
            parts.append(dm.audio_patch_proj(sound).to(self.dtype))
            positions.append(h3._audio_grid(n + 1, voice.shape[-1], float(self.plan.w_grid[0]), float(self.plan.w_grid[-1])))
            segments.append((rows.shape[0], rows.shape[0] + sound.shape[0], 1.0, 2))
        reference = torch.cat(parts)
        attn = dm.blocks[0].attn
        prompt_rows = max(p.shape[0] for p, _ in self.prompts)
        self.slab = HistorySlab(self.plan, n + reference.shape[0], prompt_rows, len(dm.blocks), attn.heads, attn.head_dim, self.device,
                                self.kv_dtype, self.kv_offload, self.dtype)
        self.attention = StreamAttention(self.slab)
        self.attention.reserve(self.slab.rows + max(sum(self.plan.rows(c)) for c in range(len(self.plan))), self.dtype)
        started = time.perf_counter()
        self._condition(("global", 0), 0, text, self._text_segments(tags), self._text_positions(n, 0), [])
        self._condition(("reference", 0), n, reference, segments, torch.cat(positions), [("global", 0)])
        self.seconds["prefill"] += time.perf_counter() - started

    @staticmethod
    def _text_positions(n, origin):
        positions = torch.zeros(n, 3, dtype=torch.float64)
        positions[:, 0] = origin + torch.arange(n, dtype=torch.float64)
        return positions

    @staticmethod
    def _text_segments(tags):
        runs, at = [], 0
        for tag, group in itertools.groupby(tags.tolist()):
            n = len(list(group))
            runs.append((at, at + n, 1.0, int(tag)))
            at += n
        return runs

    def _condition(self, key, first, rows, segments, positions, prefix):
        self.fixed_positions[key] = positions
        self.slab.add_fixed(key, first, rows.shape[0])
        self._blocks(rows.clone(), segments, prefix, positions, 0, [(first, 0, rows.shape[0])])

    def use_prompt(self, segment):
        """Cache the motion prompt of a segment in place of the previous one."""
        if self.prompt == segment:
            return
        started = time.perf_counter()
        if self.prompt is not None:
            self.slab.entries.pop(("prompt", self.prompt))
        rows, tags = self.prompts[segment]
        self._condition(("prompt", segment), self.slab.prompt_start, rows, self._text_segments(tags), self._text_positions(rows.shape[0], PROMPT_ORIGIN),
                        [("global", 0), ("reference", 0)])
        self.prompt = segment
        self.tables.clear()
        self.seconds["prefill"] += time.perf_counter() - started

    def snapshot(self, segment):
        """State before the first chunk of a segment; valid until the last chunk of the segment is committed."""
        self.use_prompt(segment)
        return self.slab.snapshot()

    def restore(self, state):
        """Step back to a snapshot, to make the segment again."""
        self.slab.restore(state)
        self.tables.clear()

    # -- passes ------------------------------------------------------------

    def _table(self, keys, positions, current):
        parts = [self.fixed_positions[k] if k in self.fixed_positions else self.plan.positions(k[0], k[1], current) for k in keys]
        return h3.rope_rotation_table(self.dm.rope_freqs(torch.cat(parts + [positions]), self.device), self.dtype)

    def _blocks(self, hidden, segments, prefix, positions, current, store, table_key=None):
        """Run every block; segments: (start, stop, t, modality tag)."""
        attention, slab = self.attention, self.slab
        keys, attention.runs = slab.order(prefix)
        attention.prefix = sum(r1 - r0 for r0, r1 in attention.runs)
        attention.store = store
        table = self.tables.get(table_key) if table_key is not None else None
        if table is None:
            table = self._table(keys, positions, current)
            if table_key is not None:
                self.tables = {table_key: table}
        attention.table = table
        levels = sorted({t for _, _, t, _ in segments})
        mod = [(a, b, levels.index(t) * 3 + tag) for a, b, t, tag in segments]
        t_emb = self.dm._time_embedding(levels, self.device, self.dtype)
        queue = comfy.model_prefetch.make_prefetch_queue(list(self.dm.blocks), self.device, self.options)
        slab.reset_prefetch()
        try:
            for i, block in enumerate(self.dm.blocks):
                comfy.model_prefetch.prefetch_queue_pop(queue, self.device, block, malloc_scope="block")
                self.options["block_index"] = i
                attention.block, attention.layer = block, i
                hidden = block(hidden, t_emb, mod, None, transformer_options=self.options, attention=attention)
            comfy.model_prefetch.prefetch_queue_pop(queue, self.device, None, malloc_scope="block")
        finally:
            attention.block = attention.table = None
            attention.store = ()
        self.passes += 1
        self.trims += trim_pool(self.device)
        return hidden, t_emb, levels

    def _embed(self, video, audio):
        dm = self.dm
        rows = h3.patchify_video(video.float(), dm.patch_size)
        sound = h3.pack_audio(audio.float())
        return torch.cat([dm.video_patch_proj(rows).to(self.dtype), dm.audio_patch_proj(sound).to(self.dtype)]), rows.shape[0]

    def denoise(self, chunk, video, audio, t_video, t_audio):
        """Velocities (toward the clean latent, per unit of falling sigma) of one chunk."""
        self.use_prompt(self.plan.segment(chunk))
        started = time.perf_counter()
        hidden, nv = self._embed(video, audio)
        n = hidden.shape[0]
        positions = torch.cat([self.plan.positions("video", chunk, chunk), self.plan.positions("audio", chunk, chunk)])
        prefix = [("global", 0), ("reference", 0), ("prompt", self.prompt)] + self.plan.history(chunk)
        hidden, t_emb, levels = self._blocks(hidden, [(0, nv, t_video, 0), (nv, n, t_audio, 2)], prefix, positions, chunk, (), table_key=chunk)
        sigma = torch.tensor(1.0 - t_video, dtype=torch.float32, device=self.device)
        v, a = self.dm.final_layer(hidden, t_emb, (0, nv, levels.index(t_video)), (nv, n, levels.index(t_audio)), sigma, None, (None, None))
        frames = video.shape[2]
        v = h3.unpatchify_video(v, frames, self.lat_h // 2, self.lat_w // 2, self.dm.latents_dim, self.dm.patch_size)
        self.seconds["denoise"] += time.perf_counter() - started
        return v, h3.unpack_audio(a)

    def commit(self, chunk, video, audio):
        """Clean pass that adds a finished chunk to the history; it does not see the motion prompt."""
        started = time.perf_counter()
        hidden, nv = self._embed(video, audio)
        n = hidden.shape[0]
        positions = torch.cat([self.plan.positions("video", chunk, chunk), self.plan.positions("audio", chunk, chunk)])
        prefix = [("global", 0), ("reference", 0)] + self.plan.history(chunk)
        # positions and row runs of the prefix are resolved before new entries take over slots
        keys, runs = self.slab.order(prefix)
        table = self._table(keys, positions, chunk)
        saved = {k: self.slab.entries[k] for k in keys}
        store = [(self.slab.claim("video", chunk, nv)[0], 0, nv)]
        if n > nv:
            store.append((self.slab.claim("audio", chunk, n - nv)[0], nv, n - nv))
        self._commit_blocks(hidden, [(0, nv, 1.0, 0), (nv, n, 1.0, 2)], keys, runs, saved, table, store)
        self.tables.clear()
        self.seconds["commit"] += time.perf_counter() - started

    def _commit_blocks(self, hidden, segments, keys, runs, saved, table, store):
        entries = self.slab.entries
        try:
            self.slab.entries = {**entries, **saved}
            self.tables = {"commit": table}
            self._blocks(hidden, segments, keys, None, None, store, table_key="commit")
        finally:
            self.slab.entries = entries

    def close(self):
        if self.slab is not None:
            self.slab.close()
        self.slab = self.attention = None
        self.tables.clear()


# ---------------------------------------------------------------------------
# streaming decode
# ---------------------------------------------------------------------------

class LatentTape:
    """Finished video latents by absolute index; decoded ones are dropped, so long videos keep a small tape."""

    def __init__(self):
        self.start = 0
        self.data = None

    @property
    def stop(self):
        return self.start + (0 if self.data is None else self.data.shape[2])

    def push(self, latent):
        self.data = latent if self.data is None else torch.cat([self.data, latent], dim=2)

    def window(self, a, b):
        return self.data[:, :, a - self.start:b - self.start]

    def drop(self, before):
        if before > self.start:
            self.data = self.data[:, :, before - self.start:].clone()
            self.start = before

    # IncrementalH3Decoder slices its latent as [:, :, a:b] with absolute indices
    def __getitem__(self, index):
        part = index[2]
        a = self.start if part.start is None else part.start
        return self.window(a, min(a + part.stop if part.start is None else part.stop, self.stop))


class StreamVideoDecoder(IncrementalH3Decoder):
    """Decodes from a LatentTape and frees what is no longer needed."""

    def push(self, tape, final=False):
        written = self.decode(tape, tape.stop, final=final)
        tape.drop(min(self.next_chunk * self.stride, tape.stop))
        return written


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def sample_chunk(run, chunk, audio_clean, steps, noise, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT):
    """Denoise one chunk. noise(shape) returns fresh normal noise on the compute device.

    audio_clean: the chunk's latent of a given soundtrack (it stays clean), or None to generate the sound too.
    """
    f0, f1, a0, a1 = run.plan.chunks[chunk]
    video = noise((1, 24, f1 - f0, run.lat_h, run.lat_w))
    audio = noise((1, 32, 2, a1 - a0)) if audio_clean is None else audio_clean
    sv, sa = shifted_sigmas(steps, video_shift), shifted_sigmas(steps, audio_shift)
    for i in range(steps):
        mm.throw_exception_if_processing_interrupted()
        given = audio_clean is not None
        v, a = run.denoise(chunk, video, audio, 1.0 - sv[i], 1.0 if given else 1.0 - sa[i])
        # jump to the clean estimate, then add fresh noise for the next level
        video = video + sv[i] * v
        if sv[i + 1] > 0:
            video = (1.0 - sv[i + 1]) * video + sv[i + 1] * noise(video.shape)
        if not given:
            audio = audio + sa[i] * a
            if sa[i + 1] > 0:
                audio = (1.0 - sa[i + 1]) * audio + sa[i + 1] * noise(audio.shape)
    return video, audio

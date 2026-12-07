# MiniMax H3 on the Tela engine (dense or Spark)

`MiniMax H3 - Tela Engine (Dense / Spark)` (`SECoursesTelaH3`, `tela_h3_nodes.py`, runtime `tela_runtime.py`) renders MiniMax H3
with [Tela](https://github.com/sfumato-ai/tela), a standalone C++/CUDA engine, instead of ComfyUI's PyTorch path. The MiniMax H3
presets carry it behind two switches:

- **Use Tela H3 engine** (a Boolean in the preset): off runs the preset's ComfyUI branch exactly as before; on runs this node. A
  `ComfySwitchNode` picks the branch and evaluates only that one, so with the switch on ComfyUI loads none of its H3 models.
- **Spark** (on the node): Tela's sparse attention. On an RTX A6000 at 832 x 1248, 4 steps, it rendered 20 s per clip second
  against 32 s dense and 44 s for the ComfyUI branch, with the same identity (ArcFace), lip sync (SyncNet) and background stability
  in 30 paired tests. Dense renders every attention block.

Presets without the switch keep ComfyUI's engine because Tela has no equivalent for what they do: Audio Only, Background Replace,
Genjutsu FastH3 and Masked Edit, Long Lip Synch and Streaming, RefMod Builder, Video Upscale, the KJNodes Empty Image preset
(MiniMaxH3PromptWeight conditioning), the Pika H3 Flex presets (context and story windows) and the FastH3 Omni presets (Tela cannot
load the FastH3 Omni checkpoint: its `final_layer.audio_out` head is 1024 wide where H3 has 32).

## What it needs

- Tela itself: on first use the node downloads the pinned release (v0.4.7, about 600 MB, checksum-verified) into
  `ComfyUI/models/tela/v0.4.7`; older version folders can be deleted. Linux and Windows, NVIDIA RTX 30xx/40xx/50xx and RTX A-series/PRO (sm_86, sm_89, sm_120), driver
  with CUDA 12.8+, `ffmpeg` on PATH (the requirements installer provides it). `SECOURSES_TELA_BIN` points to another Tela binary,
  `SECOURSES_TELA_HOME` moves the folder.
- The preset's own checkpoint and LoRAs and its Video VAE `vae/minimax_h3_video_vae_int8_convrot.safetensors` (read from the
  ComfyUI folders, also SwarmUI's through extra_model_paths), plus one file Tela reads that the ComfyUI branch does not use:
  `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (in the SwarmUI model downloader's MiniMax H3 bundle; a
  missing file is named with its download link). Since Tela 0.4.6 the INT8 ConvRot Video VAE file carries the full encoder, so
  the 5.2 GB `minimax_h3_video_vae_fp16.safetensors` is optional; when it is present Tela encodes with it.

Tela reads its models from one folder, as `<folder>/<category>/<file name>` (`diffusion_models`, `loras`, `text_encoders`, `vae`),
so the node links the files it needs into `models/tela/models` (symbolic links, else hard links, else on Windows a folder junction
to the one folder that holds them). On a drive that takes no links at all (exFAT, FAT32, a network share) Tela reads the files in
place when one folder on that drive holds every one of them directly in those subfolders, as ComfyUI's `models` folder does;
otherwise the error names each link's own failure (mklink's message included) and that way out. Inputs and outputs live in
`models/tela/io` (folders older than a day are removed); Tela gets relative paths there.

## VRAM: 8 GB to 96 GB cards

`vram_budget` **auto (like ComfyUI)** (default): when the Tela server starts, ComfyUI's own models are unloaded, the free VRAM
is measured right then (other programs included) and Tela gets it minus ComfyUI's `--vram-headroom` (the launcher sets 1 GB on a
GPU that drives a display, 0.5 GB otherwise) and a 0.5 GB margin. Tela keeps as many DiT blocks resident as fit and streams the
rest from RAM; when one pass would not fit it renders the clip in temporal windows by itself. **tela auto** leaves the plan to
Tela; a size (6 to 48 GB) caps it for a GPU you share. Measured on an RTX A6000 with budgets standing in for smaller cards
(5.2 s lip-sync part at 832 x 1248, INT8 + v1.3 LoRA, Spark, one render each):

| Budget | Peak VRAM | DiT blocks on the GPU | Render |
|---|---|---|---|
| 8 GB | 7.5 GB | 11 of 50, 2 windows | 110 s |
| 12 GB | 11.9 GB | 22 of 50 | 104 s |
| 16 GB | 16.0 GB | 33 of 50 | 105 s |
| 24 GB | 24.1 GB | all 50 | 82 s |
| whole 48 GB card | 24.1 GB | all 50 | 83 s |

Lower RAM: the text encoder and the streamed DiT blocks live in RAM (memory-mapped when RAM is short, which is slower); Tela
0.4.1 fixed two crashes of 32 GB RAM PCs with 12-16 GB GPUs; 0.4.2 loads the models faster with much less host RAM; 0.4.3
fixed Windows host-memory handling and 0.4.7 loads faster on Linux.

When ComfyUI later needs VRAM that does not fit beside a warm Tela server (the same preset with the switch off, another
workflow), the server is stopped first.

## Behaviour

- One warm `tela serve` per ComfyUI process; the next run with the same checkpoint, LoRAs, Spark and schedule starts at once. A
  changed setting restarts it. `after_render`: keep warm (default), free VRAM, or stop server. ComfyUI's Unload Models / Free model
  and node cache also stop it. Cancel in ComfyUI stops the server (a Tela render cannot be aborted otherwise).
- Before a render the node unloads ComfyUI's own models.
- A failure's error text names its error type, the code lines that raised it and the last lines of the Tela server log
  (`models/tela/logs/serve_<pid>.log`), also when the error has no text of its own (SwarmUI shows only this text).
- Inputs: prompt (the final prompt the ComfyUI branch encodes), width, height, frames (0: from the audio length on the 17k+5
  grid), seed or a `RandomNoise` node, first and last frame, audio (forced: the locked soundtrack drives the lips; generate; none),
  reference gallery entries, reference images, a guide video, a LORA_STACK and extra LoRA lines (`file:strength[:fold|branch|ref]`).
- Output: VIDEO (Tela's MP4 at CRF 10, near-lossless, since the preset's slice and save nodes encode it again; Tela 0.4.5
  removed the Video VAE's tile seams), the first frame (or every frame with `decode_frames`),
  AUDIO and a report line.

Tests: `python -m unittest custom_nodes.SECoursesAudioTools.tests.test_tela_h3` from the ComfyUI folder (no GPU; a stand-in
server, `tests/fake_tela_serve.py`).

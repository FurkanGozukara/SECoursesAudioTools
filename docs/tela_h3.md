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
(MiniMaxH3PromptWeight conditioning), the Pika H3 Flex presets (context and story windows) and the FastH3 Omni presets (Tela
loads the FastH3 Omni checkpoint since 0.5.4, but in blind A/B tests on 2026-12-15 at two seeds Tela 0.5.21 rendered it
clearly below ComfyUI: teeth, lip motion and skin texture; MiniMax H3 itself stayed close. Int8 or bf16 DiT, Spark or dense,
f16 attention, SwiGLU quant off and a bf16 VAE decode gave the same result).

## What it needs

- Tela itself: on first use the node downloads the pinned release (v0.5.21, 480 to 630 MB, checksum-verified) into
  `ComfyUI/models/tela/v0.5.21-cu134` or `-cu128`; older version folders and `downloads/v0.4.*` can be deleted. Linux and
  Windows, NVIDIA RTX 30xx/40xx/50xx and RTX A-series/PRO (sm_86, sm_89, sm_120), `ffmpeg` on PATH (the requirements installer
  provides it; Tela gets the same one through `TELA_FFMPEG`). `SECOURSES_TELA_BIN` points to another Tela binary,
  `SECOURSES_TELA_HOME` moves the folder.
- The CUDA build follows the driver, not the installed CUDA toolkit or PyTorch: each build carries its own CUDA runtime and
  cuBLASLt (beside `tela.exe` on Windows, in `lib/` on Linux). A driver that reports CUDA 13 or later (R580+, any 13.x such as
  13.0, 13.2 or 13.4, also 14+) gets the CUDA 13.4 build `cu134`; an older driver with CUDA 12.8+ gets `cu128`.
  `SECOURSES_TELA_CUDA=cu128` (or `cu134`) forces one; if the cu134 build fails to start, the error says so.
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
`models/tela/io` (folders and `io/work` job files older than a day are removed); Tela gets relative paths there
(`--allow-local-paths`). Tela's own cache (prompt encodings, NVFP4 calibrations, spill files when RAM is short) lives in
`models/tela/cache`.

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
fixed Windows host-memory handling and 0.4.7 loads faster on Linux. Tela 0.5 plans the DiT, text encoder and Video VAE streaming
together and spills to disk (`models/tela/cache/spill`) when RAM is short.

When ComfyUI later needs VRAM that does not fit beside a warm Tela server (the same preset with the switch off, another
workflow), the server is stopped first.

## Behaviour

- One warm `tela serve` per ComfyUI process; the next run with the same checkpoint, LoRAs, Spark and schedule starts at once. A
  changed setting restarts it. `after_render`: keep warm (default), free VRAM, or stop server. ComfyUI's Unload Models / Free model
  and node cache also stop it. Cancel in ComfyUI stops the server (a Tela render cannot be aborted otherwise).
- Before a render the node unloads ComfyUI's own models. Renders run as Tela jobs (`/v1/videos`, `/v1/images/generations`);
  ComfyUI's progress bar follows Tela's progress.
- A failure's error text names its error type, the code lines that raised it and the last lines of the Tela server log
  (`models/tela/logs/serve_<pid>.log`), also when the error has no text of its own (SwarmUI shows only this text).
- Inputs: prompt (the final prompt the ComfyUI branch encodes), width, height, frames (0: from the audio length on the 17k+5
  grid), seed or a `RandomNoise` node, first and last frame, audio (forced: the locked soundtrack drives the lips; generate; none),
  reference gallery entries, RefMods (`@refmod1` etc from the Optional RefMods stack or the `refmods` input, sent to Tela via
  `refmod` with any embedded preview passed as `:prompt` so Qwen3-VL sees the subject at 0 ms VAE encode), reference images, guide
  videos (several keep `<Video 1>`, `<Video 2>`; with forced audio a guide's
  soundtrack is muxed in only when there is one guide video, otherwise the audio goes in as its own reference), a LORA_STACK and
  extra LoRA lines (`file:strength[:fold|branch|ref]`).
- Tela takes a reference video as the clip to render again: with one about as long as the output it repeats that video almost
  as it is (34 dB PSNR to it), where ComfyUI builds the prompt's new scene from it (15 dB). Tela 0.4.7 and 0.5.21 behave alike
  (CLI A/B on 2026-12-15: one and two videos, order swapped, 0.5 MP and shorter references). That suits the edit presets
  (Face Swap, Relight, Genjutsu, Image or Video To Video); the References To Video presets' note tells users to keep the switch
  off for a new scene made from reference videos, and SwarmUI (MiniMaxH3References 1.29.1) keeps reference videos on ComfyUI.
- Continuing a batch from 5, 22, 39 or 56 previous frames uses Tela's `--extend ...:soft`: the frames and their audio
  condition frame 0 like ComfyUI's `MiniMaxH3AddGuide` (Tela's default hard lock takes audio only on 39 + 51k frame spans
  and never beside forced audio); 1 frame stays a first frame.
- Samplers: euler, lcm, piflow and Tela 0.5's res_2s, res_multistep, euler_ancestral, er_sde, dpmpp_2m, dpmpp_2m_sde and
  dpmpp_3m_sde. res_multistep, er_sde and the dpmpp samplers keep a step history, which Tela refuses with blended
  windows, so with `window_blend` auto the node passes `--window-blend pin` for them (also covers the windows Tela makes by
  itself when VRAM is short). Spark renders with 4 or fewer steps turn Tela's `--spark-reblock-reuse` off (Tela's advice: windowed few-step
  renders otherwise lose the subject; about 1% slower).
- Output: VIDEO (Tela's MP4 at CRF 10, near-lossless: nodes that cut or merge it encode it again, while the save node keeps
  it as is, so a saved Tela video is about 5x the size of ComfyUI's own CRF 18 file; Tela 0.4.5
  removed the Video VAE's tile seams), the first frame (or every frame with `decode_frames`),
  AUDIO and a report line.

Not wired: Tela's guidance/SLG options, `--dub`, upscalers, ControlNet, dials and output metadata.

Tests: `python -m unittest custom_nodes.SECoursesAudioTools.tests.test_tela_h3` from the ComfyUI folder (no GPU; a stand-in
server, `tests/fake_tela_serve.py`).

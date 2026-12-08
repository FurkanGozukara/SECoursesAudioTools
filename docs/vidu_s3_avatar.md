# Vidu S3 Avatar Mini nodes

A portrait + speech or a song (+ an optional prompt or JSON timeline) to a lip-synced talking or singing video of any
length, 24 FPS. A native ComfyUI port of the official Vidu S3 Avatar Mini inference (shengshu-ai/Vidu-S3, commit 8bbc0e7,
`engine/apps/validate_transformers.py --task avatar --variant mini`): no code or package from the upstream repository is
needed at run time.

## Nodes

| Node | What it does |
|---|---|
| `SEViduS3Loader` | Loads the 19B backbone (`Vidu_S3_Avatar_Mini_INT8_ConvRot.safetensors`) or the 13B 2x refiner (`Vidu_S3_Avatar_Refiner_INT8_ConvRot.safetensors`) as a normal ComfyUI model (LoRA loaders work with it). It uses the classic model patcher: the weights stay on the GPU next to the sampler's own KV cache, and a smaller GPU loads as much as fits. |
| `SEViduS3TextEncoderLoader` | T5Gemma 9B encoder with its tokenizer inside one file (`Vidu_S3_T5Gemma_9B_Encoder_INT8_ConvRot.safetensors`); INT8 weights, BF16 math. |
| `SEViduS3AudioEncoderLoader` | DAC (48 kHz) and wav2vec2 base 960h audio encoders. |
| `SEViduS3PromptEncode` | Encodes a plain prompt (wrapped into the official seven-section prompt, one segment per 3 to 5 s) or a JSON timeline (`[{"time_range": [0, 4.5], "prompt": "..."}]`, used as written). |
| `SEViduS3Inputs` | Joins the SECourses prompt box (gallery profile `vidu_s3_avatar`: up to 3 reference images, + Prompt batches, folder batches; optional when audio and image are connected directly, as in SwarmUI), the soundtrack and the portrait, and adds the speech or singing mouth description. With `auto_describe` on and Qwen3.5 9B connected to `describe_clip` (Load CLIP, type minimax), the model describes the photo (man or woman, hair, glasses, beard, clothes, place, style, framing) and the node writes the detailed per-segment timeline with that description in every segment; the prompt box text becomes the action. A plain template without the photo's description let faces drift (a man's face turned feminine in our A/B). |
| `SEViduS3AvatarSampler` | The whole generation: audio features, 0.5 s backbone chunks (3 Euler steps, KV cache of 2 sink + 5 recent chunks), the 2x refiner fed back with the previous decoded frame, LightVAE or full Wan 2.2 streaming decode, optional CodeFormer mouth enhancement, streaming H.264 export with the original audio, live preview and a JSON report (timings, peak VRAM). |

## Options on the sampler

- **resolution**: official backbone areas 384, 512 (default), 768, 360p to 1080p; the shape follows the portrait, the
  refiner doubles width and height (512 at 2:3 gives 832x1248).
- **vram_saver**: keeps the backbone's KV cache (about 8 GB at 512, 19 GB at 768, 27 GB at 720p) in system RAM and
  copies one layer at a time to the GPU: the same video, and the freed VRAM keeps the model weights resident. Slower at
  512 on a 32 GB GPU; as fast or faster at 768 and above and on GPUs with 24 GB or less (measurements below).
- **refiner_2x**, **light_decoder** (LightVAE or the full Wan 2.2 decoder), **attention** (ComfyUI's selection,
  SageAttention, PyTorch or comfy-kitchen INT8), **audio_start_seconds** / **duration_seconds**, **mouth_enhancement**.

## Files (on huggingface.co/MonsterMMORPG/Wan_GGUF unless named)

| File | Folder | Size |
|---|---|---|
| `Vidu_S3_Avatar_Mini_INT8_ConvRot.safetensors` | diffusion_models | 15.95 GB |
| `Vidu_S3_Avatar_Refiner_INT8_ConvRot.safetensors` | diffusion_models | 9.78 GB |
| `Vidu_S3_T5Gemma_9B_Encoder_INT8_ConvRot.safetensors` | text_encoders | 10.17 GB |
| `Vidu_S3_DAC_Audio_Encoder_FP32.safetensors` | audio_encoders | 351 MB |
| `Vidu_S3_Wav2Vec2_Base_960h_FP32.safetensors` | audio_encoders | 378 MB |
| `Vidu_S3_LightVAE_Decoder.safetensors` | vae | 140 MB |
| `wan2.2_vae.safetensors` | vae/Wan | 1.41 GB |
| `qwen3.5_9b_int8_convrot.safetensors` (Comfy-Org/MOSS-Image, the prompt writer) | text_encoders | 9.08 GB |

## Parity with the official inference

Measured on A6000s against the official code at the same inputs and seed: T5Gemma FP32 exact, wav2vec FP32 1.4 %, refiner
about 1 %, LightVAE decode 43.6 dB. The backbone is chaotic over 28 chunks: upstream's own 1-GPU against 4-GPU run differs
by a mean of 16.5 %, and the port (BF16 17.3 %, INT8 ConvRot 24 % against upstream INT8 21.8 %) sits at that floor.

## Speed and VRAM (RTX 5090 32 GB, measured 2026-12-08)

`Windows_Run_ComfyUI_Default.bat` unless named, portrait 2:3, refiner on, LightVAE. Total = the sampler's own time (audio
features, backbone, refiner, decode, export); the text encoder and model loading are outside it. Peak VRAM is PyTorch's
peak allocation: ComfyUI keeps as many weights on the GPU as fit, so it follows the free VRAM rather than a minimum.

| Run | Output | Saver | Backbone | Refiner + decode | Total | Peak VRAM |
|---|---|---|---|---|---|---|
| 13.2 s narration, 512, first run after start | 832x1248 | off | 37.8 s | 44.6 s | 88.8 s | 25.0 GB |
| 13.2 s narration, 512, warm | 832x1248 | off | 23.8 s | 37.1 s | 61.9 s | 28.0 GB |
| 5 s, 512, warm | 832x1248 | off | 8.8 s | 14.9 s | 24.5 s | 28.0 GB |
| 5 s, 512 | 832x1248 | on | 23.7 s | 13.8 s | 39.6 s | 27.0 GB |
| 5 s, 512, `--reserve-vram 8` (24 GB budget) | 832x1248 | off | 23.9 s | 26.7 s | 60.0 s | 21.5 GB |
| 5 s, 512, `--reserve-vram 8` (24 GB budget) | 832x1248 | on | 27.2 s | 16.3 s | 44.3 s | 20.2 GB |
| 5 s, 512, `Windows_Run_GPU_Lowest_VRAM.bat` | 832x1248 | off | 18.8 s | 59.3 s | 79.5 s | 25.0 GB |
| 5 s, 512, `Windows_Run_GPU_Lowest_VRAM.bat` | 832x1248 | on | 33.5 s | 63.0 s | 110.3 s | 17.8 GB |
| 5 s, 768 (backbone partly offloaded) | 1248x1888 | off | 78.2 / 129.2 s | 36.5 / 36.6 s | 116.8 / 167.0 s | 29.8 GB |
| 5 s, 768 | 1248x1888 | on | 67.9 s | 47.9 s | 117.8 s | 25.1 GB |
| 3 s, 720p | 1568x2336 | on | 44.1 s | 56.7 s | 103.4 s | 27.6 GB |
| 5 s, 512, refiner off | 416x624 | off | 9.0 s | 0.9 s | 10.6 s | 28.0 GB |
| 1 s, 512 | 832x1248 | off | 3.1 s | 4.5 s | 8.2 s | 24.9 GB |
| 3 s, 512, mouth enhancement on | 832x1248 | off | 8.3 s | 15.7 s | 26.0 s (CodeFormer 5.3 s of it) | 25.4 GB |

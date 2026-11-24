# Viggle Remake: one click from your video and photos to the remade video

Viggle Remake (Viggle AI, https://huggingface.co/Viggle/Viggle-Remake) is MiniMax H3 FL2VA with a character-swap or a
video-edit LoRA. It keeps the shots, the camera, the motion and the soundtrack of your clip and changes who is in it
(swap) or what is in it (edit). These four nodes run the whole process locally, in one queue:

| Node | What it does |
|---|---|
| **Viggle Remake 1 - Plan** | Converts the clip to 24 fps on the model's canvas at your video's aspect (1280x736 class, or 832x480 class for drafts), finds the hard cuts, splits the clip into render windows that end on cuts (a shot longer than one window continues seamlessly: the next window starts from the last 17 frames of the previous take) and picks one keyframe per shot (the frame with the largest visible faces, sharp, at least 3 frames from a cut). |
| **Viggle Remake 2 - Paint Keyframes** | Paints every keyframe with the local MiniMax H3 Image edit model: the source frame plus your photos become the target frame. All people are painted in one edit; only the listed people visible in the frame change, nobody is added. The official MiniMax H3 Image edit enhancer (Qwen3.5 9B) is optional and off by default: it recomposed close-ups into group shots in our tests. |
| **Viggle Remake 3 - Write Prompts** | Writes each window's six-section prompt. Auto: Qwen3.5 9B looks at a contact sheet of the window and the painted keyframes and follows the official prompt guide; an answer without the six sections falls back to the template. Template: a built-in prompt from your text. My text: your text is the prompt. |
| **Viggle Remake 4 - Render, Join, 1080p** | Renders every window (official sigmas, keyframes pinned until sigma 0.9, the soundtrack held clean, the official seeded noise), joins the windows, scales to 1920 on the long edge at your video's aspect (Lanczos) and muxes the source audio. Saves an MP4 and a JSON report. |

## Inputs

- **Gallery** (profile `viggle_remake`): `@video1` is the clip (trim it with Load + trim), `@image1` to `@image4` are
  photos of the new characters. The text says who becomes whom: `Elon Musk (@image1) replaces the man in the dark blazer
  on the right. Sam Altman (@image2) replaces the man in the blue shirt.` For an edit, write the change: `Remove the wind
  turbines; the hills behind them are visible.`
- **Find the people in my video** (Plan node, swap): finds every actor of the clip by face (InsightFace SCRFD +
  ArcFace w600k_r50, about 3 s for 15 s of video) and shows them as faces; pick the photo that replaces each one. Keyframes
  are then chosen where those faces are largest, and each matched person is repainted in their own crop and pasted back
  through a SAM 3.1 mask (`sam_model`, Load Checkpoint `sam3.1_multiplex_fp16.safetensors`), so nobody gets the wrong
  face and the composition stays. Faces under 32 px are not matched. Without it, the sentences decide, with Qwen3.5 9B
  checking which listed people each keyframe shows.
- **Outfit** (swap): keep each person's original clothes (recasting real people), or the whole person from the photo
  or text (mascots, animals, invented characters; the official recipe).
- **References mode**: or add your own finished reference frames (frames of your clip already edited) instead of photos;
  they are then used as references without pins.
- SwarmUI and API graphs connect `video`, `photo_1` to `photo_4` and `text` instead of the gallery.

## Models

- `viggle_remake_swap_pruned_int8_convrot.safetensors` / `viggle_remake_edit_pruned_int8_convrot.safetensors`
  (diffusion_models; the LoRA is merged; GGUF Q8_0 / Q6_K / Q4_K_M for small cards; or MiniMax H3 FL2VA with
  `viggle_remake_*_comfyui.safetensors` through LoraLoaderBypassModelOnly).
- `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (CLIPLoader type minimax), MiniMax H3 video VAE and audio VAE.
- Painter: `minimax_h3_image_pruned_int8_convrot.safetensors` + `minimax_h3_image_vae_fp16.safetensors`.
- Writer and enhancer: `qwen3.5_9b_int8_convrot.safetensors`. Keyframe face check: InsightFace `det_10g.onnx`.

## Notes

- One window is 90 to 345 frames (3.75 to 14.4 s). Auto picks the longest window the card handles: 345 frames on 32 GB
  cards (with MiniMax H3 Low VRAM on), 175 on 24 GB, 124 below.
- The math of the official ComfyUI node pack (conditioning, keyframe release, noise, prefix) is reproduced unchanged; the
  windowing, canvas and cut rules follow the official agent server (`tests/test_viggle_remake.py` checks them).
- Speed and memory: MiniMax H3 Low VRAM (exact), MiniMax H3 VAE Speedup and the optional MiniMax H3 Speed Optimizer and
  LoRAs work on the Viggle model like on any MiniMax H3 model.

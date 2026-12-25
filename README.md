<!-- SECOURSES:START -->
<div align="center">

# ComfyUI Nodes for Lip Sync, Talking Avatars and Audio to Video

**The SECourses custom node pack for ComfyUI: Realita, LongCat Avatar, Vidu S3, AvatarForever and MiniMax H3 lip sync, plus prompt and edit nodes for new image models.**

<a href="https://www.patreon.com/posts/105023709"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="ComfyUI Auto Installer: 1-Click Windows, Linux &amp; Cloud With Presets"></a>
<a href="https://furkangozukara.com/apps/comfyui-auto-installer-1-click-windows-linux-cloud-with-presets/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=nxsCBTcCVp4"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **Made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[ComfyUI Auto Installer: 1-Click Windows, Linux & Cloud With Presets](https://www.patreon.com/posts/105023709)**
>
> Not a member, or want to use it in another way? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).

SECoursesAudioTools is the node pack behind the SECourses ComfyUI presets. It started with audio helpers and now turns photos and voice recordings into talking or singing videos, runs MiniMax H3 on a faster engine, and connects image models such as FLUX.3 Klein, Ideogram 4.6 and Qwen Image 2.1 to one prompt gallery.

The ComfyUI installer from Patreon sets up this pack with its requirements and brings the presets that use it, so you open a workflow, add your files and run it.

## What you get

- Five ways to make a person in a photo speak or sing: Realita, LongCat Avatar 1.6, Vidu S3 Avatar Mini, AvatarForever and MiniMax H3
- Videos that follow the length of your audio, with the original soundtrack kept
- Tela C++/CUDA engine for MiniMax H3 behind one switch
- Character swap in a real video with the four Viggle Remake nodes
- Reference images by name, seeded `{a|b}` choices and prompt batches for new image models
- One node pack for both ComfyUI and SwarmUI

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=nxsCBTcCVp4"><img src="https://img.youtube.com/vi/nxsCBTcCVp4/maxresdefault.jpg" width="100%" alt="Open a Preset, Press Run: Your First FLUX 3 Klein Image in ComfyUI on Windows"></a><br><a href="https://www.youtube.com/watch?v=nxsCBTcCVp4"><b>Open a Preset, Press Run: Your First FLUX 3 Klein Image in ComfyUI on Windows</b></a><br><a href="https://furkangozukara.com/videos/comfyui-for-beginners-install-it-then-create-and-edit-ai-images-with/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=RrQdt9pao_U"><img src="https://img.youtube.com/vi/RrQdt9pao_U/maxresdefault.jpg" width="100%" alt="ComfyUI for Beginners Made Easy: Install on Windows and Get FLUX 3 Klein Ready"></a><br><a href="https://www.youtube.com/watch?v=RrQdt9pao_U"><b>ComfyUI for Beginners Made Easy: Install on Windows and Get FLUX 3 Klein Ready</b></a><br><a href="https://furkangozukara.com/videos/install-comfyui-the-easy-way-flux-3-klein-ready-on-windows-in-a-few/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=sdD3--WbHZk"><img src="https://img.youtube.com/vi/sdD3--WbHZk/maxresdefault.jpg" width="100%" alt="How to Update ComfyUI to V147 and SwarmUI on Windows: Zips, Bat Files, Models &amp; Presets"></a><br><a href="https://www.youtube.com/watch?v=sdD3--WbHZk"><b>How to Update ComfyUI to V147 and SwarmUI on Windows: Zips, Bat Files, Models &amp; Presets</b></a><br><a href="https://furkangozukara.com/videos/don-t-reinstall-comfyui-update-comfyui-swarmui-models-and-presets-the/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=eyaOmoLU-2A"><img src="https://img.youtube.com/vi/eyaOmoLU-2A/maxresdefault.jpg" width="100%" alt="New Tela Engine: MiniMax H3 Image to Video and References Up to 1.73x Faster (RTX 5090)"></a><br><a href="https://www.youtube.com/watch?v=eyaOmoLU-2A"><b>New Tela Engine: MiniMax H3 Image to Video and References Up to 1.73x Faster (RTX 5090)</b></a><br><a href="https://furkangozukara.com/videos/new-tela-engine-minimax-h3-image-to-video-and-references-up-to-1-73x/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=hBwPVmtTV1E"><img src="https://img.youtube.com/vi/hBwPVmtTV1E/maxresdefault.jpg" width="100%" alt="A Fist Bump From a Talking Photo: Long AI Avatars With Hand Gestures, Lip Sync, SenseNova Realita"></a><br><a href="https://www.youtube.com/watch?v=hBwPVmtTV1E"><b>A Fist Bump From a Talking Photo: Long AI Avatars With Hand Gestures, Lip Sync, SenseNova Realita</b></a><br><a href="https://furkangozukara.com/videos/a-fist-bump-from-a-talking-photo-long-ai-avatars-with-hand-gestures/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=KzvVg2oKKQI"><img src="https://img.youtube.com/vi/KzvVg2oKKQI/maxresdefault.jpg" width="100%" alt="Every Word in Sync, as Long as Your Audio: Vidu S3 Avatar Mini Talking Photo Preset"></a><br><a href="https://www.youtube.com/watch?v=KzvVg2oKKQI"><b>Every Word in Sync, as Long as Your Audio: Vidu S3 Avatar Mini Talking Photo Preset</b></a><br><a href="https://furkangozukara.com/videos/every-word-in-sync-as-long-as-your-audio-vidu-s3-avatar-mini-talking/">Chapters, notes and transcript</a></td>
</tr>
</table>

<details><summary><b>More related videos (4)</b></summary>

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=djv29eWBBag"><img src="https://img.youtube.com/vi/djv29eWBBag/maxresdefault.jpg" width="100%" alt="Tela C++/CUDA Engine: MiniMax H3 Up to 2x Faster for Text to Video, Image to Video and Avatars"></a><br><a href="https://www.youtube.com/watch?v=djv29eWBBag"><b>Tela C++/CUDA Engine: MiniMax H3 Up to 2x Faster for Text to Video, Image to Video and Avatars</b></a><br><a href="https://furkangozukara.com/videos/tela-c-cuda-engine-minimax-h3-up-to-2x-faster-for-text-to-video-image/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=lC_1tQV6M4k"><img src="https://img.youtube.com/vi/lC_1tQV6M4k/maxresdefault.jpg" width="100%" alt="Swap Up to 4 People at 1080p: Viggle Remake Character Swap on Your Own GPU"></a><br><a href="https://www.youtube.com/watch?v=lC_1tQV6M4k"><b>Swap Up to 4 People at 1080p: Viggle Remake Character Swap on Your Own GPU</b></a><br><a href="https://furkangozukara.com/videos/recast-a-tv-scene-in-1080p-original-sound-kept-viggle-remake/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=b_3BnPXouGc"><img src="https://img.youtube.com/vi/b_3BnPXouGc/maxresdefault.jpg" width="100%" alt="LongCat-Video-Avatar 1.6 Is Here: Photo Plus Audio Becomes a Talking Video on Your Own PC"></a><br><a href="https://www.youtube.com/watch?v=b_3BnPXouGc"><b>LongCat-Video-Avatar 1.6 Is Here: Photo Plus Audio Becomes a Talking Video on Your Own PC</b></a><br><a href="https://furkangozukara.com/videos/turn-any-photo-into-a-talking-video-on-your-own-pc-longcat-video/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=hGkh8gGmX_Y"><img src="https://img.youtube.com/vi/hGkh8gGmX_Y/maxresdefault.jpg" width="100%" alt="Ideogram 4.6 Made Easy: Ready Presets for Text, Photo Edits and Inpaint in ComfyUI and SwarmUI"></a><br><a href="https://www.youtube.com/watch?v=hGkh8gGmX_Y"><b>Ideogram 4.6 Made Easy: Ready Presets for Text, Photo Edits and Inpaint in ComfyUI and SwarmUI</b></a><br><a href="https://furkangozukara.com/videos/ideogram-4-6-full-setup-guide-for-comfyui-and-swarmui-models-presets/">Chapters, notes and transcript</a></td>
</tr>
</table>

</details>

## Node groups in this pack

The models come from their own research teams. This pack gives them native ComfyUI nodes that share ComfyUI's memory management, LoRA loaders and live previews. The nodes load model files from your disk and download nothing.

### Audio to video: talking and singing people

| Nodes | What they do | Notes |
|---|---|---|
| Realita Script, Realita Encode, Realita Sampler | One photo plus typed words, a short voice clip or a full recording becomes a 24 FPS talking video of any length | [Realita](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/realita.md) |
| LongCat Avatar 1.6 loader, inputs, sampler and live preview | Audio, an optional photo and a scene prompt become a lip-synced video, with the 8-step recipe | [LongCat Avatar](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/longcat_avatar.md) |
| Vidu S3 loaders, prompt encode, inputs and avatar sampler | Photo and speech or song to a long lip-synced video, with the 2x refiner | [Vidu S3 Avatar](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/vidu_s3_avatar.md) |
| AvatarForever model loader and sampler | Audio with a picture or only text to a long avatar video that keeps the source audio | [AvatarForever](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/avatarforever.md) |
| H3 Long Lip Sync, H3 Streaming Sampler, H3 Lip Synch prompt | One complete audio file drives one continuous MiniMax H3 avatar video | [H3 long lip sync](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/h3_long_lipsync.md) |
| SE LTX-2.5 audio, image, identity anchor and decode nodes | LTX 2.5 audio to video with an optional first image and a face that stays the same | |
| CodeFormer Mouth Pass | Restores only the mouth in every frame of a finished video and keeps its sound | |

### MiniMax H3 speed and character swap

| Nodes | What they do | Notes |
|---|---|---|
| MiniMax H3 - Tela Engine (Dense / Spark) | Renders MiniMax H3 on the Tela C++/CUDA engine behind one switch in the preset | [Tela engine](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/tela_h3.md) |
| Viggle Remake 1 to 4: Plan, Paint, Prompts, Render | Turns your video and photos into the same video with new characters, joined at 1080p with the original soundtrack | [Viggle Remake](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/viggle_remake.md) |
| H3 Optional LightVAE Video Decoder | Lets you compare the original video decoder with LightVAE in one click | [LightVAE](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/h3_lightvae.md) |

### Image generation and editing

| Nodes | What they do | Notes |
|---|---|---|
| FLUX.3 gallery prompt and references | Up to ten reference images, called `@image1`, `@image2` and so on in the prompt | |
| Ideogram 4.6 prompt, encode, snapback and canvas | Magic prompt, photo edits, inpaint and outpaint | |
| MiniMax H3 Image prompt enhance and encode | The official prompt enhancer run on your own GPU | [MiniMax H3 Image](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/minimax_h3_image.md) |
| Qwen 2.1 canvas, gallery and finish | Text to image, reference edits and inpainting that restores every pixel outside the mask | [Qwen Image 2.1](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/qwen_image21.md) |
| MOSS-Image prompt, encode, de-band, control and edit | JSON layouts, color and depth control, reference edits | [MOSS-Image](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/moss_image.md) |
| Fibo 2.0 encode, sigma shift and masked edit | Bria Fibo 2.0 with JSON captions and image edits | [Fibo 2.0](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/fibo2.md) |
| Anima prompt, reference guider and noise | Character and style from one reference picture | [Anima](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/anima.md) |

### Audio and video helpers

- **SE Mel-Band RoFormer** splits a song into vocals and instruments.
- **Prepend Audio Silence** and **LTX Frames From Audio** prepare a voice track and count the frames it needs.
- **SE Load Video With Path**, **SE Video Streaming Info Path** and the meta batch nodes let long videos run in parts.
- **SE Low VRAM Audio VAE Loader** and **SE Memory Flush Image** free memory between steps.
- **Video Outpaint** nodes extend the canvas of a video and crop the region that needs work.

## How to install the nodes

1. Download the ComfyUI zip from the [ComfyUI installer post on Patreon](https://www.patreon.com/posts/105023709) and extract it.
2. Run `Windows_Install_Or_Update_ComfyUI.bat`. The same file installs a new ComfyUI and updates an old one, with the custom nodes.
3. Get the model bundle of your preset with the downloader in the [SwarmUI and model downloader post](https://www.patreon.com/posts/114517862).
4. Open a preset in ComfyUI, add your photo or audio and press Run.

SwarmUI users get the same features as normal controls through [SwarmUI_Premium_Extensions](https://github.com/FurkanGozukara/SwarmUI_Premium_Extensions).

## 📖 Guides on furkangozukara.com

- [ComfyUI Auto Installer: 1-Click Windows, Linux & Cloud With Presets](https://furkangozukara.com/apps/comfyui-auto-installer-1-click-windows-linux-cloud-with-presets/): ComfyUI auto installer that sets up Sage Attention, Triton, xFormers and Flash Attention in one click, with ready presets for image, video and lip sync models.
- [ComfyUI 1-Click Installer With Sage Attention on Windows: Install, Launch and Update](https://furkangozukara.com/guides/comfyui-1-click-install-sage-attention-windows/): Install ComfyUI on Windows with the 1-click installer: Sage Attention, Triton, xFormers and Flash Attention on Torch 2.13 and CUDA 13, plus launch flags.
- [AI Lip Sync & Talking Avatar Tutorials: Turn a Photo Into a Talking Video](https://furkangozukara.com/playlists/ai-lip-sync-talking-avatar-tutorials-turn-a-photo-into-a-talking-video/): Make a photo talk or sing from an audio clip, dub videos with matching lip movement and build talking AI avatars on your own PC or a cloud GPU.
- [LTX-2.5 in ComfyUI: Setup, VRAM, Speed, Audio and Low-VRAM Runs](https://furkangozukara.com/guides/ltx-2-5-comfyui-local-video-guide/): LTX-2.5 in ComfyUI: files, setup, enhancer trap, audio to video. RTX 5090: 5 s 1280x704 clip in 40 to 56 s, 23 to 24 s with a new seed; low-VRAM runs.
- [MiniMax H3 ComfyUI Video Guide: Setup, VRAM and RTX 5090 Tests](https://furkangozukara.com/guides/minimax-h3-comfyui-swarmui-local-video-guide/): MiniMax H3 in ComfyUI or SwarmUI: files, VRAM by card, settings. RTX 5090, 5.2 s clip: 274.4 s stock 20 steps, 68.7 s 8-step preset, 46.9 s Tela Spark.
- [ComfyUI: 1-Click Installer, Presets and Tutorials](https://furkangozukara.com/topics/comfyui/): Our maintained ComfyUI auto installer (Windows, Linux, RunPod, Massed Compute, SimplePod) with Sage Attention, Triton and ready presets, plus every ComfyUI tutorial, update log and preset release.

## 🧩 Related SECourses apps and posts

- **[SwarmUI Auto Installer & Ultimate Image and Video Model Downloader](https://www.patreon.com/posts/114517862)**: SwarmUI auto installer with extensions plus a unified AI models downloader for SwarmUI, ComfyUI, Automatic1111 and Forge, with 105 ready SwarmUI presets. ([guide](https://furkangozukara.com/apps/swarmui-auto-installer-ultimate-image-and-video-model-downloader/))
- **[New Tela Engine: MiniMax H3 Image to Video and References Up to 2x Faster](https://www.patreon.com/posts/178641277)**: Tela 0.5.21 with Spark makes MiniMax H3 image to video 1.73x faster and text to video with references 1.44x faster than ComfyUI's own engine on an RTX 5090. ([guide](https://furkangozukara.com/apps/new-tela-engine-minimax-h3-image-to-video-and-references-up-to-2x/))
- **[LongCat Avatar Tutorial: Turn Your Photo and Voice Into a Talking Video](https://www.patreon.com/posts/175849335)**: LongCat Avatar 1.6 turns one photo and one audio file into a lip-synced talking video on your own GPU; our 3-step preset runs 2.9x faster than 8 steps. ([guide](https://furkangozukara.com/apps/longcat-avatar-tutorial-turn-your-photo-and-voice-into-a-talking-video/))
- **[Viggle Remake Character Swap in ComfyUI & SwarmUI: 1080p Tutorial](https://www.patreon.com/posts/176762078)**: Viggle Remake presets for ComfyUI V155 and SwarmUI recast a TV scene with up to four photos at 1080p, with the camera, motion and original sound kept. ([guide](https://furkangozukara.com/apps/viggle-remake-character-swap-in-comfyui-swarmui-1080p-tutorial/))

## ❓ Questions and answers

**How do I install SECoursesAudioTools in ComfyUI?**

Use the installer in the [ComfyUI Auto Installer post on Patreon](https://www.patreon.com/posts/105023709). Its install and update file adds the custom nodes and their requirements for you.

**Which ComfyUI node makes a photo talk from an audio file?**

LongCat Avatar 1.6, Vidu S3 Avatar Mini and AvatarForever take a photo and an audio file and return a video as long as the audio. Realita can also speak words that you only type.

**What does the Tela engine node do?**

It renders MiniMax H3 with [Tela](https://github.com/FurkanGozukara/SECoursesAudioTools/blob/master/docs/tela_h3.md), a separate C++/CUDA engine, in place of ComfyUI's own path. You turn it on with a switch in the preset.

**Can I use these nodes from SwarmUI?**

Yes. SwarmUI uses ComfyUI as its backend, and the SECourses SwarmUI extensions call the same nodes from the Generate tab.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->

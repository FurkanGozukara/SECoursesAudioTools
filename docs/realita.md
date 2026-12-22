# SenseNova Realita nodes

One photo + typed words, a short voice clip or a complete recording to a talking video with sound, 24 FPS, in one take.
Realita V1 is a streaming version of MiniMax H3: it writes the video in chunks of 17 frames (0.71 s) and remembers the
photo, the script and the last chunks. The nodes run it on ComfyUI's own MiniMax H3 model code; no code or package from the
upstream repository is needed.

## Three ways to use it

| You give | `audio_use` | Result |
|---|---|---|
| photo + words | any, with no audio connected | Realita speaks the words in a voice it makes itself; `voice` describes it |
| photo + words + a short voice clip | `speak in the voice of the audio` | new speech with your words in a similar voice |
| photo + a complete recording | `lip-sync to the audio` (default) | the person performs the recording, which stays the soundtrack |

`Realita speaks the script` ignores connected audio. Check `audio_use` when you connect a voice clip: with the default the
clip itself is lip-synced and your words are read as directions.

## Nodes

`Realita Script` -> `Realita Encode` -> `Realita Sampler`, all in the category SECourses/Realita.

### Realita Script (Words or Recording + Photo), `SERealitaScript`

Writes the official Realita script for you: one text about the person, the place and the sound, and one short text for every
few seconds with a gesture and the words spoken in it. The node shows the finished script; copy it to the prompt box to
edit it.

| Input | Meaning |
|---|---|
| `text` | The words to say, or directions for a recording (syntax below). A finished Realita JSON script is used as written. |
| `audio_use` | What the connected audio is for, see above. |
| `language` | `auto` reads it from the words or the recording. 20 languages can be chosen. |
| `voice` | Describes the voice when Realita makes it, for example `a warm low-pitched male voice`. Empty: a voice that fits the person. Not used with a voice clip or a recording. |
| `performance` | How the person performs in the whole video, for example `speaks like an enthusiastic teacher`. |
| `gestures` | `natural`: face, head, posture and some hands. `calm`: small face and head movements only. `lively`: more hands and body. |
| `speaking_speed` | How much time every sentence gets when the words are spoken by Realita. Not used for a recording. |
| `gesture_seed` | Another number gives another order of the automatic gestures. |
| `transcribe` | On: Whisper writes the words of a lip-sync recording into the script. Off: the sound alone drives the mouth. |
| `whisper_name` | The Whisper large-v3 file for a lip-sync transcript. |
| `describe` | On: Qwen3.5 9B describes the photo for the script. Off: a plain template. |
| `references` (optional) | The gallery of the SECourses prompt box. Its first photo and first audio replace `picture` and `audio`. |
| `picture`, `audio` (optional) | The photo (required here or in the gallery) and the voice clip or recording. |
| `describe_clip` (optional) | Qwen3.5 9B from Load CLIP, type minimax. Loaded only when the photo is described. |

Outputs: `script`, `picture`, `audio`, `audio_use`, for Realita Encode.

### Realita Encode (Script + Picture), `SERealitaEncode`

| Input | Meaning |
|---|---|
| `clip` | The MiniMax H3 text encoder (Qwen3-VL 32B, Load CLIP type minimax). |
| `script` | The JSON script from Realita Script, or your own. |
| `picture` | The one reference photo: the person, the clothes and the place. |
| `width`, `height` | 256 to 2048, rounded to multiples of 32. 1344x768 (or 768x1344) is what the model was made for. |
| `audio_use`, `audio` | As in Realita Script; connect its outputs. |
| `shape` | `exact width x height`: the video has this size. `follow the photo`: the same number of pixels in the shape of the photo, between 9:16 and 16:9. |

The photo is a reference, not the first frame. It is given to the model whole and is never cropped or enlarged; with an exact
size of another shape Realita shows more or less of the scene.

### Realita Sampler (Any Length), `SERealitaSampler`

| Input | Meaning |
|---|---|
| `model` | SenseNova Realita V1 from Load Diffusion Model. LoRA loaders can sit in between. |
| `conditioning` | From Realita Encode. |
| `video_vae`, `audio_vae` | The MiniMax H3 video and audio VAE. |
| `seed` | The noise is made on the CPU, so it does not depend on the GPU. |
| `steps` | Steps per chunk. 4 is what Realita was distilled for. |
| `history` | Where the memory of the finished chunks is kept: `auto`, `GPU` or `system RAM`. |
| `history_type` | `int8` needs half the memory of `bf16`. |
| `live_preview` | `latent` shows the newest frames while the video is made. |
| `crf`, `encoding_preset` | H.264 quality (lower = larger file) and encoder preset. |
| `filename_prefix` | Folder and name under ComfyUI's output folder. |
| `check_words` (optional) | On: when Realita makes the speech, every part is checked for missing and repeated words and repaired when needed, see below. |
| `whisper_name` (optional) | The Whisper large-v3 file for this check. Without the file the video is made without the check. |

Outputs: `video`, a text `report` and the `audio`. The node saves the MP4 with sound and, beside it, a `.json` with the same
name that holds the report and the script.

**Length:** a lip-sync video is as long as the recording. Speech made by Realita is as long as its script.

## Word check

Realita sometimes leaves out or garbles a word when it makes the speech itself, also with its official scripts and the full bf16
weights. It also begins its sentence again when it has time to spare, and because the next part starts from the last 0.71 s of the
one before, that part then loses its first words. A recording is not affected: there the words are already in the sound.

The official code lets a new part hear the last seconds of the part before. Realita takes that speech for words of the new sentence
that are already said and skips four to six words, the same ones with every noise. So here a part hears only its own sound; it still
sees the same pictures, and the voice stays the same (pitch and timbre measured over whole videos). A lip-sync video keeps the
official rule.

The language of a recording: Whisper's own guess follows the accent (English with a Turkish accent is "Turkish" with 80 %). So
every language with a chance of 5 % or more writes down the first windows, and the most convincing transcript decides.

With `check_words` Whisper reads the sound of every finished part against its words. A word counts as lost only when Whisper
neither writes it nor finds it likely at its place, so a name in another spelling or "ten" written as 10 passes; the same other
spelling twice also passes, because then Whisper writes that name so. The sampler
then goes back to the start of that part and makes it again, at most four times, and keeps the best try. Every repeat has other
noise and hears another stretch of the sound before it, because which words get lost depends on that much more than on the noise.

When every word is there but the sentence begins again, the part simply ends in the pause before the repeat: nothing is computed
twice, the video gets shorter by those chunks and the next part starts from a quiet picture. Only a repeat without a pause before
it is made again.

The video ends 0.6 s after its last word: later Realita opens the mouth for a sentence that never comes. A silence of more than 2 s
at the end is what the script asked for and stays.

When nothing is missing or repeated, the video is exactly the one you get without the check, up to its end. Whisper waits in system RAM and
visits the GPU in two halves of less than 2 GB. The report and the console show which parts were made again or ended earlier and
which words are still missing (`word_check`: `made_again`, `shortened` in chunks, `lost`, `added`).

The check knows the languages of Whisper large-v3 and parts of at most 29 s. If it fails for any reason, the video goes on without it.

## Directions

**For words** (Realita speaks, or speaks in the voice of a clip): put the direction in square brackets before the sentence.

```
[smiles warmly] Good morning, and welcome. [raises his right hand] Today I show you one simple trick.
```

- Everything outside the brackets is spoken, also a time such as `0:12`.
- Every sentence becomes a part of its own, two short ones share a part, and only a sentence of more than about 16 words is
  cut, at a comma when it has one. A part lasts about a second longer than its words: in tighter parts Realita loses words, and
  this second is the pause between two sentences. So write short sentences, and put the pauses where the periods are.
- A direction covers the part its sentence starts in, two of them in one part are performed one after the other, and the other
  parts get an automatic gesture. Two directions in a row make the first one a silent action of about two seconds.
- `auto` reads only the words, not the directions, so English directions work with every language.

**For a recording** (lip-sync): one direction per line, the time first.

```
He speaks like a patient teacher.
0:12 raises his right hand
1:05 nods slowly with a warm smile
```

- Accepted times: `0:12`, `12s` and `12.5`, then a space and the action. A line without a time describes the whole video.
- The recording is divided at its pauses into parts of about 1.5 to 5 s, and a new part starts less than one chunk (0.71 s)
  before the time you typed when the rhythm allows it. Two directions in the same part are performed one after the other.

**JSON script:** `global_text` and `segments`, each segment with `end_frame` (the last frame, counted from 0, whole numbers
that go up) and `motion_text`. The text must start with `{`. A motion text starts at a chunk border, so segments of 85
frames end at 84, 169, 254 and so on, and the last one holds 5 frames more. A lip-sync video ends early when a script with
several segments is shorter than the recording. The file `SenseNova_Realita_Enhance_Prompt_Feed_For_LLMs.txt` of our
ComfyUI installer teaches an LLM both formats.

## Memory

Besides the model, Realita keeps a history of the finished chunks. Its size depends on the resolution and the length of the
texts and the voice clip, not on the length of the video.

- `auto` keeps the history on the GPU when it fits next to the model, otherwise in system RAM, from where one layer at a time
  is copied ahead of the computation. The video is the same.
- The history in system RAM is page-locked for fast copies, also when ComfyUI runs with `--disable-pinned-memory`; at most 40 %
  of the RAM is used for that, and 4 GB always stay free.
- Before the model is loaded, other models leave the GPU when the space is needed.
- When the model itself does not fit, ComfyUI streams its weights as for every other model.
- VRAM used by other programs is not counted as free. Close them, or choose a smaller size such as 960x544.
- The text encoder and Qwen3.5 9B are loaded only while they work. For the word check Whisper stays in system RAM (3 GB) while
  the video is made.

Measured with the preset on Linux with one RTX A6000 whose free VRAM was limited; every size makes the same video as the 48 GB
card as long as the script is the same:

| Free VRAM | Size | Model weights | History | Highest use |
|---|---|---|---|---|
| 46 GB | 1344x768 | on the GPU | on the GPU | 43.6 GB |
| 31 GB | 1344x768 | on the GPU | system RAM | 30.9 GB |
| 23.3 GB | 1344x768 | on the GPU | system RAM | 23.2 GB |
| 15.3 GB | 1344x768 | streamed | system RAM | 15.4 GB |
| 11.4 GB | 1344x768 | streamed | system RAM | 11.7 GB |
| 7.5 GB | 1344x768 | streamed | system RAM | 7.7 GB |
| 5.6 GB | 960x544 | streamed | system RAM | 6.1 GB |

Less VRAM costs time: with the history in system RAM a chunk takes about twice as long on this card, with streamed weights three
to five times as long. On an RTX 5090 (PCIe 5) the difference is much smaller.

## Files

All of them are in the SenseNova Realita V1 Core Bundle of our model downloader. Only the Realita model is new; the other
files are shared with our MiniMax H3, LongCat Avatar, MOSS-Image and Vidu S3 presets.

| File | Folder | Size |
|---|---|---|
| `SenseNova_Realita_V1_INT8_ConvRot.safetensors` (MonsterMMORPG/Wan_GGUF) | diffusion_models | 21.2 GB |
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | text_encoders | 27.1 GB |
| `minimax_h3_video_vae_int8_convrot.safetensors` | vae/MiniMaxH3 | 2.8 GB |
| `minimax_h3_audio_vae_fp32.safetensors` | vae/MiniMaxH3 | 0.6 GB |
| `qwen3.5_9b_int8_convrot.safetensors` (photo description) | text_encoders | 9.7 GB |
| `LongCat_Whisper_Large_V3_fp16.safetensors` (transcript, word check) | audio_encoders | 3.1 GB |

The nodes download nothing. Whisper is needed only for a lip-sync transcript and the word check, Qwen3.5 9B only for the photo description.

## Limits

- One photo and one speaker. The script writer always asks for a fixed camera.
- Gestures can change every 0.71 s at the earliest. As the makers of Realita note, large, clear arm poses with visible hands follow best; hidden arms,
  folded hands and lowering raised arms can come late or partly.
- Words that name an object ("as if holding a sword") can make the object appear.
- A part written in another alphabet gets the tag of its own language (English with Mandarin sentences, for example). Languages
  that share an alphabet are marked with the main one; to switch between them, write the JSON script and mark each segment.
- The MP4 is written after the last chunk. An interrupted run saves no video, so watch the live preview at the start of a long
  one.
- A voice clip gives a similar voice, not a copy of the person. A long clip needs more memory; 3 to 6 s of clean speech is
  enough.

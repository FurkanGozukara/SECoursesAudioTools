"""Scripts for SenseNova Realita: from a photo and plain words, or from a photo and a recording, to the official prompt format.

Realita is driven by one global text (who, where, which sound) and a list of short motion prompts of about 3.5 seconds, each
with one gesture and the exact words spoken in it. This module writes both:

* spoken text is cut at sentences and commas into parts that fit the speaking speed;
* a recording is transcribed with word times (Whisper large-v3, the file of the LongCat Avatar preset) and cut at its pauses.

Directions the user can type: [raises his right hand] before a sentence, or a line "0:12 raises his right hand" for a recording.
"""

import json
import math
import os
import random
import re

import numpy as np
import torch
from PIL import Image

import comfy.model_management as mm
import comfy.utils
import folder_paths

from .realita_stream import CHUNK_FRAMES, FPS, TAIL_FRAMES

LOG = "[Realita]"
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "whisper_large_v3")
CHUNK_SECONDS = CHUNK_FRAMES / FPS
SEGMENT_CHUNKS = 5  # 85 frames, the segment length of the official scripts
SPEEDS = {"slow": 0.82, "normal": 1.0, "fast": 1.2}
GESTURE_LEVELS = ["natural", "calm", "lively"]

# Characters (scripts without spaces) or words per second, pauses included, as in the official scripts. With more time
# than the words need, the model fills the silence with an open mouth or invented syllables.
RATES = {"Chinese": 3.4, "Japanese": 5.6, "Korean": 2.0, "Thai": 8.0}
NO_SPACES = ("Chinese", "Japanese", "Thai")
SCRIPTS = [("Japanese", r"[\u3040-\u30ff]"), ("Chinese", r"[\u4e00-\u9fff]"), ("Korean", r"[\uac00-\ud7af]"), ("Thai", r"[\u0e00-\u0e7f]"),
           ("Arabic", r"[\u0600-\u06ff]"), ("Russian", r"[\u0400-\u04ff]"), ("Greek", r"[\u0370-\u03ff]"), ("Hebrew", r"[\u0590-\u05ff]"), ("Hindi", r"[\u0900-\u097f]")]
COMMON_WORDS = {
    "English": "the and is are you to of in that it this we with for not have was what can your",
    "Spanish": "el la los las de que y en un una es por con para no se lo como más pero está hola",
    "French": "le la les des et est un une que dans pour pas vous je ce avec sur nous mais bonjour très",
    "German": "der die das und ist nicht ein eine ich sie wir mit für auf den von zu es wie auch haben",
    "Italian": "il lo la gli che di è un una per non con sono come più ma questo ciao della nel",
    "Portuguese": "o os as que de e é um uma para não com por mais como você isso está muito olá",
    "Turkish": "ve bir bu da de için çok ne ben sen biz gibi ile var daha ama değil olarak merhaba nasıl",
    "Polish": "i w nie na to się z do jest że jak co ale po tak dla są być już dzień",
    "Dutch": "de het een en van is dat niet ik je wij met voor op zijn maar ook dit hallo hebben",
    "Indonesian": "yang dan di ini itu dengan untuk tidak dari kita saya ada anda akan bisa adalah pada juga halo apa",
    "Vietnamese": "là và của có không một những được cho trong này với người các đã tôi bạn khi rất xin",
}
LANGUAGES = ["auto"] + sorted(set(COMMON_WORDS) | {name for name, _ in SCRIPTS})
LIKELY_LANGUAGE = 0.05  # a language with less chance is not compared
WHISPER_LANGUAGES = {"zh": "Chinese", "yue": "Cantonese", "ja": "Japanese", "ko": "Korean", "th": "Thai", "ar": "Arabic", "ru": "Russian", "el": "Greek", "he": "Hebrew",
                     "hi": "Hindi", "en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese", "tr": "Turkish", "pl": "Polish",
                     "nl": "Dutch", "id": "Indonesian", "vi": "Vietnamese"}

FACE = [
    "raises {pos} eyebrows with a curious, open expression",
    "tilts {pos} head slightly to the right with a thoughtful look",
    "breaks into a warm smile and narrows {pos} eyes",
    "lifts {pos} chin with a confident expression",
    "nods {pos} head in agreement while speaking",
    "glances to the side as if remembering something, then looks at the camera again",
    "shakes {pos} head from side to side with a wry smile",
    "lowers {pos} gaze for a moment, then looks up again",
    "turns {pos} head slightly to the left, then looks back at the camera",
]
BODY = [
    "leans forward from the waist as if sharing a secret, with a focused expression",
    "settles {pos} shoulders back and sits up taller, with a gentle smile",
    "lifts {pos} shoulders in a relaxed shrug, with raised eyebrows",
    "takes a calm breath and rolls {pos} shoulders back, with a thoughtful look",
]
HANDS = [
    "raises {pos} right index finger beside {pos} face to mark a point, with raised eyebrows",
    "places {pos} right hand flat on {pos} chest, with a warm smile",
    "turns {pos} left hand palm outward to the side in an explaining gesture, with a focused expression",
    "opens both hands in front of {pos} chest as if presenting an idea, with a bright smile",
    "gestures to the side with {pos} open right hand as if pointing out a place, with a bright smile",
]
CALM = [
    "keeps a calm, attentive expression with natural blinks",
    "gives a small nod with a gentle smile",
    "raises {pos} eyebrows slightly with an open expression",
    "tilts {pos} head very slightly with a thoughtful look",
]
MANNER = ["gently", "calmly", "naturally", "slowly", "softly"]
MANNER_VERBS = ("raises", "tilts", "breaks", "lifts", "nods", "glances", "shakes", "lowers", "turns", "leans", "settles", "places", "opens", "gestures")


# ---------------------------------------------------------------------------
# the photo
# ---------------------------------------------------------------------------

DESCRIBE = """Look at this photo. A video model will animate the person in it to talk, and needs an exact description of what the photo shows. Reply with exactly these eight lines and nothing else:
SUBJECT: ...
LOOK: ...
SCENE: ...
LOWEST: ...
FRAMING: ...
SHORT: ...
HANDS: ...
OTHERS: ...

Format example (it describes a different photo; describe THIS photo):
SUBJECT: man
LOOK: He faces the camera with a composed expression, short silver-grey hair, a trimmed beard and round tortoiseshell glasses. A navy suit jacket over a white shirt and a burgundy tie.
SCENE: A tall window with a city view fills the left side; a dark wooden bookcase and a green desk lamp are behind him in soft daylight.
LOWEST: chest
FRAMING: subject in the center, camera at eye level
SHORT: in a navy suit jacket and a burgundy tie at a wooden desk in front of a bookcase
HANDS: His hands rest together on the desk.
OTHERS: none

Rules: SUBJECT is one of man, woman, boy, girl, person, or what it is if it is no person (robot, cat, puppet). LOOK gives the hair, the face (glasses, beard, expression) and the clothes and accessories, starting with He, She or It exactly as the photo shows. SCENE names the place, the main objects with their positions, and the light. LOWEST is the lowest part of the body that is inside the picture, one word: chin, shoulders, chest, waist, hips, knees or feet. Look where the bottom edge of the picture cuts the body, or where a desk hides the rest of it. When the whole person is in the picture it is feet, also under a long coat or robe. FRAMING gives only the subject's position in the picture and the camera height. SHORT completes the sentence "a shot frames the person ..." in at most 20 words: clothes and place. HANDS says where the hands are and what they hold, or "Both hands are outside the frame." OTHERS says which other people or animals are visible, also small ones far away, and where, or none. Plain English, one line each, no names, nothing you cannot see."""
DESCRIBE_KEYS = ("SUBJECT", "LOOK", "SCENE", "LOWEST", "FRAMING", "SHORT", "HANDS", "OTHERS")
EXAMPLE_PHRASES = ("tortoiseshell", "burgundy tie", "city view", "wooden bookcase", "green desk lamp", "navy suit jacket")


BLANK_FORM = """SUBJECT: [man, woman, boy, girl, person, or what it is]
LOOK: [He, She or It] faces [direction] with [expression], [hair], [clean-shaven face, stubble or beard] and [glasses]. [Clothes and accessories].
SCENE: [main objects of the place, each with its position], in [light].
LOWEST: [lowest visible part of the body]
FRAMING: subject [position in the picture], camera at [camera height]
SHORT: in [clothes] [place]
HANDS: [where the hands are and what they hold]
OTHERS: [other people or animals and where they are, or none]"""


def ask_without_copying(prompt, phrases, form, ask):
    """The answer to a prompt with a format example. When things of the example are in the answer, they may not be in the photo
    (the video then changes to the place of the example), so the question is asked again with the same lines and blanks."""
    answer = ask(prompt)
    copied = [phrase for phrase in phrases if phrase in answer.lower()]
    if copied:
        print(f"[SECourses] the photo description repeats the format example ({', '.join(copied)}): asked again without the example", flush=True)
        form = f"Form of the lines (replace every bracket with what THIS photo shows, leave out what it does not show):\n{form}"
        answer = ask(re.sub(r"Format example.*?(?=\n\nRules:)", lambda _: form, prompt, flags=re.S)).replace("[", "").replace("]", "")
    return answer


# A wrong shot size makes the video start closer than the photo and drift back, so it follows from what is visible.
SHOT_SIZES = (("feet|foot|shoe|boot|ankle|paw|base", "full-body shot"), ("knee|calf|calves|shin", "medium long shot"), ("hip|waist|thigh|belly|lap", "medium shot"),
              ("chest|torso|bust", "medium close-up"), ("shoulder|neck|chin|head|face", "close-up"))
PRONOUNS = {"man": ("He", "his"), "boy": ("He", "his"), "woman": ("She", "her"), "girl": ("She", "her"), "person": ("They", "their")}
PLAIN = {"SUBJECT": "person", "LOOK": "The same face, hair, clothes and accessories as in <Picture 1>.", "SCENE": "The same place, objects and light as in <Picture 1>.",
         "FRAMING": "The framing, subject position and camera height of <Picture 1>", "SHORT": "in the clothes and place of <Picture 1>", "HANDS": ""}


def parse_description(answer, wide=True):
    """The lines of the photo description with the shot size, or None when the answer is not usable."""
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    found = {}
    for key in DESCRIBE_KEYS:
        match = re.search(rf"^\s*\**{key}\**\s*:\s*\**\s*(.+?)\s*$", answer, flags=re.M)
        if not match:
            if key == "OTHERS":
                found[key] = "none"
                continue
            return None
        found[key] = match.group(1).strip("* ")
    found["SUBJECT"] = re.sub(r"^(a|an|the)\s+", "", found["SUBJECT"].lower()).rstrip(". ") or "person"
    for key in ("LOOK", "SCENE", "HANDS"):
        if found[key][-1] not in ".!?":
            found[key] += "."
    for key in ("FRAMING", "SHORT"):
        found[key] = found[key].rstrip(". ")
    size = next((name for parts, name in SHOT_SIZES if re.search(parts, found["LOWEST"].lower())), None)
    if size in ("medium close-up", "close-up") and re.search(r"\b(desk|table|counter|workbench|lap)\b", found["HANDS"].lower()) and not re.search(r"outside|out of|not visible|hidden", found["HANDS"], flags=re.I):
        size = "medium shot"  # hands that lie on something are at the waist
    found["SHOT"] = f"{'horizontal' if wide else 'vertical'} {size}" if size else ""
    place = ", ".join(p.strip() for p in found["FRAMING"].split(",") if p.strip() and not re.search(r"\bshot\b|close-up|portrait", p, flags=re.I))
    found["FRAMING"] = ", ".join(p for p in (found["SHOT"].capitalize() or "The framing of <Picture 1>", place) if p)
    return found


def describe_photo(clip, picture):
    """A vision text model (Qwen3.5 9B) describes the photo, or None."""
    from comfy_extras.nodes_textgen import TextGenerateV2
    frame = picture[:1, :, :, :3]
    h, w = frame.shape[1:3]
    scale = min(1.0, math.sqrt(1.0e6 / (h * w)))
    if scale < 1.0:
        size = (max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32))
        pil = Image.fromarray((frame[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()).resize(size, Image.Resampling.LANCZOS)
        frame = torch.from_numpy(np.asarray(pil).astype(np.float32) / 255.0)[None]
    answer = ask_without_copying(DESCRIBE, EXAMPLE_PHRASES, BLANK_FORM, lambda prompt: TextGenerateV2.execute(
        clip=clip, prompt=prompt, max_length=500, sampling_mode={"sampling_mode": "off"}, thinking=False, images={"image1": frame}).args[0])
    found = parse_description(answer, w >= h)
    if found is None:
        print(f"{LOG} the photo description was not usable, the plain template is used. Answer: {answer[:300]!r}", flush=True)
    return found


# ---------------------------------------------------------------------------
# spoken text to timed parts
# ---------------------------------------------------------------------------

def detect_language(text):
    text = re.sub(r"\[[^\]]*\]", " ", text)  # directions are English whatever language is spoken
    for name, pattern in SCRIPTS:
        if len(re.findall(pattern, text)) > 0.2 * len(re.findall(r"\w", text) or "x"):
            return name
    words = re.findall(r"[^\W\d_]+", text.lower())
    scores = {name: sum(w in set(common.split()) for w in words) for name, common in COMMON_WORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "English"


def part_language(words, language):
    """The language of one part: a text can switch between scripts, for example English with Mandarin examples."""
    letters = len(re.findall(r"[^\W\d_]", words))
    native = next((name for name, pattern in SCRIPTS if letters and len(re.findall(pattern, words)) > 0.5 * letters), None)
    if native:
        return language if native == "Chinese" and language in NO_SPACES else native
    return detect_language(words) if letters and any(language == name for name, _ in SCRIPTS) else language


def units(text, language):
    """Spoken units: words, or characters in scripts without spaces."""
    return len(re.findall(r"\w", text)) if language in NO_SPACES else len(re.findall(r"[^\s.,;:!?…\"“”()\-–—]+", text))


def speech_seconds(text, language):
    """Time to speak the text with its natural pauses: about 2.5 English words a second, fewer in languages with long words."""
    if language in RATES:
        return units(text, language) / RATES[language]
    return sum(0.18 + 0.049 * len(re.sub(r"\d", "", w)) + 0.28 * len(re.findall(r"\d", w)) for w in re.findall(r"\w+(?:['’]\w+)*", text))


def spoken_tokens(words, language):
    """The words (characters in scripts without spaces) with the punctuation that belongs to them."""
    pieces = re.findall(r"[A-Za-z0-9]+|\S", words) if language in NO_SPACES else words.split()
    tokens = []
    for piece in pieces:
        if re.search(r"\w", piece) or not tokens:
            tokens.append(piece)
        else:
            tokens[-1] += piece if language in NO_SPACES else f" {piece}"
    return tokens


# Words that open a new clause, where a speaker takes a breath.
CLAUSE_WORDS = frozenset((
    "and but or so because until when while which that if before after where then than "  # English
    "y e o pero porque cuando hasta mientras que si donde como aunque et ou mais car quand qui dont où puis lorsque "  # Spanish, French
    "und oder aber weil wenn bis dass denn als ma perché quando mentre che finché mas quando enquanto até ve veya ama çünkü ki ise "  # German, Italian, Portuguese, Turkish
    "и а но или что когда пока если чтобы потому i lub ale że gdy bo en maar omdat och men att när").split())  # Russian, Polish, Dutch, Swedish


def border_cost(token, following=None):
    """How much a part suffers when it ends after this word: nothing at the end of a sentence, most inside a phrase.

    There is about a second of silence between two parts, and Realita can lose the words next to it when they belong together."""
    end = token.rstrip("\"'”’»)] ")[-1:]
    if end and end in ".!?…。！？؟।":
        return 0.0
    if end and end in ",;:，、；：،؛—–":
        return 1.5
    if token.lower() in CLAUSE_WORDS:
        return 5.0
    if following is not None and following.lower() in CLAUSE_WORDS:
        return 2.2
    return 4.6 if token.isascii() and len(token) < 5 else 4.0


def pause(token):
    """The silence after this word when the speech goes on in the same part."""
    return {0.0: 0.45, 1.5: 0.2}.get(border_cost(token), 0.0)


def part_chunks(seconds):
    """The length of a part with this much speech (speech_seconds and pauses).

    Measured on 146 parts: the words end after 0.54 * seconds + 1.12. With 0.9 to 1.25 s left after them 3 of 35 parts lose words, with
    less every second one. With more Realita begins its sentence again; the word check ends such a part in the pause before that."""
    return max(4, math.ceil((0.54 * seconds + 1.12 + 0.9) / CHUNK_SECONDS))


def divide(tokens):
    """Cut [(word, seconds, direction)] into parts: [(first, last + 1, chunks)].

    A part is a whole sentence, or two or three short ones. Only a sentence that needs more than 8 chunks is cut, at a comma when there is one.
    """
    best = [(0.0, 0, 0)] + [(math.inf, 0, 0)] * len(tokens)
    for last in range(1, len(tokens) + 1):
        speech = 0.0
        for first in range(last - 1, -1, -1):
            speech += tokens[first][1] + (pause(tokens[first][0]) if first < last - 1 else 0.0)
            chunks = part_chunks(speech)
            if chunks > 10 and first < last - 1:
                break
            late = sum(direction is not None for _, _, direction in tokens[first + 1:last])
            inner = sum(border_cost(token) == 0.0 for token, _, _ in tokens[first:last - 1])
            cost = (best[first][0] + 0.6 + {4: 0.5, 5: 0.0, 6: 0.0, 7: 0.2, 8: 0.5}.get(chunks, 2.0 * (chunks - 6)) + 0.3 * inner + 0.8 * late
                    + border_cost(tokens[last - 1][0], tokens[last][0] if last < len(tokens) else None))
            if cost < best[last][0]:
                best[last] = (cost, first, chunks)
    parts, last = [], len(tokens)
    while last:
        _, first, chunks = best[last]
        parts.insert(0, (first, last, chunks))
        last = first
    return parts


def speech_segments(text, language, speed="normal"):
    """[(chunks, words, direction or None)] for text the model speaks itself."""
    base, groups = language, []  # one group: a silent action, or words of one language
    for direction, words in re.findall(r"(?:\[([^\]]+)\])?([^\[]*)", text):
        direction = direction.strip().rstrip(".") or None
        words = re.sub(r"\s+", " ", words).strip()
        if not re.search(r"\w", words):
            if direction:
                groups.append((None, direction))
            continue
        language = part_language(words, base)
        if not groups or groups[-1][0] != language:
            groups.append((language, []))
        tokens = spoken_tokens(words, language)
        seconds = [speech_seconds(token, language) / SPEEDS[speed] for token in tokens]
        slower = max(1.0, 2 * CHUNK_SECONDS / sum(seconds)) if direction else 1.0  # an action needs time, also with one word
        groups[-1][1].extend((token, time * slower, direction if index == 0 else None) for index, (token, time) in enumerate(zip(tokens, seconds)))
    out = []
    for language, items in groups:
        if language is None:
            out.append((3, "", items))
            continue
        for first, last, chunks in divide(items):
            directions = [d for _, _, d in items[first:last] if d]
            out.append((chunks, ("" if language in NO_SPACES else " ").join(t for t, _, _ in items[first:last]), ", then ".join(directions) or None))
    if not out:
        raise ValueError("Realita: write the words the person should say in the prompt box (or connect a recording and choose lip-sync).")
    return out


def audio_segments(words, seconds, marks=()):
    """Cut a transcribed recording at the pauses nearest to the official 85-frame rhythm: [(chunks, text, (start, end))].

    marks: the times of typed directions; a part starts at each of them when the rhythm allows it.
    """
    total = max(1, math.ceil((math.ceil(seconds * FPS) - TAIL_FRAMES) / CHUNK_FRAMES))
    out, at = [], 0
    while at < total:
        rest = total - at
        if rest <= SEGMENT_CHUNKS + 1:
            take = rest
        else:
            def quality(chunks):
                cut = (at + chunks) * CHUNK_SECONDS
                before = max((w[1] for w in words if (w[0] + w[1]) / 2 < cut), default=0.0)
                after = min((w[0] for w in words if (w[0] + w[1]) / 2 >= cut), default=seconds)
                ends = any(w[2].rstrip().endswith((".", "!", "?", "。", "！", "？")) and abs(w[1] - before) < 1e-6 for w in words)
                asked = any(0 <= mark - cut < CHUNK_SECONDS for mark in marks)
                return min(1.0, max(0.0, after - before)) + 0.35 * ends + 2.0 * asked - 0.12 * abs(chunks - SEGMENT_CHUNKS) - (0 if asked or chunks > 3 else 9)
            take = max((c for c in ((2, 3, 4, 5, 6, 7) if marks else (4, 5, 6, 7)) if c <= rest - 2), key=quality)
        start, end = at * CHUNK_SECONDS, (at + take) * CHUNK_SECONDS if at + take < total else math.inf
        text = "".join(w[2] for w in words if start <= (w[0] + w[1]) / 2 < end).strip()
        out.append((take, text, (start, end)))
        at += take
    return out


def timed_directions(text):
    """Split "0:12 raises his hand" lines from the general direction: (general text, [(seconds, direction)])."""
    general, timed = [], []
    for line in text.splitlines():
        match = re.match(r"\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*s?\s*[-:]?\s+(\D.*)", line)
        if match and (match.group(1) or "." in match.group(2) or re.match(r"\s*\d+\s*s\b", line)):
            timed.append((int(match.group(1) or 0) * 60 + float(match.group(2)), match.group(3).strip().strip("[]").rstrip(". ")))
        elif line.strip():
            general.append(line.strip())
    return " ".join(general), timed


# ---------------------------------------------------------------------------
# the script
# ---------------------------------------------------------------------------

def gestures(level, count, seed, pos, hands=True):
    """One gesture per segment without direct repeats; the first one is always small. hands: the hands are free to move."""
    rng = random.Random(seed)
    hand = HANDS if hands else []
    pool = {"calm": CALM, "natural": FACE * 2 + BODY + hand[:3], "lively": FACE + BODY * 2 + hand * 2}[level]
    out, bag = [], []
    while len(out) < count:
        if not bag:
            bag = list(dict.fromkeys(rng.sample(pool, len(pool)))) if level != "natural" else rng.sample(pool, len(pool))
        pick = next((g for g in bag if not out or g != out[-1]), bag[0])
        bag.remove(pick)
        out.append(pick)
    if count and level != "calm":
        out[0] = FACE[0]  # fits a cheerful and a serious text
    phrases = []
    for g in out:
        g = g.replace("{pos}", pos)
        phrases.append(f"{rng.choice(MANNER)} {g}" if g.split()[0] in MANNER_VERBS and rng.random() < 0.6 else g)
    return phrases


def build_script(mode, segments, desc=None, language="English", voice="", direction="", level="natural", seed=0):
    """The official JSON script. segments: [(chunks, words, direction or None)]."""
    desc = desc or PLAIN
    subject = desc["SUBJECT"]
    he, pos = PRONOUNS.get(subject, ("It", "its"))
    default_voice = {"man": "a natural low-pitched male voice", "boy": "a natural young male voice", "woman": "a natural medium-pitched female voice",
                     "girl": "a natural young female voice"}.get(subject, "a natural medium-pitched voice")
    voice = voice.strip().rstrip(".") or default_voice
    short = f"<Subject 1> {desc['SHORT']}"
    framing = desc["FRAMING"]
    shot = f"A {desc['SHOT']} frames {short}" if desc.get("SHOT") else f"The fixed shot of <Picture 1> frames {short}"
    task = {"Ref2VA": "[reference generation]", "RefA2VA": "[reference generation + audio reference]", "RefA2V": "[reference generation + audio reuse]"}[mode]
    audio = {
        "Ref2VA": "",
        "RefA2VA": "<Audio 1> is the reference audio track providing <Subject 1> (S1)'s vocal timbre, characterized by a natural voice; the original signal is not copied.\n",
        "RefA2V": f"<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human voice in {language}.\n"}[mode]
    how = {
        "Ref2VA": "<Subject 1> speaks in the fixed composition, with <Picture 1> directing visual staging and composition.",
        "RefA2VA": "<Subject 1> speaks in the fixed composition, with <Picture 1> directing visual staging and composition and <Audio 1> providing vocal reference without copying the original signal.",
        "RefA2V": "<Subject 1> speaks in the fixed composition, with <Picture 1> directing visual staging and composition while maintaining the unchanged 1:1 playback of <Audio 1>."}[mode]
    keep = {
        "Ref2VA": "",
        "RefA2VA": "<Audio 1>: reference - vocal timbre and natural cadence guide the newly written target dialogue while the original signal is not copied.\n",
        "RefA2V": "<Audio 1>: fully_copy - the entire source signal, including its layers, order, and timing, is the complete unchanged final track, with no sound added, removed, replaced, or redesigned.\n"}[mode]
    sound = ("The complete synchronized target soundtrack is kept unchanged as the final audio track, preserving the entire original signal with no added, removed, or redesigned sound."
             if mode == "RefA2V" else "Quiet indoor room tone sits beneath clear close-miked speech, with no music.")
    # The pose of the photo is only the start: stated as a fact, a raised hand stays up and ignores every direction.
    hands = desc["HANDS"].strip()
    start = f"Initially {hands[0].lower()}{hands[1:]}" if hands else ""
    look = " ".join(p for p in (desc["LOOK"], start) if p)
    rest = f"<Subject 1> returns to a relaxed resting pose between gestures, with natural lip sync and blinking, and {pos} lips rest gently closed whenever no word is spoken."
    # In a long take the model lets small figures of the background walk in and turns them into a copy of the person.
    others = desc.get("OTHERS", "none").strip().rstrip(".")
    alone = ("<Subject 1> is the only person in the whole video and the place behind stays empty and still." if re.match(r"(none|no\b|nobody)", others, flags=re.I) else
             f"In the background: {others}. They stay far away, small and in their places in the whole video, and <Subject 1> stays the only person in the foreground.")
    global_text = (
        "subject_definitions:\n"
        f"<Picture 1> serves as the visual and shot-planning reference for [Shot 1], establishing {framing}. {desc['SCENE']} It is not a literal video frame.\n"
        f"<Subject 1> is defined as the {subject} in <Picture 1>: {look}\n{audio}\n"
        f"summary:\n{task} {shot}. {how}\n\n"
        "retention_analysis:\n"
        "<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, background and lighting remain consistent; it is not a literal frame. "
        "Keep the frame locked and preserve the reference composition, with the subject at the same size and place in the frame, from the first to the last frame.\n"
        f"<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit and accessories remain consistent.\n{keep}\n"
        f"detailed_description:\n[Shot 1] Static Shot. {framing}. {look} {desc['SCENE']} {alone} {rest} The camera is locked for the whole video.\n\n"
        f"overall_soundscape:\n{sound}\n\nnon_diegetic_music:\nN/A")
    says = {"Ref2VA": f"speaks in {voice}", "RefA2VA": "speaks in a voice matching <Audio 1>", "RefA2V": "speaks in the voice of <Audio 1>"}[mode]
    direction = direction.strip().rstrip(".")
    # Automatic hand gestures out of crossed arms, with something in the hands or from outside the picture come out deformed.
    acts = gestures(level, len(segments), seed, pos, not re.search(r"cross|fold|clasp|interlock|hold|grip|carr|pocket|behind|lean|outside|out of|not visible|hidden|cropped", hands, flags=re.I))
    out, frame = [], -1
    for index, (chunks, words, cue) in enumerate(segments):
        act = (cue or acts[index]).strip().rstrip(".")
        act = re.sub(r"^(he|she|they|it)\s+", "", act, flags=re.I)
        look_at = "" if re.search(r"camera|look|gaze|glance|eyes closed", act) else ", looking at the camera"
        text = f"[Shot 1] Static Shot. {shot}. <Subject 1> {act}{look_at}."
        if direction:
            text += f" {he} {'keep' if he == 'They' else 'keeps'} this performance: {direction}."
        text += f" <Subject 1> (S1) {says}: <d>[{part_language(words, language)}] {words}</d>" if words else f" <Subject 1> stays silent with {pos} lips gently closed."
        if index == len(segments) - 1:
            text += f" Then {he.lower()} {'return' if he == 'They' else 'returns'} to a relaxed resting pose with {pos} lips gently closed."
        frame += chunks * CHUNK_FRAMES + (TAIL_FRAMES if index == len(segments) - 1 else 0)
        out.append({"end_frame": frame, "motion_text": text})
    return {"task": mode, "fps": FPS, "global_text": global_text, "segments": out}


# ---------------------------------------------------------------------------
# transcription
# ---------------------------------------------------------------------------

@torch.inference_mode()
def speech_windows(speech, longest=29.0, earliest=16.0):
    """Cut 16 kHz sound into parts Whisper can hear at once (30 s), at the quietest moment. Silent parts are left out: [(first, last sample)]."""
    hop = 800
    level = speech[:len(speech) // hop * hop].view(-1, hop).float().pow(2).mean(1).sqrt()
    smooth = torch.nn.functional.avg_pool1d(level[None], 5, 1, 2, count_include_pad=False)[0] if len(level) else level
    out, at = [], 0
    while at < len(speech):
        end = len(speech)
        if end - at > longest * 16000:
            a, b = (at + int(earliest * 16000)) // hop, (at + int(longest * 16000)) // hop
            end = (a + int(smooth[a:b].argmin())) * hop + hop // 2
        if end - at >= 1600 and float(speech[at:end].abs().max()) > 0.004:
            out.append((at, end))
        at = end
    return out


def align_words(model, tokenizer, heads, encoded, prompt, tokens, seconds, language):
    """[(start, end, " word")] of one window: the path of the alignment heads through the sound (dynamic time warping).

    Only these ten heads are computed. The Transformers pipeline keeps every attention map of the model for the same result.
    """
    from transformers.models.whisper.generation_whisper import _dynamic_time_warping, _median_filter
    from transformers.models.whisper.tokenization_whisper import _combine_tokens_into_words
    maps, hooks = {}, []

    def listen(layer, chosen):
        def hook(attn, args, kwargs, output):
            hidden, sound = args[0] if args else kwargs["hidden_states"], kwargs["key_value_states"]
            split = lambda x: x.view(x.shape[1], attn.num_heads, attn.head_dim).transpose(0, 1)[chosen].float()  # noqa: E731
            score = split(attn.q_proj(hidden) * attn.scaling) @ split(attn.k_proj(sound)).transpose(1, 2)
            maps[layer] = score.softmax(-1)
        return hook

    for layer in sorted({a for a, _ in heads}):
        hooks.append(model.model.decoder.layers[layer].encoder_attn.register_forward_hook(listen(layer, [b for a, b in heads if a == layer]), with_kwargs=True))
    try:
        end = model.generation_config.eos_token_id
        end = end[0] if isinstance(end, (list, tuple)) else end
        ids = torch.tensor([prompt + tokens + [end]], device=encoded.device)
        model.model.decoder(input_ids=ids, encoder_hidden_states=encoded, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    weights = torch.cat([maps[layer] for layer in sorted(maps)])[:, :, :max(2, math.ceil(seconds * 50))]
    weights = _median_filter(weights, 7)
    std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
    matrix = ((weights - mean) / std.clamp_min(1e-6)).mean(0)[len(prompt) - 1:-1]
    rows, columns = _dynamic_time_warping(-matrix.double().cpu().numpy())
    starts = columns[np.pad(np.diff(rows), (1, 0), constant_values=1).astype(bool)] / 50
    words, parts, _ = _combine_tokens_into_words(tokenizer, tokens, language.lower())
    edges = np.cumsum([0] + [len(part) for part in parts])
    return [(float(starts[a]), float(starts[min(b, len(starts) - 1)]), word) for word, a, b in zip(words, edges[:-1], edges[1:])]


def load_whisper(path):
    """(model in system RAM, tokenizer, feature extractor, generation settings) of a Whisper large-v3 file."""
    from transformers import GenerationConfig, WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast
    sd = comfy.utils.load_torch_file(path)
    if "model.decoder.embed_tokens.weight" not in sd:
        raise ValueError("Realita: select the full Whisper large-v3 file (LongCat_Whisper_Large_V3_fp16.safetensors).")
    config = WhisperConfig.from_json_file(os.path.join(ASSETS, "config.json"))
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = WhisperForConditionalGeneration(config)
    sd.setdefault("proj_out.weight", sd["model.decoder.embed_tokens.weight"])
    model.load_state_dict(sd, strict=True, assign=True)
    with open(os.path.join(ASSETS, "generation_config.json"), encoding="utf-8") as handle:
        settings = json.load(handle)
    model.generation_config = GenerationConfig.from_dict(settings)
    tokenizer = WhisperTokenizerFast(tokenizer_file=os.path.join(ASSETS, "tokenizer.json"), pad_token="<|endoftext|>")
    return model.eval(), tokenizer, WhisperFeatureExtractor(feature_size=128), settings


def best_language(candidates):
    """The code with the most convincing transcript. candidates: [(code, probability of the language, mean log probability of its transcript)]"""
    return max(candidates, key=lambda c: c[2])[0]


def spoken_language(model, settings, extractor, pieces, device, dtype):
    """The language code of a recording from its first minutes.

    The language guess of Whisper follows the accent: English with a Turkish accent is "Turkish" with 80 %. So every language with
    a real chance writes the words down, and the transcript that Whisper itself finds most likely decides.
    """
    from transformers.modeling_outputs import BaseModelOutput
    start, special = settings["decoder_start_token_id"], settings["decoder_start_token_id"] - 1
    codes = sorted((token, key.strip("<|>")) for key, token in settings["lang_to_id"].items())
    encoded = [model.model.encoder(extractor([piece.numpy()], sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype)).last_hidden_state for piece in pieces]
    logits = lambda sound, ids: model(encoder_outputs=BaseModelOutput(last_hidden_state=sound), decoder_input_ids=torch.tensor([ids], device=device)).logits[0].float()  # noqa: E731
    chance = torch.stack([logits(sound, [start])[-1][[token for token, _ in codes]].softmax(-1) for sound in encoded]).mean(0).tolist()
    likely = sorted(((p, code) for p, (_, code) in zip(chance, codes)), reverse=True)[:3]
    likely = [(p, code) for p, code in likely if p >= LIKELY_LANGUAGE] or likely[:1]
    if len(likely) == 1:
        return likely[0][1]
    candidates = []
    for p, code in likely:
        prompt = [start, settings["lang_to_id"][f"<|{code}|>"], settings["task_to_id"]["transcribe"], settings["no_timestamps_token_id"]]
        total, count = 0.0, 0
        for sound in encoded:
            ids = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=sound), language=code, task="transcribe", return_timestamps=False, do_sample=False)
            tokens = [t for t in ids[0].tolist() if t < special]
            if tokens:
                chances = logits(sound, prompt + tokens)[len(prompt) - 1:-1].log_softmax(-1)
                total += float(chances.gather(1, torch.tensor(tokens, device=device)[:, None]).sum())
                count += len(tokens)
        candidates.append((code, p, total / count if count else float("-inf")))
    return best_language(candidates)


@torch.inference_mode()
def transcribe(path, speech, language="auto"):
    """Word times of a recording with a Whisper large-v3 file. speech: mono 16 kHz. Returns ([(start, end, " word")], language)."""
    from transformers.modeling_outputs import BaseModelOutput
    speech = speech.float().cpu()
    windows = speech_windows(speech)
    if not windows:
        return [], "English" if language == "auto" else language
    device = mm.get_torch_device()
    model, tokenizer, extractor, settings = load_whisper(path)
    mm.free_memory(6 * 1024 ** 3, device)
    batch = 4 if device.type == "cpu" or mm.get_free_memory(device) > 7 * 1024 ** 3 else 1
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    model = model.to(device, dtype)
    words = []
    try:
        for first in range(0, len(windows), batch):
            mm.throw_exception_if_processing_interrupted()
            group = windows[first:first + batch]
            mel = extractor([speech[a:b].numpy() for a, b in group], sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype)
            if language == "auto":
                code = spoken_language(model, settings, extractor, [speech[a:b] for a, b in windows[:4]], device, dtype)
                language = WHISPER_LANGUAGES.get(code, code)
            code = next((k for k, v in WHISPER_LANGUAGES.items() if v == language), language)
            encoded = model.model.encoder(mel).last_hidden_state
            ids = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=encoded), language=code, task="transcribe", return_timestamps=False, do_sample=False)
            special = settings["decoder_start_token_id"] - 1  # <|endoftext|>: everything from here on is not text
            prompt = [settings["decoder_start_token_id"], settings["lang_to_id"][f"<|{code}|>"], settings["task_to_id"]["transcribe"], settings["no_timestamps_token_id"]]
            for index, (a, b) in enumerate(group):
                tokens = [t for t in ids[index].tolist() if t < special]
                if tokens:
                    found = align_words(model, tokenizer, settings["alignment_heads"], encoded[index:index + 1], prompt, tokens, (b - a) / 16000, language)
                    words += [(a / 16000 + start, a / 16000 + end, word) for start, end, word in found]
    finally:
        del model
        mm.soft_empty_cache()
    seconds, out, last = len(speech) / 16000, [], 0.0
    for start, end, word in words:
        start = min(seconds, max(last, start))
        out.append((start, min(seconds, max(start, end)), word))
        last = start
    return out, language


def whisper_path(name):
    return folder_paths.get_full_path_or_raise("audio_encoders", name)

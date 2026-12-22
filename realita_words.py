"""Word check of SenseNova Realita: does a finished part of the video say every word of its script?

Realita sometimes leaves words out, garbles them or begins its sentence again, also with its official scripts and the full bf16
weights. Whisper large-v3 (the file that also writes the transcripts) reads the sound of a part against the script. A word is lost
when Whisper neither writes it nor finds it likely at its place; a word that is only spelled in another way stays likely. The
sampler then steps back to the start of the part and makes it again with other noise.
"""

import contextlib
import difflib
import itertools
import math
import re
import unicodedata

import torch

import comfy.model_management as mm

from .realita_script import align_words, load_whisper

LONGEST = 29.0          # seconds Whisper hears at once
NO_SPACES = ("zh", "yue", "ja", "th", "lo", "km", "my")
UNLIKELY = 0.003        # words that are there, also numbers written as digits, stay above it
CERTAIN = 0.3           # a word that is missing in the transcript is there after all when it is that likely (small words between others)
END_REST = 0.6     # seconds the video goes on after its last word
LONG_END = 2.0     # a longer silence at the end is wanted
UNLIKELY_SIGN = 0.1     # scripts without spaces: characters that are there are close to 1
ALIKE = 0.6             # names and unusual words are often spelled in another way
MOVE_ROOM = 2 * 1024 ** 3


def spoken_words(motion_text):
    """(words, language) of a motion prompt, or ("", "") for a silent part."""
    found = re.findall(r"<d>\s*(?:\[([^\]]*)\])?(.*?)</d>", motion_text, flags=re.S)
    return " ".join(words.strip() for _, words in found).strip(), next((language.strip() for language, _ in found if language), "English")


def plain(text):
    """Letters and digits only, without accents and case."""
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in text if c.isalnum())


def heard_words(heard):
    return [w for w in map(plain, re.split(r"[\s\-\u2013\u2014]+", heard)) if w]


def alike(word, there):
    return word in "".join(there) or any(difflib.SequenceMatcher(None, word, w, autojunk=False).ratio() >= ALIKE for w in there)


def lost_words(expected, heard, spaces=True):
    """[(word, instead)] of the expected words that were not heard; instead: what was heard in the place of a single word.
    expected: [(word, probability)] in order; heard: the transcript."""
    if not spaces:
        signs = [(sign, p) for word, p in expected for sign in plain(word)]
        blocks = difflib.SequenceMatcher(None, [s for s, _ in signs], list(plain(heard)), autojunk=False).get_opcodes()
        # one wrong character is another spelling of the same sound
        return [("".join(s for s, _ in signs[a:b]), "") for kind, a, b, _, _ in blocks if kind in ("delete", "replace") and b - a > 1 and min(p for _, p in signs[a:b]) < UNLIKELY_SIGN]
    words, said, lost = [plain(word) for word, _ in expected], heard_words(heard), []
    for kind, a, b, c, d in difflib.SequenceMatcher(None, words, said, autojunk=False).get_opcodes():
        if kind not in ("delete", "replace"):
            continue
        there = said[c:d]
        # "ten" written as 10: beside missing words the number stays likelier than they are
        limit = CERTAIN if not any(w.isdigit() for w in there) else 0.0 if b - a == 1 else UNLIKELY
        for i in range(a, b):
            word = words[i]
            if word and not any(s.isdigit() for s in word) and expected[i][1] < limit and not alike(word, there):
                lost.append((expected[i][0].strip(), " ".join(there) if b - a == 1 else ""))
    return lost


def added_words(expected, heard, spaces=True):
    """What was said after the last expected word. With time to spare Realita begins its sentence again, and the next part suffers."""
    words = [plain(word) for word, _ in expected]
    said = heard_words(heard)
    if not spaces:
        words, said = list("".join(words)), list(plain(heard))
    ends = [(m.a + m.size, m.b + m.size) for m in difflib.SequenceMatcher(None, words, said, autojunk=False).get_matching_blocks() if m.size]
    if not ends:
        return ""
    a, c = ends[-1]
    rest = said[c:]
    if "".join(words[a:]) == "".join(rest):
        return ""
    rest = rest[len(words) - a:]  # what stands in the place of the last words is another spelling or a lost word, not an extra one
    return (" " if spaces else "").join(rest) if spaces or len(rest) > 1 else ""


def pause_after(speech, end):
    """The silence after the last word: (its start, the time the voice begins again or None), in seconds. None: other sound hides it.

    speech: the sound of the part (16 kHz), end: the time of the last word."""
    frame = 320  # 20 ms
    level = speech[:len(speech) // frame * frame].reshape(-1, frame).float().square().mean(dim=-1).sqrt()
    if len(level) < 10:
        return None
    limit = 0.1 * float(torch.quantile(level, 0.9))
    if float(torch.quantile(level, 0.05)) > 0.5 * limit:
        return None  # sound behind the voice: pauses cannot be told
    loud = (level > limit).tolist()
    at = min(len(loud), max(0, round((end - 0.15) * 50)))
    while at < len(loud) and any(loud[at:at + 5]):  # the last word fades out
        at += 1
    quiet = at
    while at < len(loud) and sum(loud[at:at + 5]) < 4:
        at += 1
    return quiet / 50, at / 50 if at < len(loud) else None


def quiet_border(speech, end, step, count):
    """How many of the `count` steps (of `step` seconds) of a part to keep, so that it ends in the pause after its last word.

    The next part starts from the last step alone. When a word is on its way there, the next part loses its own first words.
    count: it ends in silence; 0: no border lies in a pause."""
    pause = pause_after(speech, end)
    if pause is None:
        return count
    quiet, again = pause
    if again is None:
        return count if quiet < len(speech) // 320 / 50 else 0
    keep = int((again + 0.02) / step)
    return keep if 0 < keep and keep * step >= quiet else 0


def closing(speech, end):
    """How many seconds of the last part to keep: its words and a short rest. Later the mouth opens for a sentence that never comes.
    A long silence is what the script asked for and stays."""
    total, pause = len(speech) / 16000, pause_after(speech, end)
    if pause is None or pause[1] is None and total - pause[0] > LONG_END:
        return total
    quiet, again = pause
    return min(total, quiet + END_REST, total if again is None else max(quiet, again - 0.1))


@contextlib.contextmanager
def moved(module, device):
    """The weights of a module on another device for a moment; the originals stay where they are."""
    home = [(t, t.data) for t in itertools.chain(module.parameters(), module.buffers())]
    copies = {}
    try:
        for t, data in home:
            key = (data.data_ptr(), data.shape)
            if key not in copies:
                copies[key] = data.to(device)
            t.data = copies[key]
        yield
    finally:
        copies.clear()
        for t, data in home:
            t.data = data


class WordCheck:
    """Whisper in system RAM; its two halves visit the GPU one after the other, so it fits next to the video model."""

    def __init__(self, path, device):
        self.device = device
        self.spellings = set()
        self.dtype = torch.float32 if device.type == "cpu" else torch.float16
        self.model, self.tokenizer, self.extractor, self.settings = load_whisper(path)
        if self.dtype == torch.float32:
            self.model.float()

    def likelihood(self, tokens, language, encoded, prompt):
        """[(word, probability)] of the expected words at their place, punctuation left out."""
        from transformers.models.whisper.tokenization_whisper import _combine_tokens_into_words
        from transformers.modeling_outputs import BaseModelOutput
        ids = torch.tensor([prompt + tokens], device=self.device)
        scores = self.model(decoder_input_ids=ids, encoder_outputs=BaseModelOutput(last_hidden_state=encoded), use_cache=False).logits[0]
        scores = scores[len(prompt) - 1:-1].float().log_softmax(-1).gather(1, ids[0, len(prompt):, None])[:, 0].tolist()
        words, parts, _ = _combine_tokens_into_words(self.tokenizer, list(tokens), language)
        out, at = [], 0
        for word, part in zip(words, parts):
            own = [scores[at + i] for i, token in enumerate(part) if not re.fullmatch(r"[^\w\ufffd]+", self.tokenizer.decode([token]))]
            at += len(part)
            if own:
                out.append((word, math.exp(min(own))))
        return out

    @torch.inference_mode()
    def listen(self, speech, text, language):
        """(the words of `text` that are missing in `speech`, words that were said after the end of `text`, where `text` ended in seconds).
        speech: mono 16 kHz."""
        from transformers.models.whisper.tokenization_whisper import LANGUAGES, TO_LANGUAGE_CODE
        code = TO_LANGUAGE_CODE.get(language.lower())
        spaces = code not in NO_SPACES
        if f"<|{code}|>" not in self.settings["lang_to_id"] or not plain(text) or len(speech) > LONGEST * 16000:
            return [], "", None
        if not spaces:
            text = re.sub(r"[^\w]+", "", text)  # Whisper writes these languages without punctuation
        settings, model = self.settings, self.model
        tokens = self.tokenizer.encode(" " + text if spaces else text, add_special_tokens=False)
        if len(tokens) > 400:
            return [], "", None
        from transformers.modeling_outputs import BaseModelOutput
        mm.soft_empty_cache()
        if self.device.type != "cpu" and mm.get_free_memory(self.device) < MOVE_ROOM:
            mm.free_memory(MOVE_ROOM, self.device)
        prompt = [settings["decoder_start_token_id"], settings["lang_to_id"][f"<|{code}|>"], settings["task_to_id"]["transcribe"], settings["no_timestamps_token_id"]]
        mel = self.extractor([speech.float().cpu().numpy()], sampling_rate=16000, return_tensors="pt").input_features.to(self.device, self.dtype)
        with moved(model.model.encoder, self.device):
            encoded = model.model.encoder(mel).last_hidden_state
        # generate() works on the device of the model's first weight, which is the first small layer of the encoder
        with moved(model.model.encoder.conv1, self.device), moved(model.model.decoder, self.device), moved(model.proj_out, self.device):
            expected = self.likelihood(tokens, LANGUAGES[code], encoded, prompt)
            ids = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=encoded), language=code, task="transcribe", return_timestamps=False, do_sample=False)
            ids = [t for t in ids[0].tolist() if t < settings["decoder_start_token_id"] - 1]
            heard = self.tokenizer.decode(ids)
            added, end = added_words(expected, heard, spaces), None
            times = align_words(model, self.tokenizer, settings["alignment_heads"], encoded, prompt, ids, len(speech) / 16000, LANGUAGES[code]) if ids else []
            rest = len(added.split() if spaces else added)
            while times and rest > 0:
                rest -= len(heard_words(times.pop()[2])) if spaces else len(plain(times.pop()[2]))
            end = times[-1][1] if times else None
        # the same other word again, with other noise: that is how Whisper writes this word (a name)
        lost = [pair for pair in lost_words(expected, heard, spaces) if pair not in self.spellings]
        self.spellings.update((word, instead) for word, instead in lost if instead)
        return [word for word, _ in lost], added, end

    def close(self):
        self.model = None
        mm.soft_empty_cache()

"""CPU checks for the Realita script format, chunk layout, picture policy, sound windows and the memory plan."""
import json
import math
import re
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image

from custom_nodes.SECoursesAudioTools import realita_nodes as rn
from custom_nodes.SECoursesAudioTools import realita_script as rw
from custom_nodes.SECoursesAudioTools import realita_stream as rs
from custom_nodes.SECoursesAudioTools import realita_words as ww

GB = 1024 ** 3


class FakeAudioVAE:
    """One latent per 800 samples: the mean of the samples, so windows can be checked exactly."""

    def __init__(self):
        self.windows = []

    def encode(self, waveform):  # [B, L, 2]
        self.windows.append(tuple(waveform.shape))
        z = waveform.movedim(-1, 1).reshape(waveform.shape[0], 2, -1, 800).mean(-1)
        return z[:, None].expand(-1, 32, -1, -1)

    def decode(self, z):  # [B, 32, 2, T] -> [B, L, 2]
        self.windows.append(tuple(z.shape))
        return z[:, 0].repeat_interleave(800, dim=-1).movedim(1, -1)


class RealitaTests(unittest.TestCase):
    def test_an_accent_does_not_decide_the_language(self):
        # measured: an English lecture with a Turkish accent
        self.assertEqual(rw.best_language([("tr", 0.801, -1.062), ("en", 0.188, -0.093)]), "en")

    def test_language_ignores_directions_and_follows_the_script_of_each_part(self):
        self.assertEqual(rw.detect_language("[leans forward and raises his hand to the camera] Merhaba, hoş geldiniz."), "Turkish")
        segments = rw.speech_segments("Let's count together now. [raises one finger] 一，二，三，四，五。 [nods] And that is all for today.", "English")
        texts = [s["motion_text"] for s in rw.build_script("Ref2VA", segments, None, "English")["segments"]]
        self.assertEqual([t.split("<d>[")[1].split("]")[0] for t in texts], ["English", "Chinese", "English"])
        self.assertEqual(rw.part_language("東京", "Japanese"), "Japanese")

    def test_a_part_starts_at_a_typed_time_and_keeps_every_direction(self):
        words = [(i * 0.4, i * 0.4 + 0.35, f" word{i}") for i in range(75)]
        for mark in (6.0, 12.0, 17.5, 21.3):
            starts = [start for _, _, (start, _) in rw.audio_segments(words, 30.0, [mark])]
            self.assertTrue(any(0 <= mark - s < rw.CHUNK_SECONDS for s in starts), (mark, starts))
        self.assertTrue(all(c >= 4 for c, _, _ in rw.audio_segments(words, 30.0)[:-1]))

    def test_a_script_list_is_recognised_in_any_layout(self):
        self.assertTrue(rn.is_script('[\n  {"global_text": "x", "segments": []}]'))
        self.assertFalse(rn.is_script("[nods] Hello there."))
        self.assertTrue(rn.is_script('[{"end_frame": 84, "motion_text": "He speaks."}]'))  # incomplete: a clear error, never spoken words
        self.assertFalse(rn.is_script(None))

    def test_history_is_locked_without_comfy_pinning_within_the_ram_limit(self):
        """--disable-pinned-memory: the block is locked by us, stops at the RAM limit and is released again."""
        locked = []
        runtime = SimpleNamespace(cudaHostRegister=lambda ptr, size, flags: locked.append(ptr) or 0,
                                  cudaHostUnregister=lambda ptr: locked.remove(ptr) or 0)
        blocks = [torch.empty(1024, dtype=torch.int8) for _ in range(4)]
        ram = SimpleNamespace(total=100 * 1024 ** 3, available=4 * 1024 ** 3 + 2500)
        with mock.patch.object(rs.mm, "MAX_PINNED_MEMORY", -1), mock.patch.object(torch.cuda, "cudart", lambda: runtime), \
                mock.patch.object(rs.psutil, "virtual_memory", lambda: ram):
            pinned = rs.pin_history(iter(blocks))
            self.assertEqual(locked, [b.data_ptr() for b in blocks[:2]])
            for unpin, t in pinned:
                unpin(t)
        self.assertEqual(locked, [])

    def script(self, ends, **extra):
        return json.dumps({"global_text": "a man", "segments": [{"end_frame": e, "motion_text": f"part {i}"} for i, e in enumerate(ends)], **extra})

    def test_official_segment_ends_become_17_frame_chunks(self):
        text, segments = rn.parse_script(self.script([84, 169, 259]))
        self.assertEqual((text, [f for f, _ in segments]), ("a man", [85, 85, 90]))
        self.assertEqual(rn.segment_chunks(segments), ([0, 5, 10], 15))
        self.assertEqual([f for f, _ in rn.parse_script(self.script([104], fps=30))[1]], [84])

    def test_bad_scripts_say_what_is_missing(self):
        for text in ("hello", "{}", self.script([84, 84]), json.dumps({"global_text": "a", "segments": [{"end_frame": 84, "motion_text": " "}]})):
            with self.assertRaises(ValueError):
                rn.parse_script(text)

    def test_lengths_cover_the_sound_and_have_no_limit(self):
        for frames in (1, 22, 23, 1000, 24 * 60 * 30):
            aligned = rs.align_frames(frames)
            self.assertGreaterEqual(aligned, frames)
            self.assertEqual(aligned % 17, 5)
            chunks = rs.build_chunks(rs.video_latents(aligned), rs.audio_latents(aligned))
            self.assertEqual(len(chunks), (aligned - 5) // 17 + 1)  # the 5 tail frames are a short chunk of their own
            self.assertEqual({b - a for a, b, _, _ in chunks[:-1]} | {0}, {0, 5})
            self.assertEqual(chunks[-1][1] - chunks[-1][0], 2)
            self.assertEqual((chunks[0][0], chunks[0][2], chunks[-1][3]), (0, 0, rs.audio_latents(aligned)))
            self.assertTrue(all(a[1] == b[0] and a[3] == b[2] for a, b in zip(chunks, chunks[1:])))

    def test_picture_policy(self):
        self.assertEqual(rn.prepare_picture(Image.new("RGB", (4000, 3000)), 1344, 768).size, (1184, 864))
        self.assertEqual(rn.prepare_picture(Image.new("RGB", (640, 640)), 1344, 768).size, (640, 640))  # never enlarged
        wide = rn.prepare_picture(Image.new("RGB", (3000, 300), (255, 255, 255)), 1344, 768)
        self.assertLessEqual(wide.width, 4 * wide.height)
        self.assertEqual((wide.width % 32, wide.height % 32, wide.getpixel((5, 0))), (0, 0, (0, 0, 0)))

    def test_canvas_follows_the_photo(self):
        self.assertEqual(rn.canvas(1344, 768), (1344, 768))
        self.assertEqual(rn.canvas(1350, 760), (1344, 768))
        for photo in ((4000, 3000), (3000, 4000), (1000, 1000), (1080, 1920), (900, 5000), (5000, 900)):
            w, h = rn.canvas(1344, 768, photo)
            ratio = min(max(photo[0] / photo[1], 9 / 16), 16 / 9)
            self.assertEqual((w % 32, h % 32), (0, 0))
            self.assertLess(abs(w * h / (1344 * 768) - 1), 0.05, photo)
            self.assertLess(abs(w / h / ratio - 1), 0.06, photo)

    def test_audio_use_reaches_the_encoder(self):
        self.assertEqual(rn.SERealitaScript.RETURN_TYPES[3], rn.SERealitaEncode.INPUT_TYPES()["required"]["audio_use"][0])

    def test_driving_sound_never_hears_the_future(self):
        frames = rs.align_frames(24 * 40)
        chunks = rs.build_chunks(rs.video_latents(frames), rs.audio_latents(frames))
        total = chunks[-1][3]
        wave = torch.arange(total, dtype=torch.float32).repeat_interleave(800)[None].expand(2, -1)
        vae = FakeAudioVAE()
        latents = rn.encode_driving_audio(vae, wave, chunks)
        for (_, _, a0, a1), z in zip(chunks, latents):
            self.assertTrue(torch.equal(z[0, 0, 0], torch.arange(a0, a1, dtype=torch.float32)))
        self.assertTrue(all(length <= 600 * 800 and batch <= 4 for batch, length, _ in vae.windows))

    def test_sound_decode_windows_join_without_gaps(self):
        vae = FakeAudioVAE()
        z = torch.arange(1950, dtype=torch.float32).expand(1, 32, 2, -1)
        wave = rn.decode_audio(vae, z)
        self.assertTrue(torch.equal(wave[0], torch.arange(1950, dtype=torch.float32).repeat_interleave(800)))
        self.assertEqual([w[-1] for w in vae.windows], [824, 848, 374])

    def test_history_goes_to_ram_before_the_weights_do(self):
        plan = lambda total, place="auto": rn.plan_memory(total * GB, 20 * GB, 9 * GB, 4 * GB, place, GB)  # noqa: E731
        self.assertEqual(plan(48), (True, True))
        self.assertEqual(plan(32), (False, True))
        self.assertEqual(plan(24), (False, False))
        self.assertEqual(plan(32, "GPU"), (True, False))
        self.assertEqual(plan(48, "system RAM"), (False, True))

    DESC = {"SUBJECT": "man", "LOOK": "He faces the camera with short grey hair. A navy jacket.", "SCENE": "A bookcase is behind him.",
            "LOWEST": "waist", "SHOT": "horizontal medium shot",
            "FRAMING": "Horizontal medium shot, subject in the center, camera at eye level", "SHORT": "in a navy jacket at a wooden desk", "HANDS": "His hands rest on the desk.", "OTHERS": "none"}

    def test_text_is_cut_at_sentences_and_nothing_is_lost(self):
        text = ("Hello and welcome to this lesson. Today we look at how a camera sees light, why it matters, and how you can use it in your own work "
                "without buying anything new at all. Ready? [points to the left] Then let us begin right now!")
        segments = rw.speech_segments(text, "English")
        self.assertEqual(" ".join(w for _, w, _ in segments).split(), text.replace("[points to the left] ", "").split())
        self.assertEqual([d for _, _, d in segments if d], ["points to the left"])
        for chunks, words, _ in segments:
            self.assertLessEqual(rw.units(words, "English"), 17)
            self.assertGreaterEqual(chunks * rw.CHUNK_SECONDS * 2.9 + 1, rw.units(words, "English"))
        slow, fast = (sum(c for c, _, _ in rw.speech_segments(text, "English", s)) for s in ("slow", "fast"))
        self.assertGreater(slow, fast)
        with self.assertRaises(ValueError):
            rw.speech_segments("  ", "English")

    def test_parts_are_whole_sentences_with_room_for_every_word(self):
        """Measured: in tightly filled parts Realita loses the words around the borders, and a border inside a sentence is a silence in it."""
        text = ("[unfolds his arms] Welcome to the workshop. Before you touch a machine, remember three rules. [raises one finger] One: put on your safety glasses, every time. "
                "[touches his sleeve] Two: roll up loose sleeves and keep cloth away from moving parts. Three: switch the machine off and wait until it stops before you clear anything. "
                "The red stop button is always within reach. Find it first. If you are not sure, ask me. A question takes a minute. An accident takes much longer.")
        segments = rw.speech_segments(text, "English")
        self.assertTrue(all(4 <= c <= 8 for c, _, _ in segments), segments)
        for chunks, words, _ in segments:
            self.assertIn(words[-1], ".!?")
            tokens = words.split()
            spoken = (sum(rw.speech_seconds(t, "English") for t in tokens) + sum(rw.pause(t) for t in tokens[:-1])) / 1.3
            self.assertGreaterEqual(chunks * rw.CHUNK_SECONDS - spoken, 0.85, words)
        self.assertEqual(segments[0][2], "unfolds his arms")
        long = ("When you come back from the workshop in the evening and the machines have all been switched off for the night, please remember to close "
                "the windows on both sides of the hall and to put the keys back into the small box behind the door.")
        cut = rw.speech_segments(long, "English")
        self.assertTrue(len(cut) > 2 and all(c <= 9 for c, _, _ in cut), cut)
        self.assertIn("night,", [w.split()[-1] for _, w, _ in cut])
        self.assertEqual(" ".join(w for _, w, _ in cut), long)
        counted = rw.speech_segments("[raises one finger] One. [raises two fingers] Two. [raises three fingers] Three.", "English")
        self.assertEqual(", then ".join(d for _, _, d in counted), "raises one finger, then raises two fingers, then raises three fingers")
        self.assertEqual(rw.speech_segments("[waves] [smiles] Hello!", "English"), [(3, "", "waves"), (4, "Hello!", "smiles")])

    def test_speech_keeps_a_natural_pace(self):
        """Room for every word, but no long silences: they leave an open mouth."""
        text = ("Good morning, team. Please put on your safety glasses first. Check that the guard is closed, and tie back loose sleeves. "
                "Never reach across a moving blade. Wait until it stops! Any questions? Ask me now. A question takes a minute, an accident takes a year. ") * 3
        segments = rw.speech_segments(text, "English")
        words = [rw.units(w, "English") for _, w, _ in segments]
        for i in range(len(segments) - 5):
            rate = sum(words[i:i + 6]) / (sum(c for c, _, _ in segments[i:i + 6]) * rw.CHUNK_SECONDS)
            self.assertTrue(1.7 < rate < 2.6, (i, rate))
        self.assertGreater(rw.speech_seconds("Afyonkarahisarlılaştıramadıklarımızdan mısınız", "Turkish"), rw.speech_seconds("Are you there", "English"))
        self.assertGreater(rw.speech_seconds("1998", "English"), 1.0)

    def test_the_photo_pose_is_only_the_start_and_busy_hands_get_no_gestures(self):
        segments = [(5, "one two three", None)] * 40
        free = json.dumps(rw.build_script("Ref2VA", segments, {**self.DESC, "HANDS": "His right hand is raised giving a thumbs-up gesture."}, level="lively"))
        busy = json.dumps(rw.build_script("Ref2VA", segments, {**self.DESC, "HANDS": "His arms are crossed over his chest."}, level="lively"))
        self.assertIn("Initially his right hand is raised", free)
        self.assertRegex(free, r"right index finger|opens both hands")
        self.assertNotRegex(busy, r"index finger|both hands|right hand|left hand")
        away = json.dumps(rw.build_script("Ref2VA", segments, {**self.DESC, "HANDS": "Both hands are outside the frame."}, level="lively")["segments"])
        self.assertNotRegex(away, r"index finger|both hands|right hand|left hand")
        self.assertIn("arms are crossed", busy)

    def test_a_description_that_repeats_the_format_example_is_asked_again(self):
        """Qwen once put the desk lamp and the bookcase of the example into the description of another photo, and the video moved there."""
        from custom_nodes.SECoursesAudioTools import vidu_s3_nodes as vn
        for module in (rw, vn):
            example = module.DESCRIBE.split("Format example")[1].split("Rules:")[0].lower()
            self.assertTrue(all(phrase in example for phrase in module.EXAMPLE_PHRASES))
            asked = []

            def ask(prompt, answers=["SCENE: a green desk lamp", "SCENE: a [park]"]):
                asked.append(prompt)
                return answers[len(asked) - 1]
            self.assertEqual(rw.ask_without_copying(module.DESCRIBE, module.EXAMPLE_PHRASES, module.BLANK_FORM, ask), "SCENE: a park")
            self.assertEqual(asked[0], module.DESCRIBE)
            self.assertNotIn("example", asked[1])
            self.assertFalse([phrase for phrase in module.EXAMPLE_PHRASES if phrase in asked[1].lower()])
            self.assertEqual(re.findall(r"^([A-Z]+): ", module.BLANK_FORM, flags=re.M), list(module.DESCRIBE_KEYS))
            self.assertTrue(asked[1].startswith("Look at this photo.") and "\n\nRules:" in asked[1] and "FRAMING: ..." in asked[1])
            asked.clear()
            self.assertEqual(rw.ask_without_copying(module.DESCRIBE, module.EXAMPLE_PHRASES, module.BLANK_FORM, lambda p: asked.append(p) or "SCENE: a beach"), "SCENE: a beach")
            self.assertEqual(len(asked), 1)

    def test_a_long_voice_clip_is_cut_in_a_pause(self):
        wave = torch.ones(2, 60 * 1000)
        wave[:, 13_400:13_600] = 0
        self.assertEqual(rn.voice_clip(wave[:, :15_000], 1000).shape, (2, 15_000))
        end = rn.voice_clip(wave, 1000).shape[-1]
        self.assertTrue(13_400 < end <= 13_600, end)

    def test_hands_on_a_desk_are_never_a_close_shot(self):
        lines = "SUBJECT: man\nLOOK: He smiles.\nSCENE: An office.\nLOWEST: chest\nFRAMING: subject in the center\nSHORT: in a suit\nHANDS: {}\nOTHERS: none"
        self.assertEqual(rw.parse_description(lines.format("His hands rest on the wooden desk."), False)["SHOT"], "vertical medium shot")
        self.assertEqual(rw.parse_description(lines.format("His right hand is raised beside his face."), False)["SHOT"], "vertical medium close-up")
        self.assertEqual(rw.parse_description(lines.format("Both hands are outside the frame, below the desk."), False)["SHOT"], "vertical medium close-up")

    def test_a_part_can_be_made_again_from_the_same_history(self):
        """Every chunk must read the rows of the chunks it expects, also after a part was made twice."""
        for starts, count in (((0,), 9), ((0, 5, 10), 15), ((0, 1, 2, 9, 10), 24), ((0, 8, 12), 21)):
            frames = count * rs.CHUNK_FRAMES + rs.TAIL_FRAMES
            plan = rs.StreamPlan(rs.video_latents(frames), 4, 4, rs.audio_latents(frames), starts)
            slab = rs.HistorySlab(plan, 1, 1, 2, 1, 1, "cpu", "bf16", compute_dtype=torch.float32)
            made = {}  # chunk -> how it was made last

            def commit(chunk, number):
                for kind, rows in zip(("video", "audio"), plan.rows(chunk)):
                    first, _ = slab.claim(kind, chunk, rows)
                    for block in slab.store:
                        block[0][:, first:first + rows] = number
                made[chunk] = number

            def look(chunk):
                for key in plan.history(chunk):
                    first, rows = slab.entries[key]
                    for block in slab.store:
                        self.assertTrue(bool((block[0][:, first:first + rows] == made[key[1]]).all()), (starts, chunk, key))

            number = 0
            for part, first in enumerate(starts):
                stop = (starts + (count,))[part + 1]
                state, before = slab.snapshot(), dict(made)
                for attempt, plan.sound_from in enumerate(rn.HEARING):  # every try hears another stretch
                    if attempt:
                        slab.restore(state)
                        made.clear()
                        made.update(before)
                    for chunk in range(first, stop):
                        look(chunk)
                        number += 1
                        if chunk + 1 < stop:
                            commit(chunk, number)
                if stop < count:
                    commit(stop - 1, number)

    def test_word_check_tells_lost_words_from_other_spellings(self):
        def lost(expected, heard, low=(), spaces=True):
            words = expected.split() if spaces else list(expected)
            return [word for word, _ in ww.lost_words([(word, 0.0001 if word.strip(".,:?!") in low else 0.5) for word in words], heard, spaces)]

        text = "Our planner puts every task, every deadline and every person on one page."
        self.assertEqual(lost(text, text), [])
        self.assertEqual(lost(text, "Our planner puts every deadline and every person on one page.", ["task"]), ["task,"])
        self.assertEqual(lost(text, "Our plan retasks every deadline and every person on one page.", ["planner", "puts", "task"])[0], "puts")
        self.assertEqual(lost("until it stops before you clear anything.", "That's clear before you clear anything.", ["until", "stops"]), ["until", "stops"])
        self.assertEqual(lost("Two: roll up loose sleeves", "2. Roll up loose sleeves", ["Two"]), [])
        self.assertEqual(lost("Two: roll up loose sleeves", "Roll up loose sleeves", ["Two"]), ["Two:"])
        self.assertEqual(lost("I am Furkan Gözükara today", "I am Furkan Gazakara today", ["Gözükara"]), [])
        self.assertEqual(lost("Merhaba, bugün çok güzel", "merhaba bugun cok güzel", ["bugün", "çok"]), [])
        self.assertEqual(lost("只要认准北方就不会迷路", "就不会迷方", "只要认准北方路", False), ["只要认准北方"])
        self.assertEqual(ww.lost_words([("我", 0.96), ("接着", 0.99), ("写", 0.93), ("她", 0.05), ("敲", 0.76), ("门", 0.62)], "我接着写", False), [("她敲门", "")])
        # what was heard in the place of a single word tells another spelling from a word that is not there
        name = [("Ask", 0.9), ("Nguyen", 0.0001), ("today", 0.9)]
        self.assertEqual(ww.lost_words(name, "Ask when today"), [("Nguyen", "when")])
        self.assertEqual(ww.lost_words(name, "Ask today"), [("Nguyen", "")])
        self.assertEqual(lost("北极星在右舷我们正朝西航行", "北极星在右线我们正朝西航行", "舷", False), [])
        # measured parts: a digit beside missing words excuses only the number; small words are judged by their likelihood
        rule = [("Three:", 0.374), ("switch", 0.0), ("the", 0.04), ("machine", 0.0027), ("off", 0.155), ("and", 0.9), ("wait", 0.9)]
        self.assertEqual([w for w, _ in ww.lost_words(rule, "3. And wait")], ["switch", "machine"])
        self.assertEqual([w for w, _ in ww.lost_words([("If", 0.0036), ("you", 0.35), ("are", 0.1), ("not", 0.05), ("sure,", 0.04), ("ask", 0.9), ("me.", 0.9)], "Ask me.")], ["If", "are", "not", "sure,"])

    def test_word_check_hears_a_sentence_that_begins_again(self):
        def added(text, heard, spaces=True):
            return ww.added_words([(word, 0.5) for word in (text.split() if spaces else text)], heard, spaces)

        text = "The red stop button is always within reach. Find it first."
        self.assertEqual(added(text, text), "")
        self.assertEqual(added(text, text + " Find it"), "find it")
        self.assertEqual(added(text, text + " Find it first."), "find it first")
        self.assertEqual(added(text, "The red stop button is always within reach. Find it frumped."), "")
        self.assertEqual(added(text, "The red stop button is always within reach."), "")
        self.assertEqual(added("so you can start in ten minutes.", "So you can start in 10 minutes. And"), "and")
        self.assertEqual(added("We go to the work shop.", "We go to the workshop."), "")
        self.assertEqual(added("我们开始吧", "我们开始吧我们", False), "我们")
        self.assertEqual(added("我们开始吧", "我们开始吧吧", False), "")
        self.assertEqual(added(text, ""), "")

    def test_part_ends_in_the_pause_before_the_repeat(self):
        step = 17 / 24
        def sound(*spans, seconds=7 * step):
            wave = 0.002 * torch.randn(int(seconds * 16000))
            for a, b in spans:
                wave[int(a * 16000):int(b * 16000)] += 0.2 * torch.sin(torch.arange(int(b * 16000) - int(a * 16000)) * 0.1)
            return wave

        self.assertEqual(ww.quiet_border(sound((0.1, 3.2), (4.0, 4.95)), 3.2, step, 7), 5)  # borders at 3.54 and 4.25: the first one lies in the pause
        self.assertEqual(ww.quiet_border(sound((0.1, 3.4), (3.7, 4.95)), 3.4, step, 7), 5)
        self.assertEqual(ww.quiet_border(sound((0.1, 3.6), (4.0, 4.95)), 3.6, step, 7), 0)  # no border in the pause: made again
        self.assertEqual(ww.quiet_border(sound((0.1, 3.2)), 3.2, step, 7), 7)
        self.assertEqual(ww.quiet_border(sound((0.3, 4.95)), 3.2, step, 7), 0)
        self.assertEqual(ww.quiet_border(torch.zeros(16000), 0.5, step, 1), 1)
        self.assertEqual(ww.quiet_border(sound((0.1, 4.95)) + 0.05 * torch.randn(int(7 * step * 16000)), 3.2, step, 7), 7)  # noise behind the voice

    def test_a_part_does_not_hear_the_one_before(self):
        frames = 20 * 17 + 5
        plan = rs.StreamPlan(rs.video_latents(frames), 4, 4, rs.audio_latents(frames), [0, 7, 13])
        heard, seen = {}, {}
        for rule in ("always", "anchor", "segment"):
            plan.sound_from = rule
            heard[rule] = [[i for kind, i in plan.history(chunk) if kind == "audio"] for chunk in (7, 8, 12, 19)]
            seen[rule] = [[i for kind, i in plan.history(chunk) if kind == "video"] for chunk in range(20)]
        self.assertEqual(heard["always"], [[6], [2, 3, 4, 5, 6, 7], [6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17, 18]])
        self.assertEqual(heard["anchor"], [[6], [6, 7], [6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17, 18]])
        self.assertEqual(heard["segment"], [[], [7], [7, 8, 9, 10, 11], [13, 14, 15, 16, 17, 18]])
        self.assertTrue(seen["always"] == seen["anchor"] == seen["segment"])  # the picture is the same for all
        self.assertEqual(rn.HEARING[0], "segment")

    def test_video_ends_shortly_after_its_last_word(self):
        voice = lambda *spans: torch.cat([(torch.randn(round(16000 * t)) * (0.2 if on else 0.0002)) for on, t in spans])  # noqa: E731
        torch.manual_seed(1)
        self.assertAlmostEqual(ww.closing(voice((1, 3), (0, 1.4)), 3.0), 3.6, delta=0.05)
        self.assertAlmostEqual(ww.closing(voice((1, 3), (0, 0.5)), 3.0), 3.5, delta=0.01)  # nothing to cut
        self.assertAlmostEqual(ww.closing(voice((1, 3), (0, 0.4), (1, 0.6)), 3.0), 3.3, delta=0.1)  # before the voice begins again
        self.assertAlmostEqual(ww.closing(voice((1, 3), (0, 4)), 3.0), 7.0, delta=0.01)  # a silence the script asked for
        self.assertAlmostEqual(ww.closing(torch.randn(80000) * 0.1, 3.0), 5.0, delta=0.01)  # sound behind the voice

    def test_plan_without_the_end_of_a_part(self):
        frames = 20 * 17 + 5
        plan = rs.StreamPlan(rs.video_latents(frames), 4, 4, rs.audio_latents(frames), [0, 7, 13])
        plan.shorten(1, 2)
        frames = 18 * 17 + 5
        fresh = rs.StreamPlan(rs.video_latents(frames), 4, 4, rs.audio_latents(frames), [0, 7, 11])
        self.assertEqual((plan.chunks, plan.segment_starts), (fresh.chunks, fresh.segment_starts))
        for chunk in range(18):
            self.assertEqual(plan.history(chunk), fresh.history(chunk))
            for kind in ("video", "audio"):
                self.assertTrue(torch.equal(plan.positions(kind, chunk, chunk), fresh.positions(kind, chunk, chunk)))

    def test_spoken_words_of_a_motion_prompt(self):
        self.assertEqual(ww.spoken_words("He nods. <S1> says <d>[Polish] Dzień dobry.</d> then <d>[Polish] Tak.</d>"), ("Dzień dobry. Tak.", "Polish"))
        self.assertEqual(ww.spoken_words("<Subject 1> stays silent."), ("", "English"))

    def test_languages(self):
        for text, language in (("Merhaba, bu videoda ne var ve nasıl çalışıyor", "Turkish"), ("这是一个测试，我们开始吧。", "Chinese"), ("これはテストです", "Japanese"),
                               ("Hola, ¿cómo está usted? Es una prueba", "Spanish"), ("What is this?", "English"), ("Привет, как дела", "Russian"), ("12 345", "English")):
            self.assertEqual(rw.detect_language(text), language, text)
        segments = rw.speech_segments("这是一个很长的测试句子，我们想看看它在什么地方被切开，然后继续说下去，直到最后。", "Chinese")
        self.assertGreater(len(segments), 1)
        self.assertEqual("".join(w for _, w, _ in segments), "这是一个很长的测试句子，我们想看看它在什么地方被切开，然后继续说下去，直到最后。")

    def test_recording_is_cut_at_pauses_and_covers_every_chunk(self):
        words = [(i * 0.4 + (1.0 if i >= 10 else 0), i * 0.4 + 0.35 + (1.0 if i >= 10 else 0), f" w{i}" + ("." if i == 9 else "")) for i in range(60)]
        seconds = 26.0
        segments = rw.audio_segments(words, seconds)
        self.assertEqual(sum(c for c, _, _ in segments), math.ceil((math.ceil(seconds * 24) - 5) / 17))
        self.assertTrue(segments[0][1].endswith("w9."), segments[0])
        self.assertEqual(" ".join(t for _, t, _ in segments).split(), "".join(w[2] for w in words).split())
        self.assertTrue(all(2 <= c <= 7 for c, _, _ in segments))
        self.assertEqual([c for c, _, _ in rw.audio_segments([], 0.4)], [1])

    def test_whisper_windows_cut_in_the_silence(self):
        sound = 0.2 * torch.sin(torch.arange(100 * 16000) * 0.1)
        for pause in (20.0, 45.0, 66.0, 90.0):
            sound[int(pause * 16000):int((pause + 0.6) * 16000)] = 0
        windows = rw.speech_windows(sound)
        self.assertEqual((windows[0][0], windows[-1][1]), (0, len(sound)))
        for (a, b), (c, _) in zip(windows, windows[1:]):
            self.assertEqual(b, c)
            self.assertLess(float(sound[b - 800:b + 800].abs().max()), 1e-6)
        self.assertTrue(all((b - a) / 16000 <= 29.1 for a, b in windows))
        self.assertEqual(rw.speech_windows(torch.zeros(40 * 16000)), [])
        self.assertEqual(rw.speech_windows(torch.zeros(0)), [])

    def test_timed_directions(self):
        self.assertEqual(rw.timed_directions("a calm teacher\n0:12 raises his right hand.\n75.5 - [smiles]\n3 men are behind him"),
                         ("a calm teacher 3 men are behind him", [(12.0, "raises his right hand"), (75.5, "smiles")]))

    def test_script_is_official_json_and_keeps_the_man_a_man(self):
        for mode in ("Ref2VA", "RefA2VA", "RefA2V"):
            segments = [(5, "Hello there.", None), (4, "Look at this.", "he raises his right hand"), (3, "", None)]
            script = rw.build_script(mode, segments, self.DESC, "English", seed=3)
            text, parsed = rn.parse_script(json.dumps(script))
            self.assertEqual(rn.segment_chunks(parsed), ([0, 5, 9], 12))
            whole = text + " ".join(m for _, m in parsed)
            self.assertNotRegex(whole, r"(?i)\b(she|her|woman|their)\b")
            self.assertIn("<Subject 1> raises his right hand, looking at the camera.", parsed[1][1])
            self.assertIn("<d>[English] Hello there.</d>", parsed[0][1])
            self.assertIn("stays silent", parsed[2][1])
            self.assertEqual("<Audio 1>" in whole, mode != "Ref2VA")
        self.assertEqual(rw.build_script("RefA2V", segments, None)["segments"][0]["end_frame"], 84)

    def test_photo_description(self):
        answer = "<think>x</think>\n" + "\n".join(f"**{k}:** {v}" for k, v in {**self.DESC, "SUBJECT": "A man.", "FRAMING": "vertical close-up, subject in the center, camera at eye level"}.items())
        found = rw.parse_description(answer)
        self.assertEqual({k: found[k] for k in self.DESC}, self.DESC)
        self.assertIsNone(rw.parse_description("I cannot do this."))
        for lowest, wide, shot in (("Feet", True, "horizontal full-body shot"), ("the knees", False, "vertical medium long shot"), ("chest", True, "horizontal medium close-up"), ("unclear", True, "")):
            found = rw.parse_description(answer.replace("** waist", f"** {lowest}").replace(self.DESC["HANDS"], "Both hands are outside the frame."), wide)
            self.assertEqual(found["SHOT"], shot)
            text = rw.build_script("Ref2VA", [(5, "Hello there.", None)], found)["segments"][0]["motion_text"]
            self.assertIn(f"A {shot} frames" if shot else "The fixed shot of <Picture 1> frames", text)


if __name__ == "__main__":
    unittest.main()

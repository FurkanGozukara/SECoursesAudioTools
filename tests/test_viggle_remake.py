"""Viggle Remake planning rules (CPU only, no model files): render lengths, window coverage and hops, canvases, cuts and
prompts. Our functions were also compared with the official agent server's (kit.windows, kit.fit, common.find_cuts) on
48,000 window cases and 30 synthetic clips: identical. Run from the ComfyUI root:
python -m unittest custom_nodes/SECoursesAudioTools/tests/test_viggle_remake.py"""
import importlib
import random
import sys
import types
import unittest
from pathlib import Path

import numpy as np

PACKAGE = "secourses_audio_tools_under_test"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[PACKAGE] = package
vr = importlib.import_module(f"{PACKAGE}.viggle_remake_nodes")


class ViggleRemakePlanTests(unittest.TestCase):
    def test_canvases(self):
        self.assertEqual(vr.fit(16 / 9, vr.AREA["736"]), [1280, 736])
        self.assertEqual(vr.fit(16 / 9, vr.AREA["480"]), [832, 480])
        self.assertEqual(vr.fit(9 / 16, vr.AREA["736"]), [736, 1280])
        for a in (0.5, 1.0, 4 / 3, 2.39):
            w, h = vr.fit(a, vr.AREA["736"])
            self.assertEqual((w % 32, h % 32), (0, 0))
            self.assertLessEqual(w * h, vr.AREA["736"])

    def test_windows_cover_the_clip(self):
        rng = random.Random(3)
        for _ in range(2000):
            n = rng.choice([rng.randint(90, 345), rng.randint(346, 2000)])
            if n <= 345:
                n = min(x for x in vr.LENS if x >= n)
            cuts = sorted({rng.randint(1, n - 1) for _ in range(rng.randint(0, 10))})
            maxlen = rng.choice([345, 243, 175, 124])
            ws = vr.plan_windows(cuts, n, maxlen, 3)
            self.assertEqual(ws[0]["own"][0], 0)
            self.assertEqual(ws[-1]["own"][1], n)
            for a, b in zip(ws, ws[1:]):
                self.assertEqual(a["own"][1], b["own"][0])
            for i, w in enumerate(ws):
                r0, r1 = w["render"]
                self.assertIn(r1 - r0, vr.LENS)
                self.assertLessEqual(r1 - r0, maxlen)
                self.assertTrue(0 <= r0 <= w["own"][0] < w["own"][1] <= r1 <= n)
                if "prefix_of" in w:
                    prev = ws[w["prefix_of"]]
                    self.assertEqual(w["prefix_of"], i - 1)
                    self.assertEqual(prev["render"][0] + w["prefix_at"], r0)
                    self.assertLessEqual(r0 + vr.PREFIX, prev["render"][1])

    def test_cuts(self):
        frames = np.zeros((120, 120, 208, 3), np.uint8)
        for k, (s, e) in enumerate(((0, 40), (40, 90), (90, 120))):
            base = np.random.default_rng(k).integers(0, 255, (1, 120, 208, 3))
            frames[s:e] = np.clip(base + np.random.default_rng(10 + k).integers(-6, 6, (e - s, 120, 208, 3)), 0, 255)
        self.assertEqual(vr.find_cuts(frames), [40, 90])

    def test_prompts(self):
        plan = {"mode": "swap", "cast": "Elon Musk (@image1) replaces the man on the left. Sam Altman (@image2) replaces the man on the right.",
                "outfit": vr.OUTFITS[0], "has_audio": True, "photos": ["a", "b"]}
        win = {"render": [0, 175], "shots": [[0, 60], [60, 175]], "keyframes": [30, 100]}
        text = vr.template_prompt(plan, win, [30, 100])
        self.assertEqual(vr.valid_prompt(text, 2), text)
        self.assertIn("At 00:02.500, the shot cuts", text)
        self.assertIn("Elon Musk (<Subject 1>)", text)
        paint = vr.paint_instruction(plan)
        self.assertIn("Elon Musk (the person in <Picture 2>)", paint)
        self.assertIn("Sam Altman (the person in <Picture 3>)", paint)
        self.assertIsNone(vr.valid_prompt("summary:\nno sections", 0))
        edit = vr.template_prompt(dict(plan, mode="edit", cast="Remove the turbines."), win, [30])
        self.assertEqual(vr.valid_prompt(edit, 1), edit)


if __name__ == "__main__":
    unittest.main()

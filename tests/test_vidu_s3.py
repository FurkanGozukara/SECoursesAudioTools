"""CPU checks for the Vidu S3 Avatar prompt timeline, the easy prompt and the official size presets."""
import json
import math
import unittest

from custom_nodes.SECoursesAudioTools import vidu_s3_nodes as vidu


class ViduS3Tests(unittest.TestCase):
    def test_backbone_size_follows_the_photo_at_the_preset_area(self):
        self.assertEqual(vidu.resolve_size(512, 832, 1248), (624, 416))  # portrait 2:3 -> 832x1248 after the refiner
        self.assertEqual(vidu.resolve_size(512, 16, 9), (384, 688))
        self.assertIn("512 - official default - output 1376x768 at 16:9", vidu.RESOLUTION_CHOICES)

    def test_plain_prompt_is_one_open_segment(self):
        self.assertEqual(vidu.parse_timeline("  a man talks  "), [(0.0, math.inf, "a man talks")])
        self.assertEqual(vidu.parse_timeline("[not json"), [(0.0, math.inf, "[not json")])

    def test_timeline_items_are_sorted_and_keep_extra_keys_as_json(self):
        text = json.dumps([{"time_range": [4.5, 9], "prompt": "second"},
                           {"start": 0, "end": 4.5, "prompt": "first"},
                           {"time_range": [9, 13.5], "prompt": "third", "camera": "fixed"}])
        segments = vidu.parse_timeline(text)
        self.assertEqual([s[:2] for s in segments], [(0.0, 4.5), (4.5, 9.0), (9.0, 13.5)])
        self.assertEqual(segments[0][2], "first")
        self.assertEqual(json.loads(segments[2][2]), {"prompt": "third", "camera": "fixed"})
        with self.assertRaises(ValueError):
            vidu.parse_timeline(json.dumps([{"prompt": "no times"}]))

    def test_segments_are_3_to_5_seconds_on_the_half_second_grid_and_cover_the_audio(self):
        self.assertEqual(vidu._segments(4.0), [4.0])
        for duration in (5.5, 13.2, 20.0, 61.3):
            parts = vidu._segments(duration)
            self.assertGreaterEqual(sum(parts), duration)
            self.assertLess(sum(parts) - duration, 0.5 + 1e-6)
            self.assertTrue(all(3 <= p <= 5 and p * 2 == int(p * 2) for p in parts), (duration, parts))

    def test_easy_prompt_wraps_the_action_into_contiguous_seven_section_segments(self):
        timeline = json.loads(vidu.easy_prompt("", 13.2, "singing", references=2))
        self.assertEqual(len(timeline), 3)
        self.assertEqual(timeline[0]["time_range"][0], 0.0)
        for previous, current in zip(timeline, timeline[1:]):
            self.assertEqual(previous["time_range"][1], current["time_range"][0])
        first = timeline[0]["prompt"]
        self.assertEqual(first.count("\n# ") + 1, 7)
        self.assertIn(vidu.DEFAULT_ACTION, first)
        self.assertIn(vidu.MOUTH["singing"], first)
        self.assertIn("<Image2>: Reference image 2.", first)
        self.assertEqual(vidu.parse_timeline(json.dumps(timeline))[2][1], timeline[2]["time_range"][1])


    DESC = {"SUBJECT": "The man from the first frame, with short black hair and a navy blazer.",
            "SCENE": "The same studio from the first frame, with a dark stage behind him.",
            "STYLE": "A photorealistic horizontal studio recording.",
            "FRAMING": "eye-level medium shot, framing <Subject1> from the head to the waist", "POS": "his"}

    def test_detailed_prompt_keeps_the_described_man_and_framing_in_every_segment(self):
        timeline = json.loads(vidu.detailed_prompt(self.DESC, "", 13.2, "speech", references=0))
        self.assertEqual([t["time_range"] for t in timeline], [[0.0, 4.5], [4.5, 9.0], [9.0, 13.5]])
        for item in timeline:
            prompt = item["prompt"]
            self.assertEqual(prompt.count("\n# ") + 1, 7)
            self.assertIn("<Subject1>: The man from the first frame", prompt)
            self.assertIn(self.DESC["FRAMING"], prompt)
            self.assertIn(vidu.MOUTH["speech"], prompt)
            self.assertNotIn("{pos}", prompt)
            self.assertNotIn("{Pos}", prompt)
            self.assertNotIn("makeup", prompt)
        self.assertIn("camera stays fixed in the initial", timeline[0]["prompt"])
        self.assertIn("holds the same", timeline[1]["prompt"])

    def test_detailed_prompt_uses_the_action_and_merges_a_single_segment(self):
        timeline = json.loads(vidu.detailed_prompt(self.DESC, "He presents the new earbuds", 4.0, "singing", references=1))
        self.assertEqual(len(timeline), 1)
        prompt = timeline[0]["prompt"]
        self.assertIn("He presents the new earbuds.", prompt)
        self.assertIn("<Image1>: Reference image 1.", prompt)
        self.assertIn(vidu.MOUTH["singing"], prompt)

    def test_inputs_work_without_the_gallery_and_only_ask_for_the_writer_when_needed(self):
        import torch
        node = vidu.SEViduS3Inputs()
        self.assertEqual(node.check_lazy_status("", auto_describe=True, describe_clip=None), ["describe_clip"])
        self.assertEqual(node.check_lazy_status("", auto_describe=True), [])  # older workflows: writer not connected
        self.assertEqual(node.check_lazy_status("[{\"time_range\": [0, 4], \"prompt\": \"x\"}]", auto_describe=True, describe_clip=None), [])
        self.assertEqual(node.check_lazy_status("", auto_describe=False, describe_clip=None), [])
        audio = {"waveform": torch.zeros(1, 1, 48000 * 5), "sample_rate": 48000}
        image = torch.zeros(1, 64, 64, 3)
        result = node.build("", performance="speech", audio=audio, image=image, auto_describe=False)["result"]
        self.assertEqual(len(json.loads(result[0])), 1)
        self.assertIs(result[1], audio)
        self.assertIsNone(result[3])
        self.assertIn("references", vidu.SEViduS3Inputs.INPUT_TYPES()["optional"])


if __name__ == "__main__":
    unittest.main()

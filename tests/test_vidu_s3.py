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


if __name__ == "__main__":
    unittest.main()

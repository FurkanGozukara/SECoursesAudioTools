"""Ideogram 4.6 gallery bridge: prompt labels, JSON captions in the trained key order, Ideogram's reference sizes and
token budget, result sizes, the magic prompt switch, the encode outputs and the snapback wrapper. CPU only, no model
files. Run from the ComfyUI root:
python -m pytest -q custom_nodes/SECoursesAudioTools/tests/test_ideogram46.py -p no:cacheprovider"""
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

PACKAGE = "secourses_audio_tools_under_test"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[PACKAGE] = package
ideo = importlib.import_module(f"{PACKAGE}.ideogram46_nodes")


def image(width, height, value=0.5):
    return torch.full((1, height, width, 3), value)


class PromptTests(unittest.TestCase):
    def test_labels_choices_and_weights(self):
        text, is_json = ideo.prepare_prompt("put the hat from @image2 on the man in @IMG1, {red|blue} (bold:1.2) at (10:30)", seed=3, image_count=2)
        self.assertFalse(is_json)
        self.assertRegex(text, r"^put the hat from image 2 on the man in image 1, (red|blue) bold at \(10:30\)$")
        self.assertEqual(text, ideo.prepare_prompt("put the hat from @image2 on the man in @IMG1, {red|blue} (bold:1.2) at (10:30)", seed=3, image_count=2)[0])
        with self.assertRaisesRegex(ValueError, "no matching gallery image"):
            ideo.prepare_prompt("use @image3", image_count=2)

    def test_json_caption_gets_trained_key_order_and_compact_form(self):
        caption = {"compositional_deconstruction": {"elements": [{"desc": "Bold title", "text": "SALE {50%}", "bbox": [10, 20, 200, 980], "type": "text"},
                                                                 {"desc": "A red mug", "type": "obj"}], "background": "white"},
                   "style_description": {"medium": "graphic_design", "art_style": "flat", "lighting": "even", "aesthetics": "clean"},
                   "high_level_description": "A sale banner with @image1 colors"}
        text, is_json = ideo.prepare_prompt(json.dumps(caption, indent=2), seed=1, image_count=1)
        self.assertTrue(is_json)
        self.assertNotIn("\n", text)
        parsed = json.loads(text)
        self.assertEqual(list(parsed), ["high_level_description", "style_description", "compositional_deconstruction"])
        self.assertEqual(list(parsed["style_description"]), ["aesthetics", "lighting", "medium", "art_style"])
        self.assertEqual(list(parsed["compositional_deconstruction"]), ["background", "elements"])
        self.assertEqual(list(parsed["compositional_deconstruction"]["elements"][0]), ["type", "bbox", "text", "desc"])
        self.assertEqual(parsed["compositional_deconstruction"]["elements"][0]["text"], "SALE {50%}")
        self.assertEqual(parsed["high_level_description"], "A sale banner with image 1 colors")

    def test_photo_style_order_and_instruction_caption(self):
        _, warnings = ideo.canonical_caption({"style_description": {"photo": "85mm", "art_style": "x"}, "compositional_deconstruction": {"background": "", "elements": []}})
        self.assertTrue(any("exactly one" in w for w in warnings))
        caption, _ = ideo.canonical_caption({"style_description": {"medium": "photograph", "photo": "85mm", "color_palette": ["#FFFFFF"], "lighting": "soft", "aesthetics": "calm"}})
        self.assertEqual(list(caption["style_description"]), ["aesthetics", "lighting", "photo", "medium", "color_palette"])
        caption, warnings = ideo.canonical_caption({"instruction_caption": {"content_change_instructions": [{"desc": "Add a hat", "type": "object_add"}],
                                                                            "high_level_instruction": "The man from image 1 with a hat"}})
        self.assertEqual(list(caption["instruction_caption"])[:2], ["high_level_instruction", "content_change_instructions"])
        self.assertEqual(list(caption["instruction_caption"]["content_change_instructions"][0]), ["type", "desc"])
        self.assertEqual(len(warnings), 3)

    def test_caption_warnings(self):
        _, warnings = ideo.canonical_caption({"extra": 1, "style_description": {"aesthetics": "", "lighting": "", "photo": "", "medium": "",
                                                                                 "color_palette": ["#fff"] + ["#FFFFFF"] * 16},
                                              "compositional_deconstruction": {"background": "", "elements": [
                                                  {"type": "obj", "bbox": [500, 0, 100, 1000], "desc": "", "color_palette": ["#000000"] * 6},
                                                  {"type": "logo", "desc": ""}]}})
        text = " | ".join(warnings)
        for part in ("unknown top-level key 'extra'", "17 colors", "'#fff' is not #RRGGBB", "elements[0].bbox", "elements[0].color_palette has 6",
                     "elements[1].type"):
            self.assertIn(part, text)

    def test_broken_json_reports_the_position(self):
        with self.assertRaisesRegex(ValueError, r"not valid JSON: .*line 1 column"):
            ideo.prepare_prompt('{"high_level_description": "x",}')
        with self.assertRaisesRegex(ValueError, "Extra data"):
            ideo.prepare_prompt('{"a": 1} trailing')


class SizeTests(unittest.TestCase):
    def test_reference_snap_matches_ideogram(self):
        self.assertEqual(ideo.snap_reference(1000, 750), (992, 736))
        self.assertEqual(ideo.snap_reference(6000, 4000), (4992, 3328))  # 4096x4096 area cap, then the 32 px grid
        self.assertEqual(ideo.snap_reference(10, 10), (32, 32))
        self.assertEqual(ideo.reference_tokens([(2048, 2048)]), 4096)

    def test_budget_scales_every_reference(self):
        sizes, tokens = ideo.reference_sizes([(6000, 4000)] * 3)
        self.assertLessEqual(tokens, ideo.MAX_REFERENCE_TOKENS)
        self.assertGreater(tokens, ideo.MAX_REFERENCE_TOKENS * 0.9)
        self.assertEqual(len(set(sizes)), 1)
        self.assertTrue(all(w % 32 == 0 and h % 32 == 0 for w, h in sizes))
        sizes, tokens = ideo.reference_sizes([(6000, 4000), (800, 800)], result=(2048, 1360))
        self.assertLessEqual(sizes[0][0] * sizes[0][1], 2048 * 1360 * 1.01)
        self.assertEqual(sizes[1], (800, 800))

    def test_result_sizes(self):
        self.assertEqual(ideo.result_size(ideo.SIZE_MODES[0], None, 2050, 2048), (2048, 2048))
        self.assertEqual(ideo.result_size(ideo.SIZE_MODES[0], image(6000, 4000), 2048, 2048), (2512, 1680))
        self.assertEqual(ideo.result_size(ideo.SIZE_MODES[1], image(6000, 4000), 2048, 2048), (4992, 3328))
        self.assertEqual(ideo.result_size(ideo.SIZE_MODES[2], image(6000, 4000), 1024, 1536), (1024, 1536))
        with self.assertRaisesRegex(ValueError, "6:1"):
            ideo.result_size(ideo.SIZE_MODES[2], None, 4096, 512)
        with self.assertRaisesRegex(ValueError, "16.7 MP"):
            ideo.result_size(ideo.SIZE_MODES[2], None, 8192, 4096)


class NodeTests(unittest.TestCase):
    def test_magic_prompt_is_lazy_and_skipped_for_json(self):
        node = ideo.SEIdeogram46Prompt()
        on, off = ideo.MAGIC_MODES
        self.assertEqual(node.check_lazy_status({"prompt": "a cat"}, on, 0, 1024, 1024), ["magic_clip"])
        self.assertEqual(node.check_lazy_status({"prompt": "a cat"}, off, 0, 1024, 1024), [])
        self.assertEqual(node.check_lazy_status({"prompt": ' {"high_level_description": "x"}'}, on, 0, 1024, 1024), [])
        with patch.object(ideo, "gallery_images", return_value=[]):
            pack, prompt = node.run({"prompt": '{"compositional_deconstruction": {"elements": [], "background": "b"}}'}, on, 0, 1024, 1024)
        self.assertEqual(prompt, '{"compositional_deconstruction":{"background":"b","elements":[]}}')
        self.assertEqual(pack["prompt"], prompt)

    def test_magic_prompt_gets_images_or_the_size(self):
        calls = []

        class Magic:
            @classmethod
            def execute(cls, clip, prompt, seed, **kwargs):
                calls.append((prompt, seed, kwargs))
                return types.SimpleNamespace(args=('{"instruction_caption":{}}',))

        fake = types.ModuleType("comfy_extras.nodes_ideogram4")
        fake.Ideogram46MagicPrompt = Magic
        with patch.dict(sys.modules, {"comfy_extras.nodes_ideogram4": fake}), patch.object(ideo, "gallery_images", return_value=[image(64, 48, 0.3)]):
            ideo.SEIdeogram46Prompt().run({"prompt": "make @image1 snowy"}, ideo.MAGIC_MODES[0], 9, 2048, 2048, magic_clip=object())
        with patch.dict(sys.modules, {"comfy_extras.nodes_ideogram4": fake}), patch.object(ideo, "gallery_images", return_value=[]):
            ideo.SEIdeogram46Prompt().run({"prompt": "a cat"}, ideo.MAGIC_MODES[0], 9, 2048, 1152, magic_clip=object())
        self.assertEqual(calls[0][0], "make image 1 snowy")
        self.assertEqual(list(calls[0][2]["images"]), ["image1"])
        self.assertNotIn("width", calls[0][2])
        self.assertEqual((calls[1][2]["width"], calls[1][2]["height"], calls[1][2]["images"]), (2048, 1152, None))
        self.assertEqual(calls[1][2]["max_length"], 8192)

    def test_magic_prompt_told_to_fill_the_painted_gray(self):
        calls = []

        class Magic:
            @classmethod
            def execute(cls, clip, prompt, seed, **kwargs):
                calls.append(prompt)
                return types.SimpleNamespace(args=('{"instruction_caption":{}}',))

        canvas = ideo.SEIdeogram46Canvas()
        photo = image(300, 200, 0.3)
        painted = torch.zeros(1, 200, 300)
        painted[:, 50:100, 50:150] = 1.0
        with_hole = canvas.build(photo, 0.25, 0, 0, 0, 0, painted)[2]
        with_borders = canvas.build(photo, 0.25, 64, 0, 64, 0)[2]
        hole_and_borders = canvas.build(photo, 0.25, 64, 0, 0, 0, painted)[2]
        backdrop = image(300, 200, 128 / 255)  # a photo's flat gray backdrop is never the Canvas's 0.5
        fake = types.ModuleType("comfy_extras.nodes_ideogram4")
        fake.Ideogram46MagicPrompt = Magic
        node, (on, off) = ideo.SEIdeogram46Prompt(), ideo.MAGIC_MODES
        with patch.dict(sys.modules, {"comfy_extras.nodes_ideogram4": fake}):
            for first in (with_hole, with_borders, hole_and_borders, backdrop, photo):
                with patch.object(ideo, "gallery_images", return_value=[first, image(64, 64, 0.5)]):
                    node.run({"prompt": "Remove the log"}, on, 1, 1024, 1024, magic_clip=object())
            with patch.object(ideo, "gallery_images", return_value=[]):
                node.run({"prompt": "a cat"}, on, 1, 1024, 1024, magic_clip=object())
            with patch.object(ideo, "gallery_images", return_value=[with_hole]):
                self.assertEqual(node.run({"prompt": "Remove the log"}, off, 1, 1024, 1024)[1], "Remove the log")
                self.assertEqual(node.run({"prompt": '{"high_level_description": "x"}'}, on, 1, 1024, 1024)[1], '{"high_level_description":"x"}')
        filled = f"Remove the log {ideo.BLANK_FILL}"
        self.assertEqual(calls, [filled] + ["Remove the log"] * 4 + ["a cat"])  # new borders get no sentence

    def test_encode_outputs_sizes_references_and_latent(self):
        class Clip:
            def tokenize(self, text):
                return text

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.zeros(1, 4, 8), {}]]

        class Vae:
            def __init__(self):
                self.sizes = []

            def encode(self, pixels):
                self.sizes.append(tuple(pixels.shape[1:3]))
                return torch.zeros(1, 128, pixels.shape[1] // 16, pixels.shape[2] // 16)

        vae = Vae()
        with patch.object(ideo, "gallery_images", return_value=[image(3000, 2000), image(500, 500)]):
            cond, latent, w, h, first = ideo.SEIdeogram46Encode().encode(Clip(), vae, {"prompt": "x"}, 2048, 2048, ideo.SIZE_MODES[0], ideo.REFERENCE_MODES[0], 2)
        self.assertEqual((w, h), (2512, 1680))
        self.assertEqual(tuple(latent["samples"].shape), (2, 128, 105, 157))
        self.assertEqual(vae.sizes, [(1984, 2976), (480, 480)])
        self.assertEqual(len(cond[0][1]["reference_latents"]), 2)
        self.assertEqual(tuple(first.shape), (1, 2000, 3000, 3))
        with patch.object(ideo, "gallery_images", return_value=[]):
            cond, latent, w, h, first = ideo.SEIdeogram46Encode().encode(Clip(), vae, {"prompt": "x"}, 1536, 1024, ideo.SIZE_MODES[0], ideo.REFERENCE_MODES[0])
        self.assertNotIn("reference_latents", cond[0][1])
        self.assertEqual((w, h, tuple(first.shape)), (1536, 1024, (1, 1, 1, 3)))

    def test_snapback_wrapper(self):
        node = ideo.SEIdeogram46Snapback()
        result = image(64, 32, 0.2)
        self.assertIs(node.restore(result, torch.zeros(1, 1, 1, 3), True)[0], result)  # text to image
        calls = []

        class Snap:
            @classmethod
            def execute(cls, img, ref, threshold, blur, feather, shade, mask=None):
                calls.append((tuple(img.shape), tuple(ref.shape), threshold))
                return types.SimpleNamespace(args=(ref.clone(),))

        fake = types.ModuleType("comfy_extras.nodes_ideogram4")
        fake.Ideogram46Snapback = Snap
        with patch.dict(sys.modules, {"comfy_extras.nodes_ideogram4": fake}):
            out = node.restore(result, image(128, 64, 0.7), True)[0]
            self.assertEqual(calls[-1][:2], ((1, 64, 128, 3), (1, 64, 128, 3)))
            self.assertEqual(tuple(out.shape), (1, 64, 128, 3))
            out = node.restore(result, image(128, 64, 0.7), True, match_original_size=False)[0]
            self.assertEqual(tuple(out.shape), (1, 32, 64, 3))
            out = node.restore(result, image(128, 128), True)[0]  # another shape: unchanged
            self.assertIs(out, result)
            out = node.restore(result, image(128, 64), False)[0]
            self.assertEqual(tuple(out.shape), (1, 64, 128, 3))
            self.assertEqual(len(calls), 2)
            out = node.restore(result, image(16, 8, 0.7), True)[0]  # a small image 1 is enlarged: the generated size stays
            self.assertEqual(calls[-1][:2], ((1, 32, 64, 3), (1, 32, 64, 3)))
            self.assertEqual(tuple(out.shape), (1, 32, 64, 3))
            self.assertIs(node.restore(result, image(16, 8), False)[0], result)

    def test_canvas_pads_scales_and_merges_the_mask(self):
        photo = image(3000, 2000)
        painted = torch.zeros(1, 2000, 3000)
        painted[:, :1000, :1500] = 1.0
        canvas, area, first, width, height = ideo.SEIdeogram46Canvas().build(photo, 4.0, 128, 0, 128, 64, painted)
        self.assertEqual((width, height), (2464 + 256, 1632 + 64))  # the photo at 4 MP on the 32 px grid + borders
        self.assertEqual(tuple(canvas.shape), (1, height, width, 3))
        self.assertEqual(tuple(first.shape), (1, height, width, 3))   # image 1 has the canvas shape
        dim = ideo.SEIdeogram46Canvas().build(image(3000, 2000, 0.1), 4.0, 128, 0, 128, 64)[2]
        self.assertAlmostEqual(dim[0, 10, 0, 0].item(), 0.5, places=4)      # gray border in image 1
        self.assertAlmostEqual(dim[0, 800, 1300, 0].item(), 0.1, places=4)  # the photo in its place
        self.assertEqual(area[0, 0, 0].item(), 1.0)                    # new border
        self.assertEqual(area[0, 100, 300].item(), 1.0)                # painted area
        self.assertEqual(area[0, 1500, 2000].item(), 0.0)              # kept
        self.assertAlmostEqual(ideo.SEIdeogram46Canvas().build(image(3000, 2000, 0.1), 4.0, 128, 0, 128, 64)[0][0, 10, 0, 0].item(), 0.1, places=4)  # borders repeat the edge
        dark = image(3000, 2000, 0.1)
        _, _, cleared, _, _ = ideo.SEIdeogram46Canvas().build(dark, 4.0, 0, 0, 0, 0, painted)
        self.assertAlmostEqual(cleared[0, 100, 300, 0].item(), 0.5, places=4)  # painted area cleared to gray
        self.assertAlmostEqual(cleared[0, 1500, 2000, 0].item(), 0.1, places=4)
        dark_canvas = ideo.SEIdeogram46Canvas().build(dark, 4.0, 0, 0, 0, 0, painted)[0]
        self.assertAlmostEqual(dark_canvas[0, 100, 300, 0].item(), 0.1, places=4)  # the VAE start keeps the photo
        _, _, kept, _, _ = ideo.SEIdeogram46Canvas().build(dark, 4.0, 0, 0, 0, 0, painted, clear_painted_area=False)
        self.assertAlmostEqual(kept[0, 100, 300, 0].item(), 0.1, places=4)
        with self.assertRaisesRegex(ValueError, "Nothing to change"):  # no painted area and no borders: refused before any sampling
            ideo.SEIdeogram46Canvas().build(photo, 4.0, 0, 0, 0, 0, torch.zeros(1, 64, 64))
        with self.assertRaisesRegex(ValueError, "Nothing to change"):
            ideo.SEIdeogram46Canvas().build(photo, 4.0, 0, 0, 0, 0)

    def test_snapback_mask_and_inputs_image(self):
        calls = []

        class Native:
            @staticmethod
            def execute(img, ref, threshold, blur, feather, shade, mask=None):
                calls.append((threshold, mask))
                return types.SimpleNamespace(args=[img])

        with patch.dict(sys.modules, {"comfy_extras.nodes_ideogram4": types.SimpleNamespace(Ideogram46Snapback=Native)}):
            mask = torch.ones(1, 64, 64)
            ideo.SEIdeogram46Snapback().restore(image(64, 64), image(64, 64), True, mask=mask)
        self.assertEqual(calls[0][0], 255.0)
        self.assertIs(calls[0][1], mask)
        pack = ideo.SEIdeogram46SwarmInputs().load("fix it", "[]", image(32, 16))[0]
        self.assertEqual([tuple(t.shape) for t in pack["image_tensors"]], [(1, 16, 32, 3)])

    def test_swarm_ideogram4_sigmas_get_ideogram4_alpha(self):
        from comfy_extras import nodes_ideogram4
        old = nodes_ideogram4.ideogram4_sigmas(12, 1024, 1024, 0.5, 1.75)  # SwarmKSampler's 5-argument call
        self.assertTrue(torch.equal(old, ideo._native_ideogram4_sigmas(12, 1024, 1024, 0.5, 1.75, 0.5)))
        new = nodes_ideogram4.ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, alpha=0.25)
        self.assertTrue(torch.equal(new, ideo._native_ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)))


class ExampleImageTests(unittest.TestCase):
    def test_example_photos_copied_once_and_never_replaced(self):
        self.assertEqual(Path(ideo.EXAMPLES_DIR), Path(ideo.__file__).resolve().parent / "assets" / "examples")
        with tempfile.TemporaryDirectory() as tmp:
            examples = Path(tmp) / "examples"
            examples.mkdir()
            (examples / "a.jpg").write_bytes(b"photo a")
            (examples / "b.png").write_bytes(b"photo b")
            (examples / "sub").mkdir()  # folders are not copied
            input_dir = Path(tmp) / "input"  # missing: the copy creates it
            stub = types.ModuleType("folder_paths")
            stub.get_input_directory = lambda: str(input_dir)
            with patch.dict(sys.modules, {"folder_paths": stub}):
                copied = ideo.install_example_images(examples_dir=str(examples))
            self.assertEqual(copied, [str(input_dir / "a.jpg"), str(input_dir / "b.png")])
            self.assertEqual((input_dir / "b.png").read_bytes(), b"photo b")
            (input_dir / "a.jpg").write_bytes(b"the user's own file")
            self.assertEqual(ideo.install_example_images(str(input_dir), str(examples)), [])
            self.assertEqual((input_dir / "a.jpg").read_bytes(), b"the user's own file")
            self.assertFalse((input_dir / "sub").exists())
            self.assertEqual(ideo.install_example_images(str(input_dir), str(Path(tmp) / "none")), [])  # no examples folder


if __name__ == "__main__":
    unittest.main()

"""MiniMax H3 Image tasks on a source photo: canvas, mask and zoom geometry, prompt labels, start step, paste back and the
batch split. CPU only, no model files. Run from the ComfyUI root:
python -m unittest custom_nodes/SECoursesAudioTools/tests/test_minimax_h3_image_source.py"""
import base64
import importlib
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

from comfy_api.latest import io as comfy_io

PACKAGE = "secourses_audio_tools_under_test"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[PACKAGE] = package
src = importlib.import_module(f"{PACKAGE}.minimax_h3_image_source")
h3i = importlib.import_module(f"{PACKAGE}.minimax_h3_image_nodes")
CREATE, IMG2IMG, INPAINT, OUTPAINT = src.TASKS
AREA = 1024 * 1024


def photo(width, height):
    y, x = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    return torch.stack([x, y, (x + y) / 2], -1)[None]


def painted(width, height, left, top, right, bottom):
    mask = torch.zeros(1, height, width)
    mask[:, top:bottom, left:right] = 1
    return mask


class SourceTests(unittest.TestCase):
    def test_sizes_are_multiples_of_the_token_at_the_megapixels(self):
        for width, height in ((3000, 2000), (900, 1600), (500, 500)):
            source = src.make_source(photo(width, height), None, IMG2IMG, AREA, 0.8)
            self.assertEqual((source["width"] % 32, source["height"] % 32), (0, 0))
            self.assertAlmostEqual(source["width"] * source["height"] / AREA, 1, delta=0.05)
            self.assertEqual(tuple(source["canvas"].shape), (1, source["height"], source["width"], 3))
            self.assertNotIn("noise_mask", source)

    def test_inpaint_masks_whole_tokens(self):
        source = src.make_source(photo(1600, 1200), painted(1600, 1200, 700, 500, 900, 700), INPAINT, AREA, zoom=False)
        mask = source["noise_mask"]
        self.assertEqual(tuple(mask.shape), (1, source["height"], source["width"]))
        blocks = mask.unfold(1, 32, 32).unfold(2, 32, 32)
        self.assertTrue(torch.equal(blocks.amin((-1, -2)), blocks.amax((-1, -2))))
        self.assertTrue(bool((mask >= source["fill"]).all()))
        self.assertLess(float(mask.mean()), 0.1)

    def test_zoom_enlarges_a_small_area_and_stays_inside_the_photo(self):
        source = src.make_source(photo(4000, 3000), painted(4000, 3000, 3900, 2900, 4000, 3000), INPAINT, AREA)
        left, top, right, bottom = source["box"]
        self.assertEqual((right, bottom), (4000, 3000))
        self.assertGreaterEqual(right - left, 512)
        self.assertLess(right - left, 2000)

    def test_missing_mask_and_borders_are_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "painted area"):
            src.make_source(photo(640, 480), torch.zeros(1, 480, 640), INPAINT, AREA)
        with self.assertRaisesRegex(ValueError, "needs a border"):
            src.make_source(photo(640, 480), None, OUTPAINT, AREA)

    def test_outpaint_canvas_and_known_area(self):
        source = src.make_source(photo(1000, 1000), None, OUTPAINT, AREA, borders=(50, 0, 50, 0))
        self.assertAlmostEqual(source["width"] / source["height"], 2, delta=0.05)
        self.assertAlmostEqual(float(source["fill"].mean()), 0.5, delta=0.02)
        self.assertTrue(torch.allclose(source["picture"][0, 100, 5], torch.tensor(src.GRAY)))


class PasteBackTests(unittest.TestCase):
    def test_pixels_far_from_the_area_are_the_photo(self):
        image = photo(1600, 1200)
        source = src.make_source(image, painted(1600, 1200, 700, 500, 900, 700), INPAINT, AREA)
        edited = torch.where(source["fill"][0, :, :, None] > 0, torch.ones(3), source["canvas"])  # white inside, the photo outside
        result = src.paste_back(edited.expand(2, -1, -1, -1), source)
        self.assertEqual(tuple(result.shape), (2, 1200, 1600, 3))
        self.assertTrue(torch.equal(result[:, :300], image[:, :300].expand(2, -1, -1, -1)))
        self.assertGreater(float(result[0, 600, 800].min()), 0.8)

    @patch.object(src, "FILL_AREA", 1200 * 1200)
    def test_every_photo_comes_back_at_its_own_size(self):
        for width, height in ((400, 300), (1762, 1174), (3000, 2000)):
            image = photo(width, height)
            for task, mask, borders in ((INPAINT, painted(width, height, 100, 100, 180, 160), (0,) * 4), (OUTPAINT, None, (50, 0, 0, 0))):
                source = src.make_source(image, mask, task, 4096 * 4096, borders=borders)
                pixels, crop = source["width"] * source["height"], (source["box"][2] - source["box"][0]) * (source["box"][3] - source["box"][1])
                self.assertLessEqual(pixels, 1.05 * src.FILL_AREA)
                self.assertLessEqual(pixels, 1.05 * max(4 * crop, 1024 * 1024))
                out = src.paste_back(source["canvas"], source)
                self.assertEqual(tuple(out.shape), (1, height, width + (width // 2 if task == OUTPAINT else 0), 3))
                self.assertTrue(torch.equal(out[:, -1, -1], image[:, -1, -1]))

    def test_outpaint_keeps_a_large_photo_at_its_own_size(self):
        image = photo(2000, 2000)
        source = src.make_source(image, None, OUTPAINT, AREA, borders=(0, 0, 50, 0))
        result = src.paste_back(torch.zeros(1, source["height"], source["width"], 3), source)
        self.assertEqual(tuple(result.shape), (1, 2000, 3000, 3))
        self.assertTrue(torch.allclose(result[:, :, :1700], image[:, :, :1700], atol=1e-5))


class PackTests(unittest.TestCase):
    def test_labels_put_the_source_first(self):
        self.assertEqual(h3i.prepare_prompt("Put @image1 on @init", 0, 1, True), "Put <Picture 2> on <Picture 1>")
        with self.assertRaisesRegex(ValueError, "@init is the source photo"):
            h3i.prepare_prompt("Change @init", 0, 1)

    def run_encode(self, source, batch=1):
        seen = {}

        def fake_conditioning(clip, prompt, width, height, vae=None, images=None):
            seen.update(size=(width, height), images=len(images or {}))
            return comfy_io.NodeOutput([[torch.zeros(1), {}]], {"samples": torch.zeros(1, 24, 1, height // 16, width // 16)})

        class VAE:
            def encode(self, pixels):
                return torch.ones(1, 24, 1, pixels.shape[1] // 16, pixels.shape[2] // 16)

        pack = {"prompt": "p", "image_tensors": [photo(64, 64)], "h3_source": source}
        with patch("comfy_extras.nodes_minimax_h3.MiniMaxH3ImageConditioning.execute", side_effect=fake_conditioning):
            _, latent, start = h3i.SEH3ImageGalleryEncode().encode(None, VAE(), pack, 4096, 4096, h3i.SIZE_MODES[0], batch)
        return seen, latent, start

    def test_strength_picks_the_first_step(self):
        for strength, step in ((1.0, 0), (0.83, 1), (0.67, 2), (0.5, 3), (0.17, 5), (0.05, 5)):
            _, latent, start = self.run_encode(src.make_source(photo(640, 640), None, IMG2IMG, AREA, strength))
            self.assertEqual(start, step, strength)
            self.assertEqual(float(latent["samples"].mean()), 1)

    def test_inpaint_starts_at_step_0_from_the_photo_with_the_mask(self):
        source = src.make_source(photo(1600, 1200), painted(1600, 1200, 700, 500, 900, 700), INPAINT, AREA)
        seen, latent, start = self.run_encode(source, batch=2)
        self.assertEqual((seen["size"], seen["images"], start), ((source["width"], source["height"]), 2, 0))
        self.assertEqual(latent["samples"].shape[0], 2)
        self.assertIn("noise_mask", latent)

    def test_swarm_source(self):
        def encode(image):
            data = io.BytesIO()
            image.save(data, "PNG")
            return base64.b64encode(data.getvalue()).decode()

        mask = Image.new("L", (640, 480))
        mask.paste(255, (200, 200, 300, 300))
        pack, = src.SEH3ImageSwarmSource().load("a red car", json.dumps([encode(Image.new("RGB", (32, 32)))]), encode(Image.new("RGB", (640, 480), "blue")),
                                                encode(mask), 2, 0.8, 0, 0, 0, 0, True, 1024, 1024)
        self.assertEqual((pack["prompt"], len(pack["image_tensors"]), pack["h3_source"]["task"]), ("a red car", 1, INPAINT))


class NoiseSeedTests(unittest.TestCase):
    def test_pictures_move_the_seed_and_the_same_run_repeats(self):
        one, other = photo(640, 480), photo(640, 480) * 0.5
        self.assertEqual(h3i.noise_seed(5, {"prompt": "a fox"}), 5)
        first = h3i.noise_seed(5, {"image_tensors": [one]})
        self.assertNotEqual(first, 5)
        self.assertEqual(first, h3i.noise_seed(5, {"image_tensors": [one.clone()]}))
        self.assertEqual(first + 1, h3i.noise_seed(6, {"image_tensors": [one]}))
        self.assertNotEqual(first, h3i.noise_seed(5, {"image_tensors": [other]}))
        self.assertLess(h3i.noise_seed(2 ** 64 - 1, {"image_tensors": [one]}), 2 ** 63)

    def test_the_photo_of_a_task_counts(self):
        for task in (src.IMG2IMG, src.INPAINT):
            pack = {"h3_source": {"task": task, "canvas": photo(640, 480), "picture": photo(640, 480)}}
            self.assertNotEqual(h3i.noise_seed(5, pack), 5)


class SceneWriterTests(unittest.TestCase):
    """Each source photo task gives the writer its own images, labels and rules, and only the fill tasks get the LoRA's prompt."""

    def run_task(self, task, text, gallery=0, mode=1):
        mask = painted(640, 480, 200, 200, 300, 300)
        source = src.make_source(photo(640, 480), mask, task, 512 * 512, 0.8, (25, 0, 0, 0))
        pack = {"prompt": text, "image_tensors": [torch.full((1, 64, 64, 3), 0.5)] * gallery, "h3_source": source}
        with patch.object(h3i, "enhance_prompt", return_value=("A finished picture.", "1:1")) as writer:
            out, prompt, _ = h3i.SEH3ImagePromptEnhance().run(pack, h3i.ENHANCE_MODES[mode], 1, enhancer_clip=object())
        return writer.call_args, out, prompt

    def test_image_to_image_shows_the_photo_and_numbers_the_gallery_from_1(self):
        call, out, prompt = self.run_task(IMG2IMG, "@init in the style of @image1", gallery=1)
        text, views = call.args[2], call.args[3]
        self.assertEqual(text, "the photo in the style of <Picture 1>")
        self.assertEqual(len(views), 2)
        task, labels, rules = call.kwargs["selection"]
        self.assertTrue(labels[1].startswith("<Picture 1>"))
        self.assertIn("remake", task)
        self.assertEqual(prompt, "A finished picture.")
        self.assertIsNone(out["h3_image_aspect"])
        self.assertEqual(len(h3i.task_images(out)[0]), 1)

    def test_fill_tasks(self):
        # Only the reasoning mode sees the old photo: without reasoning the writer describes the things that should be gone
        for task, mode, count, label in ((INPAINT, 0, 3, "<Picture 2>"), (INPAINT, 1, 2, "<Picture 2>"), (OUTPAINT, 0, 2, "<Picture 2>")):
            call, out, prompt = self.run_task(task, "@init with @image1", gallery=1, mode=mode)
            self.assertEqual(call.args[2], "<Picture 1> with <Picture 2>")
            self.assertEqual(len(call.args[3]), count)
            self.assertTrue(call.kwargs["selection"][1][-1].startswith(label))
            self.assertEqual(prompt, src.fill_prompt("A finished picture."))

    def test_message_has_one_vision_slot_per_label(self):
        text = h3i.scene_message("make it winter", [None, None], ("Task.\n", ["A:", "B:"], "Rules"), thinking=False)
        self.assertEqual(text.count(h3i.IMAGE_PAD), 2)
        self.assertIn('"make it winter"', text)

    def test_only_outpaint_may_have_no_prompt(self):
        self.assertTrue(self.run_task(OUTPAINT, "")[2])
        for task in (IMG2IMG, INPAINT):
            with self.assertRaisesRegex(ValueError, "prompt"):
                self.run_task(task, " ")


class BatchTests(unittest.TestCase):
    def test_a_batch_runs_picture_by_picture(self):
        import comfy.ldm.minimax.model as model
        batch = importlib.import_module(f"{PACKAGE}.h3_image_batch")
        calls = []

        def one_picture(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
            calls.append((tuple(x.shape), tuple(context.shape), minimax_payload))
            return x * 2

        with patch.object(model.MiniMaxH3ImageModel, "forward", one_picture):
            batch.install()
            forward = model.MiniMaxH3ImageModel.forward
            batch.install()
            self.assertIs(model.MiniMaxH3ImageModel.forward, forward)
            x = torch.arange(3.0).view(3, 1, 1, 1, 1).expand(3, 24, 1, 4, 4)
            self.assertTrue(torch.equal(forward(None, x, torch.full((3,), 500.0), torch.ones(1, 7, 8), {}, minimax_payload={"k": 1}), x * 2))
            forward(None, x[:1], torch.tensor([500.0]), torch.ones(1, 7, 8))
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[2], ((1, 24, 1, 4, 4), (1, 7, 8), {"k": 1}))


if __name__ == "__main__":
    unittest.main()

"""Tela H3 node and runtime: frame grid, WAV writer, LoRA arguments, model links, the warm server lifecycle and a full
node render against a stand-in server (tests/fake_tela_serve.py; no GPU, no Tela download).

Run from the ComfyUI directory:  python -m unittest custom_nodes.SECoursesAudioTools.tests.test_tela_h3
"""
import contextlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

from custom_nodes.SECoursesAudioTools import tela_h3_nodes as tn
from custom_nodes.SECoursesAudioTools import tela_runtime as rt

FAKE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_tela_serve.py")


class GridAndAudio(unittest.TestCase):
    def test_frame_grid_matches_the_h3_presets(self):
        # the production preset: 10.333 s -> 248 saved frames, sampled on 260; 12.9 s -> 310 -> 311
        self.assertEqual([tn.grid_frames(n) for n in (1, 3, 5, 73, 248, 310, 311, 362)], [1, 5, 5, 73, 260, 311, 311, 362])
        for n in range(2, 600):
            g = tn.grid_frames(n)
            self.assertTrue(g >= n and g % 17 == 5 and g - n < 17)

    def test_float_wav_header_and_samples(self):
        audio = {"waveform": torch.linspace(-1, 1, 2 * 4800).reshape(1, 2, 4800), "sample_rate": 48000}
        with tempfile.TemporaryDirectory() as d:
            path = tn.write_wav(audio, os.path.join(d, "a.wav"))
            data = open(path, "rb").read()
        self.assertEqual(data[:4], b"RIFF")
        fmt, channels, rate, _, align, bits = struct.unpack("<HHIIHH", data[20:36])
        self.assertEqual((fmt, channels, rate, align, bits), (3, 2, 48000, 8, 32))
        self.assertEqual(struct.unpack("<I", data[40:44])[0], 4800 * 8)
        self.assertAlmostEqual(tn.audio_seconds(audio), 0.1)


class GuideEncode(unittest.TestCase):
    def test_odd_sized_guide_frames_encode(self):
        # Genjutsu sizes its guide by pixel area, so a side can be odd; yuv420p H.264 needs even sides
        with tempfile.TemporaryDirectory() as d:
            path = tn.encode_video(torch.rand(6, 45, 31, 3), 24, os.path.join(d, "guide.mp4"))
            self.assertGreater(os.path.getsize(path), 0)


class LoraArgs(unittest.TestCase):
    def test_speed_lora_stack_and_extra_lines(self):
        files = {}
        with mock.patch.object(rt, "find_model", side_effect=lambda c, n: f"F:/m/{n}"):
            args, report = tn.lora_args("turbo.safetensors", 1.0, "auto", [("style.safetensors", 0.6, 1.0), ("off.safetensors", 0, 0)],
                                        "flex.safetensors:1.0:branch\n# comment", files)
        # bare file names (linked into Tela's model folder): a drive colon would break Tela's file:strength syntax
        self.assertEqual(args, ["--lora", "none", "--lora", "turbo.safetensors:1", "--lora", "style.safetensors:0.6",
                                "--lora", "flex.safetensors:1:branch"])
        self.assertEqual(files, {n: f"F:/m/{n}" for n in ("turbo.safetensors", "style.safetensors", "flex.safetensors")})
        self.assertEqual(len(report), 3)

    def test_missing_lora_is_named(self):
        with mock.patch.object(rt, "find_model", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "absent.safetensors"):
                tn.lora_args("absent.safetensors", 1.0, "auto", None, "")

    def test_no_lora(self):
        self.assertEqual(tn.lora_args(tn.NONE, 1.0, "auto", None, "")[0], ["--lora", "none"])


class Genjutsu(unittest.TestCase):
    """The task LoRAs match SECoursesH3GenjutsuApply; latent-hold methods are refused with the way out."""

    def test_loras_per_method_and_background(self):
        self.assertEqual(tn.genjutsu_loras("", ""), [])
        self.assertEqual(tn.genjutsu_loras("original Genjutsu", "video (character replacement)"), [])
        self.assertEqual(tn.genjutsu_loras("face swap LoRA", "video (character replacement)"), [tn.FACE_SWAP_LORA])
        self.assertEqual(tn.genjutsu_loras("Genjutsu + task LoRA", "video (character replacement)"), [tn.CHARACTER_LORA])
        self.assertEqual(tn.genjutsu_loras("Genjutsu + task LoRA", "image (motion transfer)"), [tn.TRAINING_ADAPTER, tn.MOTION_LORA])

    def test_latent_hold_methods_are_refused(self):
        for method in ("aligned guide + task LoRA", "masked edit", "background replace"):
            with self.assertRaisesRegex(ValueError, "Use Tela H3 engine"):
                tn.genjutsu_loras(method, "video (character replacement)")


class SharedAcrossCopies(unittest.TestCase):
    """ComfyUI's custom_nodes and SwarmUI's DLNodes can both load this pack: one server, one guard, newest hooks."""

    def test_server_and_guard_are_process_wide(self):
        shared = sys.modules["_secourses_tela_shared"]
        self.assertIs(shared.SERVER, rt._SHARED.SERVER)
        self.assertIs(tn._TELA_UNLOAD_GUARD, shared.GUARD)

    def test_an_older_copys_hook_is_replaced_and_the_original_kept(self):
        import comfy.model_management as mm
        current = mm.load_models_gpu
        original = current._secourses_original

        def older(*a, **k):
            return original(*a, **k)

        older._secourses_tela, older._secourses_original = 1, original
        with mock.patch.object(mm, "load_models_gpu", older):
            tn._install_load_hook()
            self.assertEqual(mm.load_models_gpu._secourses_tela, rt.HOOK_VERSION)
            self.assertIs(mm.load_models_gpu._secourses_original, original)


class ModelLinks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.src = os.path.join(self.root, "store", "MiniMaxH3")
        os.makedirs(self.src)
        self.files = {}
        for name in ("a.safetensors", "b.safetensors"):
            path = os.path.join(self.src, name)
            open(path, "wb").write(name.encode())
            self.files[name] = path

    def tearDown(self):
        self.tmp.cleanup()

    def test_links_show_every_file_at_the_top_level(self):
        folder = rt.link_category(os.path.join(self.root, "view"), "vae", self.files)
        self.assertEqual(sorted(os.listdir(folder)), ["a.safetensors", "b.safetensors"])
        self.assertEqual(open(os.path.join(folder, "a.safetensors"), "rb").read(), b"a.safetensors")
        rt.link_category(os.path.join(self.root, "view"), "vae", self.files)  # idempotent

    def test_without_link_rights_files_of_one_folder_use_a_junction(self):
        if sys.platform != "win32":
            self.skipTest("Windows junction fallback")
        with mock.patch.object(rt.os, "symlink", side_effect=OSError("no privilege")), \
                mock.patch.object(rt.os, "link", side_effect=OSError("other drive")):
            folder = rt.link_category(os.path.join(self.root, "view"), "vae", self.files)
        self.assertTrue(rt._is_junction(folder))
        self.assertEqual(sorted(os.listdir(folder)), ["a.safetensors", "b.safetensors"])
        os.rmdir(folder)  # the junction only
        self.assertTrue(os.path.isfile(self.files["a.safetensors"]))

    def test_files_in_different_folders_without_link_rights_fail_with_instructions(self):
        other = os.path.join(self.root, "other")
        os.makedirs(other)
        moved = os.path.join(other, "b.safetensors")
        os.replace(self.files["b.safetensors"], moved)
        files = {**self.files, "b.safetensors": moved}
        with mock.patch.object(rt.os, "symlink", side_effect=OSError("no privilege")), \
                mock.patch.object(rt.os, "link", side_effect=OSError("other drive")):
            with self.assertRaisesRegex(OSError, "Developer Mode"):
                rt.link_category(os.path.join(self.root, "view"), "vae", files)

    def test_a_refused_junction_carries_mklinks_own_reason(self):
        if sys.platform != "win32":
            self.skipTest("Windows junction")
        # a real refusal (the link name exists): mklink writes its reason to stderr in the console code page
        with self.assertRaisesRegex(OSError, r"mklink /J failed: \S"):
            rt._junction(self.src, self.root)
        refused = subprocess.CompletedProcess([], 1, "", "Local NTFS volumes are required to complete the operation.\r\n")
        with mock.patch.object(rt.os, "symlink", side_effect=OSError("no privilege")), \
                mock.patch.object(rt.os, "link", side_effect=OSError("not supported")), \
                mock.patch.object(rt.subprocess, "run", return_value=refused):
            with self.assertRaisesRegex(OSError, "Hard link: .*not supported.*Junction: .*Local NTFS volumes are required"):
                rt.link_category(os.path.join(self.root, "view"), "vae", self.files)

    def _comfy_models(self, lora_folder="loras"):
        """A ComfyUI models folder with the files Tela needs, a DiT and a LoRA: (folder, {name: path}, extra)."""
        comfy = os.path.join(self.root, "comfy", "models")
        store = {}
        for folder, name in (("text_encoders", rt.TEXT_ENCODER), ("vae", rt.AUDIO_VAE), ("vae", rt.VIDEO_VAE_INT8),
                             ("diffusion_models", "h3.safetensors"), (lora_folder, "turbo.safetensors")):
            store[name] = os.path.join(comfy, folder, name)
            os.makedirs(os.path.dirname(store[name]), exist_ok=True)
            open(store[name], "wb").write(name.encode())
        extra = {"diffusion_models": {"h3.safetensors": store["h3.safetensors"]},
                 "loras": {"turbo.safetensors": store["turbo.safetensors"]}}
        return comfy, store, extra

    def _without_links(self, comfy, store):
        """A drive without symbolic links, hard links or junctions (exFAT, FAT32, a network share)."""
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.dict(os.environ, {"SECOURSES_TELA_HOME": os.path.join(comfy, "tela")}))
        stack.enter_context(mock.patch.object(rt, "find_model", side_effect=lambda c, n: store.get(n)))
        stack.enter_context(mock.patch.object(rt.os, "symlink", side_effect=OSError("no privilege")))
        stack.enter_context(mock.patch.object(rt.os, "link", side_effect=OSError("not supported")))
        stack.enter_context(mock.patch.object(rt, "_junction", side_effect=OSError("mklink /J failed: Local NTFS volumes are required")))
        return stack

    def test_without_any_link_tela_reads_the_comfyui_models_folder_in_place(self):
        comfy, store, extra = self._comfy_models()
        with self._without_links(comfy, store):
            view = rt.model_view(extra=extra)
        self.assertEqual(os.path.normcase(view), os.path.normcase(comfy))
        for name, path in store.items():  # Tela's own lookup: <models>/<category>/<name>
            self.assertTrue(os.path.samefile(os.path.join(view, os.path.basename(os.path.dirname(path)), name), path))
        # the node passes --models relative to the server's working folder
        io = os.path.join(comfy, "tela", "io")
        self.assertEqual(os.path.normcase(os.path.normpath(os.path.join(io, os.path.relpath(view, io)))), os.path.normcase(comfy))

    def test_without_any_link_files_outside_one_models_folder_fail_with_the_way_out(self):
        comfy, store, extra = self._comfy_models(lora_folder=os.path.join("loras", "speed"))
        with self._without_links(comfy, store):
            with self.assertRaisesRegex(OSError, "(?s)Local NTFS volumes are required.*reads the files in place"):
                rt.model_view(extra=extra)

    def test_missing_models_list_their_download_links(self):
        with mock.patch.object(rt, "find_model", return_value=None):
            with self.assertRaises(FileNotFoundError) as caught:
                rt.model_view()
        text = str(caught.exception)
        for name in (rt.TEXT_ENCODER, rt.VIDEO_VAE_INT8, rt.AUDIO_VAE):
            self.assertIn(name, text)
        self.assertNotIn(rt.VIDEO_VAE, text)  # the FP16 Video VAE is optional since Tela 0.4.6
        self.assertIn("huggingface.co/Comfy-Org/MiniMax-H3", text)
        # the folders ComfyUI searched, so a file kept in a folder the backend does not scan shows at once
        import folder_paths
        self.assertIn("text_encoders: " + "; ".join(folder_paths.get_folder_paths("text_encoders")), text)

    def test_either_video_vae_file_is_enough(self):
        store = {}
        for name in (rt.TEXT_ENCODER, rt.AUDIO_VAE, rt.VIDEO_VAE_INT8, rt.VIDEO_VAE):
            store[name] = os.path.join(self.src, name)
            open(store[name], "wb").write(name.encode())
        with mock.patch.dict(os.environ, {"SECOURSES_TELA_HOME": os.path.join(self.root, "home")}):
            for absent in (rt.VIDEO_VAE, rt.VIDEO_VAE_INT8):
                with mock.patch.object(rt, "find_model", side_effect=lambda c, n: None if n == absent else store.get(n)):
                    view = rt.model_view()
                present = rt.VIDEO_VAE_INT8 if absent == rt.VIDEO_VAE else rt.VIDEO_VAE
                self.assertTrue(os.path.isfile(os.path.join(view, "vae", present)))
            both = (rt.VIDEO_VAE, rt.VIDEO_VAE_INT8)
            with mock.patch.object(rt, "find_model", side_effect=lambda c, n: None if n in both else store.get(n)):
                with self.assertRaisesRegex(FileNotFoundError, rt.VIDEO_VAE_INT8):
                    rt.model_view()


class ServerLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.record = os.path.join(self.tmp.name, "requests.jsonl")
        self.env = mock.patch.dict(os.environ, {"SECOURSES_TELA_BIN": FAKE, "SECOURSES_TELA_HOME": self.tmp.name,
                                                "FAKE_TELA_LOG": self.record})
        self.env.start()
        self.server = rt.Server()

    def tearDown(self):
        self.server.stop()
        self.env.stop()
        self.tmp.cleanup()

    def requests(self):
        return [json.loads(line) for line in open(self.record, encoding="utf-8")]

    def test_reuses_the_warm_server_and_restarts_on_new_settings(self):
        self.server.ensure(["--spark", "on"], startup_timeout=60)
        pid = self.server.proc.pid
        self.server.ensure(["--spark", "on"], startup_timeout=60)
        self.assertEqual(self.server.proc.pid, pid)
        self.server.ensure(["--spark", "off"], startup_timeout=60)
        self.assertNotEqual(self.server.proc.pid, pid)
        argv = [r["value"] for r in self.requests() if r["kind"] == "argv"]
        self.assertEqual([a[a.index("--spark") + 1] for a in argv], ["on", "off"])

    def test_cancel_stops_the_server(self):
        self.server.ensure([], startup_timeout=60)
        out = os.path.join(self.tmp.name, "x.mp4")
        reply = self.server.render({"size": "64x64", "frames": 240, "out": out}, interrupted=lambda: True)
        self.assertIsNone(reply)
        self.assertFalse(self.server.alive())


def _load_gallery():
    """FoleyExtension's reference gallery module, imported the way ComfyUI loads StandaloneCustomNodes."""
    for module in list(sys.modules.values()):
        if (getattr(module, "__file__", None) or "").replace("\\", "/").endswith("FoleyExtension/reference_gallery_nodes.py"):
            return module
    import importlib
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "StandaloneCustomNodes"))
    if not os.path.isdir(os.path.join(root, "FoleyExtension")):
        return None
    sys.path.insert(0, root)
    try:
        import server  # the package registers HTTP routes on import; tests run without a server
        if not hasattr(server.PromptServer, "instance"):
            server.PromptServer.instance = mock.MagicMock()
        return importlib.import_module("FoleyExtension.reference_gallery_nodes")
    except Exception:  # noqa: BLE001 - a ComfyUI without FoleyExtension
        return None


class GalleryPlan(unittest.TestCase):
    """The gallery pack replayed like SECoursesMiniMaxH3Auto: route, '@' tokens, reference order and sizes."""

    @classmethod
    def setUpClass(cls):
        cls.g = _load_gallery()
        if cls.g is None:
            raise unittest.SkipTest("FoleyExtension not installed")

    def setUp(self):
        from PIL import Image
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.image = os.path.join(self.root, "face.png")
        Image.new("RGB", (1024, 1536), (120, 90, 60)).save(self.image)

    def tearDown(self):
        self.tmp.cleanup()

    def entry(self, path):
        return {"path": path, "name": os.path.basename(path), "source": "batch_folder", "batch_root": self.root}

    def test_references_become_ref2va_with_translated_tokens(self):
        pack = {"version": 2, "prompt": "@image1 waves at the camera.", "video_fps": 24.0, "max_seconds": 15.0,
                "images": [self.entry(self.image)], "videos": [], "audios": [], "refmods": []}
        plan = tn.pack_plan(pack, 832, 1248, 124, "match", "", None, None, self.root)
        self.assertEqual(plan["route"], "ref2va")
        self.assertIn("<Picture 1>", plan["prompt"])
        self.assertNotIn("@image1", plan["prompt"])
        path, size = plan["refs"][0].rsplit(":", 1)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(size, "832x1248")             # ComfyUI's 'match' size for a 2:3 picture at 832x1248

    def test_first_frame_without_references_is_fl2va_with_the_alignment_line(self):
        pack = {"version": 2, "prompt": "A man speaks.", "images": [], "videos": [], "audios": [], "refmods": []}
        frame = torch.rand(1, 64, 48, 3)
        plan = tn.pack_plan(pack, 832, 1248, 124, "match", "", frame, None, self.root)
        self.assertEqual(plan["route"], "fl2va")
        self.assertTrue(plan["prompt"].startswith(self.g.FIRST_FRAME_ALIGNMENT_LINE))
        self.assertIs(plan["first_frame"], frame)

    def test_raw_route_keeps_the_start_image_as_first_frame(self):
        pack = {"version": 2, "prompt": "The man waves.", "images": [], "videos": [], "audios": [], "refmods": []}
        frame = torch.rand(1, 64, 48, 3)
        plan = tn.pack_plan(pack, 640, 640, 56, "match", "", frame, None, self.root, raw_without_refs=True)
        self.assertEqual(plan["route"], "fl2va")
        self.assertEqual(plan["prompt"], "The man waves.")        # as typed: the normal route adds no alignment line
        self.assertIs(plan["first_frame"], frame)

    def test_prompt_override_and_existing_alignment_line_are_kept(self):
        line = self.g.FIRST_FRAME_ALIGNMENT_LINE + "\n\nintegrated_multimodal_description: A man speaks."
        pack = {"version": 2, "prompt": "gallery text", "images": [], "videos": [], "audios": [], "refmods": []}
        plan = tn.pack_plan(pack, 832, 1248, 124, "match", line, torch.rand(1, 8, 8, 3), None, self.root)
        self.assertEqual(plan["prompt"], line)

    def test_what_tela_cannot_do_is_refused_with_a_way_out(self):
        pack = {"version": 2, "prompt": "x", "images": [], "videos": [], "audios": [], "refmods": [{"file": "a"}]}
        with self.assertRaisesRegex(ValueError, "Use Tela H3 engine"):
            tn.pack_plan(pack, 832, 1248, 124, "match", "", None, None, self.root)
        pack["refmods"] = []
        with self.assertRaisesRegex(ValueError, "Use Tela H3 engine"):
            tn.pack_plan(pack, 832, 1248, 124, "match", "", {"image": torch.rand(1, 8, 8, 3), "context_frames": 22}, None, self.root)


class NodeRender(unittest.TestCase):
    """The whole node against the stand-in server: inputs become files and request keys, the MP4 returns as VIDEO."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.record = os.path.join(self.tmp.name, "requests.jsonl")
        self.patches = [
            mock.patch.dict(os.environ, {"SECOURSES_TELA_BIN": FAKE, "SECOURSES_TELA_HOME": self.tmp.name, "FAKE_TELA_LOG": self.record}),
            mock.patch.object(rt, "model_view", return_value=os.path.join(self.tmp.name, "models")),
            mock.patch.object(rt, "find_model", side_effect=lambda c, n: os.path.join(self.tmp.name, c, n)),
            mock.patch.object(rt, "SERVER", rt.Server()),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        rt.SERVER.stop()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def requests(self, kind):
        return [json.loads(line)["value"] for line in open(self.record, encoding="utf-8") if json.loads(line)["kind"] == kind]

    def test_lip_sync_inputs_reach_tela_and_the_video_returns(self):
        node = tn.SECoursesTelaH3()
        audio = {"waveform": torch.zeros(1, 1, 48000 * 2), "sample_rate": 48000}
        image = torch.rand(1, 128, 96, 3)
        noise = types.SimpleNamespace(seed=20261001)
        result = node.render("A man speaks.", 96, 128, 0, 5, True, tn.DEFAULT_CHECKPOINT, tn.DEFAULT_SPEED_LORA, 1.0, "euler",
                             tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "forced", first_frame=image, audio=audio, noise=noise)
        video, images, out_audio, report = result["result"]
        body = self.requests("/render")[0]
        self.assertEqual(body["frames"], 56)            # 2 s -> 48 frames -> 56 on the 17k+5 grid
        self.assertEqual(body["seed"], 20261001)        # the preset's RandomNoise seed drives Tela too
        self.assertEqual(body["audio"], "forced")
        self.assertEqual(body["size"], "96x128")
        self.assertEqual(body["crf"], tn.TELA_MP4_CRF)  # near-lossless intermediate MP4 (Tela 0.4.5+)
        # every path is relative to the server's working folder, without a drive letter
        for path in [body["first_frame"], body["out"], *body["refs"]]:
            self.assertNotIn(":", path)
            self.assertFalse(os.path.isabs(path))
        self.assertTrue(body["first_frame"].endswith("first_frame.png") and os.path.isfile(os.path.join(rt.io_dir(), body["first_frame"])))
        self.assertTrue(body["refs"][-1].endswith("audio.wav"))
        argv = self.requests("argv")[0]
        self.assertIn("--spark", argv)
        self.assertEqual(argv[argv.index("--spark") + 1], "on")
        self.assertEqual(argv[argv.index("--knots") + 1], tn.TURBO_4STEP_KNOTS)
        self.assertIn("dit=int8", argv)
        self.assertEqual(argv[argv.index("--checkpoint") + 1], tn.DEFAULT_CHECKPOINT)
        self.assertIn(f"{tn.DEFAULT_SPEED_LORA}:1", argv)
        self.assertNotIn(":", argv[argv.index("--models") + 1])
        # the VRAM budget is measured when the server starts; the choice only keys the warm server
        self.assertNotIn("--vram-budget-choice", argv)
        self.assertRegex(argv[argv.index("--vram-budget") + 1], r"^(auto|\d+mb)$")
        self.assertEqual(video.get_components().images.shape[0], 56)
        self.assertEqual(images.shape[0], 1)
        self.assertIn("Spark", report)

    def test_keyframes_are_fitted_to_the_canvas_like_the_native_nodes(self):
        from PIL import Image
        # a portrait frame on a square canvas: a band at the top marks what a cover-crop cuts off
        frame = torch.zeros(1, 192, 96, 3)
        frame[:, :24] = 1.0
        for fit, top_white in (("comfyui", (True, False)), ("swarmui", (True, True))):
            node = tn.SECoursesTelaH3()
            node.render("A man walks.", 96, 96, 22, 5, True, tn.DEFAULT_CHECKPOINT, tn.DEFAULT_SPEED_LORA, 1.0, "euler",
                        tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "generate", first_frame=frame, last_frame=frame.clone(),
                        keyframe_fit=fit)
            body = self.requests("/render")[-1]
            for key, white in zip(("first_frame", "last_frame"), top_white):
                png = Image.open(os.path.join(rt.io_dir(), body[key]))
                self.assertEqual(png.size, (96, 96), f"{fit} {key}")
                # stretched: the band stays at the top; cover-cropped (last frame, comfyui): the band is cut off
                self.assertEqual(png.getpixel((48, 2))[0] > 200, white, f"{fit} {key}")
        node.render("A man walks.", 96, 96, 22, 5, True, tn.DEFAULT_CHECKPOINT, tn.DEFAULT_SPEED_LORA, 1.0, "euler",
                    tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "generate", first_frame=frame, keyframe_fit="tela")
        body = self.requests("/render")[-1]
        self.assertEqual(Image.open(os.path.join(rt.io_dir(), body["first_frame"])).size, (96, 192))

    def test_references_keep_their_order_and_switch_to_ref2va(self):
        node = tn.SECoursesTelaH3()
        ref = tn.SECoursesTelaH3Reference()
        refs = ref.add(image=torch.rand(1, 64, 64, 3), size="0.92mp")[0]
        refs = ref.add(previous=refs, image=torch.rand(2, 32, 32, 3))[0]
        refs = ref.add(previous=refs, audio={"waveform": torch.zeros(1, 1, 4800), "sample_rate": 48000})[0]
        node.render("<Picture 1> and <Picture 2> talk.", 64, 64, 5, 1, True, tn.DEFAULT_CHECKPOINT, tn.DEFAULT_SPEED_LORA, 1.0,
                    "euler", tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "generate", tela_refs=refs,
                    ref2va_speed_lora="ref2v.safetensors", ref2va_shift="12/3")
        body = self.requests("/render")[0]
        names = [os.path.basename(r) for r in body["refs"]]
        self.assertEqual(names, ["ref_0_0.png:0.92mp", "ref_1_0.png", "ref_1_1.png", "ref_2.wav"])
        argv = self.requests("argv")[0]
        self.assertEqual(argv[argv.index("--checkpoint") + 1], tn.DEFAULT_REF2VA_CHECKPOINT)
        self.assertEqual(argv[argv.index("--shift") + 1], "12/3")
        self.assertIn("ref2v.safetensors:1", argv)

    def test_guide_video_with_locked_audio_carries_that_audio_as_its_soundtrack(self):
        import subprocess as sp
        clip = os.path.join(self.tmp.name, "guide.mp4")
        sp.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24", "-f", "lavfi", "-i",
                "sine=frequency=220:sample_rate=48000", "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", clip],
               check=True)
        node = tn.SECoursesTelaH3()
        refs = [{"kind": "image", "value": torch.rand(1, 32, 32, 3), "size": ""}, {"kind": "path", "value": clip, "size": ""}]
        node.render("<Picture 1> swaps into <Video 1>.", 64, 64, 22, 1, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", "",
                    "6/3", 1.0, "forced", audio={"waveform": torch.zeros(1, 2, 48000), "sample_rate": 48000}, tela_refs=refs,
                    guide_video=None)
        body = self.requests("/render")[0]
        self.assertEqual(body["audio"], "forced")
        self.assertEqual(len(body["refs"]), 2)                     # no extra audio file beside the guide
        self.assertTrue(body["refs"][1].endswith("guide_with_audio.mp4"))

    def test_comfy_loading_what_does_not_fit_stops_the_warm_server(self):
        import comfy.model_management as mm
        node = tn.SECoursesTelaH3()
        node.render("x", 64, 64, 5, 1, False, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", "", "6/3", 1.0, "generate")
        big = types.SimpleNamespace(model_size=lambda: 64 * 1024 ** 3)
        with mock.patch.object(rt.SERVER, "call", return_value={"ok": True, "ready": True, "vram_free_mb": 8192}):
            original = mm.load_models_gpu.__closure__  # the hook wraps ComfyUI's loader; call it with nothing to load
            with mock.patch.object(mm, "soft_empty_cache"):
                try:
                    mm.load_models_gpu([big])
                except Exception:  # noqa: BLE001 - the fake model cannot really load
                    pass
        self.assertIsNotNone(original)
        self.assertFalse(rt.SERVER.alive())

    def test_comfy_unload_stops_a_warm_server_but_not_the_nodes_own(self):
        import comfy.model_management as mm
        node = tn.SECoursesTelaH3()
        node.render("x", 64, 64, 5, 1, False, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", "", "6/3", 1.0, "generate")
        self.assertTrue(rt.SERVER.alive())          # the node's own unload before its render kept it
        mm.unload_all_models()
        self.assertFalse(rt.SERVER.alive())


class FailureReport(unittest.TestCase):
    """A failed run names its error type, where it was raised and the Tela log, even when the error has no text."""

    def test_an_error_without_text_is_named_with_its_line_and_the_tela_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = rt.Server()
            server.log_path = os.path.join(tmp, "serve_1.log")
            with open(server.log_path, "w", encoding="utf-8") as handle:
                handle.write("loading DiT\nCUDA error: no kernel image is available\n")
            with mock.patch.object(rt, "SERVER", server), \
                    mock.patch.object(tn.SECoursesTelaH3, "render", side_effect=MemoryError()):
                with self.assertRaises(RuntimeError) as caught:
                    tn.SECoursesTelaH3().run(prompt="x")
        text = str(caught.exception)
        self.assertTrue(text.startswith("Tela H3 failed: MemoryError: (no message)\nraised at "))
        self.assertIn("no kernel image is available", text)
        self.assertIn("serve_1.log", text)
        self.assertIsInstance(caught.exception.__cause__, MemoryError)

    def test_cancel_and_gpu_out_of_memory_pass_through(self):
        import comfy.model_management as mm
        for error in (mm.InterruptProcessingException(), mm.OOM_EXCEPTION("CUDA out of memory")):
            with mock.patch.object(tn.SECoursesTelaH3, "render", side_effect=error):
                with self.assertRaises(type(error)):
                    tn.SECoursesTelaH3().run(prompt="x")


if __name__ == "__main__":
    unittest.main()

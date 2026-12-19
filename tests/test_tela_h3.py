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


class CudaBuild(unittest.TestCase):
    """cu134 for every driver with CUDA 13.0 or newer (both nvidia-smi header forms), cu128 below that or without
    nvidia-smi; the override is checked. Each build installs into its own folder from its own checksummed archive."""

    def setUp(self):
        rt.cuda_build.cache_clear()
        self.addCleanup(rt.cuda_build.cache_clear)

    def build(self, header, env=None):
        rt.cuda_build.cache_clear()
        done = types.SimpleNamespace(stdout=f"| NVIDIA-SMI 617.42   KMD Version: 617.42   {header} |\n")
        with mock.patch.dict(os.environ, env or {}), mock.patch.object(rt.subprocess, "run", return_value=done):
            for key in ("SECOURSES_TELA_CUDA", "TELA_CUDA"):
                if not env or key not in env:
                    os.environ.pop(key, None)
            return rt.cuda_build()

    def test_driver_cuda_13_and_newer_get_the_cuda_13_build(self):
        for header in ("CUDA Version: 13.0", "CUDA Version: 13.2", "CUDA UMD Version: 13.4", "CUDA UMD Version: 13.9",
                       "CUDA UMD Version: 14.1"):
            self.assertEqual(self.build(header), "cu134", header)
        for header in ("CUDA Version: 12.8", "CUDA Version: 12.9", ""):
            self.assertEqual(self.build(header), "cu128", header)

    def test_no_nvidia_smi_falls_back_and_the_override_wins(self):
        with mock.patch.object(rt.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")), \
                mock.patch.dict(os.environ, {"SECOURSES_TELA_CUDA": "", "TELA_CUDA": ""}):
            self.assertEqual(rt.cuda_build(), "cu128")
        self.assertEqual(self.build("CUDA UMD Version: 13.4", {"SECOURSES_TELA_CUDA": "cu128"}), "cu128")
        self.assertEqual(self.build("CUDA Version: 12.8", {"TELA_CUDA": "CU134"}), "cu134")
        with self.assertRaisesRegex(ValueError, "cu134 or cu128"):
            self.build("", {"SECOURSES_TELA_CUDA": "cu130"})

    def test_every_platform_has_both_builds(self):
        for key in ("linux", "win32"):
            names = {build: rt.RELEASES[key, build][0] for build in ("cu134", "cu128")}
            self.assertTrue(all(build in name for build, name in names.items()), names)

    def test_install_unpacks_the_chosen_build_into_its_own_folder(self):
        import zipfile

        def fake_download(url, target, size=None, expected=None):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zipfile.ZipFile(target, "w") as z:
                z.writestr("bin/tela.exe", b"MZ")
            urls.append(url)

        urls = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"SECOURSES_TELA_HOME": tmp, "SECOURSES_TELA_CUDA": "cu134"}), \
                mock.patch.object(rt, "platform_key", return_value="win32"), mock.patch.object(rt, "_download", fake_download):
            os.environ.pop("SECOURSES_TELA_BIN", None)
            exe = rt.binary()
            self.assertEqual(os.path.relpath(exe, tmp).replace("\\", "/"), f"v{rt.TELA_VERSION}-cu134/bin/tela.exe")
        self.assertEqual(urls, [f"https://github.com/sfumato-ai/tela/releases/download/v{rt.TELA_VERSION}/tela-windows-x86_64-cu134.zip"])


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
        with open(self.record, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]

    def test_reuses_the_warm_server_and_restarts_on_new_settings(self):
        self.server.ensure(["--spark", "on"], startup_timeout=60)
        pid = self.server.proc.pid
        self.server.ensure(["--spark", "on"], startup_timeout=60)
        self.assertEqual(self.server.proc.pid, pid)
        self.server.ensure(["--spark", "off"], startup_timeout=60)
        self.assertNotEqual(self.server.proc.pid, pid)
        argv = [r["value"] for r in self.requests() if r["kind"] == "argv"]
        self.assertEqual([a[a.index("--spark") + 1] for a in argv], ["on", "off"])
        # files reach Tela by path, and its job MP4s land in io_dir()/work
        self.assertIn("--allow-local-paths", argv[0])
        self.assertEqual(argv[0][argv[0].index("--work-dir") + 1], rt.WORK_DIR)

    def test_tela_gets_the_nodes_ffmpeg_and_keeps_its_cache_beside_its_files(self):
        import shutil
        if not shutil.which("ffmpeg"):
            self.skipTest("no ffmpeg on PATH")
        with mock.patch.dict(os.environ, {"FFMPEG": "ffmpeg"}):
            for key in ("TELA_FFMPEG", "TELA_CACHE"):
                os.environ.pop(key, None)
            self.server.ensure([], startup_timeout=60)
        env = [r["value"] for r in self.requests() if r["kind"] == "env"][0]
        self.assertEqual(os.path.normcase(env["TELA_FFMPEG"]), os.path.normcase(shutil.which("ffmpeg")))
        self.assertEqual(env["TELA_CACHE"], os.path.join(self.tmp.name, "cache"))

    def test_a_video_job_reports_progress_hands_over_its_mp4_and_is_deleted(self):
        self.server.ensure([], startup_timeout=60)
        out = os.path.join(self.tmp.name, "x.mp4")
        seen = []
        reply = self.server.render({"prompt": "x", "size": "64x64", "frames": 22, "seed": 1}, out, progress=seen.append)
        self.assertEqual((reply["frames"], reply["width"], reply["height"]), (22, 64, 64))
        self.assertEqual(reply["tela"]["dit_ms"], 1500.0)
        self.assertGreater(os.path.getsize(out), 0)
        self.assertEqual(seen[-1], 100)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual([r["value"] for r in self.requests() if r["kind"] == "DELETE"], [f"/v1/videos/{reply['id']}"])
        self.assertEqual(os.listdir(os.path.join(rt.io_dir(), rt.WORK_DIR)), [])   # the job's own MP4 went with it

    def test_a_failed_job_raises_its_message(self):
        with mock.patch.dict(os.environ, {"FAKE_TELA_FAIL": "CUDA error: out of memory in window 2"}):
            self.server.ensure([], startup_timeout=60)
        with self.assertRaisesRegex(RuntimeError, "out of memory in window 2"):
            self.server.render({"prompt": "x", "size": "64x64", "frames": 22, "seed": 1}, os.path.join(self.tmp.name, "x.mp4"))

    def test_a_refused_request_names_tela_s_reason(self):
        self.server.ensure([], startup_timeout=60)
        with self.assertRaisesRegex(RuntimeError, r"HTTP 400.*'audio' must be"):
            self.server.render({"prompt": "x", "size": "64x64", "frames": 22, "audio": "a.wav"}, os.path.join(self.tmp.name, "x.mp4"))

    def test_a_still_comes_back_as_png(self):
        self.server.ensure([], startup_timeout=60)
        out = os.path.join(self.tmp.name, "x.png")
        reply = self.server.image({"prompt": "x", "size": "64x96", "frames": 1, "seed": 1}, out)
        self.assertEqual(reply["size"], "64x96")
        with open(out, "rb") as handle:
            self.assertEqual(handle.read(8), b"\x89PNG\r\n\x1a\n")
        self.assertEqual(self.requests()[-1]["value"]["response_format"], "b64_json")

    def test_cancel_stops_the_server(self):
        self.server.ensure([], startup_timeout=60)
        out = os.path.join(self.tmp.name, "x.mp4")
        reply = self.server.render({"prompt": "x", "size": "64x64", "frames": 240}, out, interrupted=lambda: True)
        self.assertIsNone(reply)
        self.assertFalse(self.server.alive())

    def test_old_job_files_are_pruned(self):
        work = os.path.join(rt.io_dir(), rt.WORK_DIR)
        os.makedirs(work, exist_ok=True)
        old, new = os.path.join(work, "vid_old.mp4"), os.path.join(work, "vid_new.mp4")
        for path in (old, new):
            open(path, "wb").close()
        os.utime(old, (0, 0))
        rt.prune_io()
        self.assertEqual(os.listdir(work), ["vid_new.mp4"])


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

    def test_refmods_switch_to_ref2va_translate_tokens_and_filter_bundles(self):
        from io import BytesIO
        from PIL import Image
        from safetensors import safe_open
        from safetensors.torch import save_file
        import FoleyExtension.refmod_nodes as rm

        buf = BytesIO()
        Image.new("RGB", (32, 32), (200, 120, 80)).save(buf, "JPEG", quality=90)
        preview = torch.frombuffer(bytearray(buf.getvalue()), dtype=torch.uint8)
        rm_dir = os.path.join(self.root, "refmods", "sub")
        os.makedirs(rm_dir, exist_ok=True)
        bundle_path = os.path.join(rm_dir, "hero.safetensors")
        save_file({
            "ref_0": torch.zeros(1, 24, 1, 4, 4),
            "ref_0_enc_0": preview,
            "ref_1": torch.zeros(1, 32, 2, 10),
        }, bundle_path, metadata={"refmod_meta": json.dumps({
            "_format_version": 5, "kind": "bundle", "name": "hero", "members": [
                {"_format_version": 4, "name": "hero pic", "kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 4},
                {"_format_version": 4, "name": "hero voice", "kind": "audio", "latent_t": 10, "latent_h": 0, "latent_w": 0},
            ]})})
        with mock.patch.object(rm, "refmod_roots", return_value=[rm.Path(os.path.join(self.root, "refmods"))]):
            # full bundle beside an image ref: @image1 is <Picture 1>, @refmod1 becomes <Picture 2> and <Audio 1>
            pack = {"version": 2, "prompt": "@image1 talks with @refmod1.", "video_fps": 24.0, "max_seconds": 15.0,
                    "images": [self.entry(self.image)], "videos": [], "audios": [],
                    "refmods": [{"file": "sub/hero.safetensors", "strength": 0.75, "components": "all", "slot": 1}]}
            plan = tn.pack_plan(pack, 256, 256, 22, "match", "", None, None, self.root)
            self.assertEqual(plan["route"], "ref2va")
            self.assertIn("<Picture 1> talks with <Picture 2> and <Audio 1>.", plan["prompt"])
            self.assertEqual(plan["refmods"], ["sub_hero.safetensors:0.75"])
            self.assertEqual(plan["refmod_files"]["sub_hero.safetensors"], bundle_path)
            self.assertTrue(plan["refs"][-1].endswith(":prompt"))

            # visual-only filter writes a filtered v5 bundle with only the image member
            pack_vis = {"version": 2, "prompt": "@refmod1 waves.", "images": [], "videos": [], "audios": [],
                        "refmods": [{"file": "sub/hero.safetensors", "strength": 1.0, "components": "visual", "slot": 1}]}
            plan_vis = tn.pack_plan(pack_vis, 256, 256, 22, "match", "", None, None, self.root)
            self.assertEqual(plan_vis["route"], "ref2va")
            self.assertEqual(plan_vis["prompt"], "<Picture 1> waves.")
            self.assertEqual(len(plan_vis["refmods"]), 1)
            filtered = plan_vis["refmod_files"][plan_vis["refmods"][0]]
            with safe_open(filtered, framework="pt", device="cpu") as sf:
                meta = json.loads(sf.metadata()["refmod_meta"])
                self.assertEqual([m["kind"] for m in meta["members"]], ["image"])
                self.assertEqual(list(sf.keys()), ["ref_0"])

            # unenabled @refmod2 token fails clearly
            bad = {"version": 2, "prompt": "@refmod2 waves.", "images": [], "videos": [], "audios": [],
                   "refmods": [{"file": "sub/hero.safetensors", "strength": 1.0, "components": "all", "slot": 1}]}
            with self.assertRaisesRegex(ValueError, "@refmod2"):
                tn.pack_plan(bad, 256, 256, 22, "match", "", None, None, self.root)

    def test_a_multi_frame_continuation_is_extended_like_the_native_guide(self):
        # the Auto adapter anchors the context frames at frame 0 (MiniMaxH3AddGuide): no first frame, no continuation
        # picture, no alignment line
        context = {"image": torch.rand(22, 8, 8, 3), "context_frames": 22,
                   "audio": {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 48000}}
        pack = {"version": 2, "prompt": "He keeps walking.", "images": [], "videos": [], "audios": [], "refmods": []}
        plan = tn.pack_plan(pack, 832, 1248, 124, "match", "", context, None, self.root)
        self.assertEqual(plan["route"], "fl2va")
        self.assertIsNone(plan["first_frame"])
        self.assertEqual(plan["prompt"], "He keeps walking.")
        self.assertIs(plan["extend"]["frames"], context["image"])
        self.assertIs(plan["extend"]["audio"], context["audio"])
        pack["images"] = [self.entry(self.image)]
        pack["prompt"] = "@image1 keeps walking."
        plan = tn.pack_plan(pack, 832, 1248, 124, "match", "", context, None, self.root)
        self.assertEqual(plan["route"], "ref2va")
        self.assertEqual(len(plan["refs"]), 1)                     # no continuation picture beside the context
        self.assertNotIn("exact starting frame", plan["prompt"])
        self.assertIsNotNone(plan["extend"])
        pack["images"], pack["prompt"] = [], "x"
        with self.assertRaisesRegex(ValueError, "longer than its 22-frame"):
            tn.pack_plan(pack, 832, 1248, 22, "match", "", context, None, self.root)
        with self.assertRaisesRegex(ValueError, "last frame cannot be combined"):
            tn.pack_plan(pack, 832, 1248, 124, "match", "", context, torch.rand(1, 8, 8, 3), self.root)
        with self.assertRaisesRegex(ValueError, "1, 5, 22, 39, or 56"):
            tn.pack_plan(pack, 832, 1248, 124, "match", "", dict(context, context_frames=7), None, self.root)
        one = tn.pack_plan(pack, 832, 1248, 124, "match", "", {"image": context["image"][-1:], "context_frames": 1}, None, self.root)
        self.assertIsNone(one["extend"])                           # one frame stays the first frame
        self.assertEqual(one["first_frame"].shape[0], 1)

    def test_several_reference_videos_keep_their_tokens(self):
        clips = []
        for index in (1, 2):
            clip = os.path.join(self.root, f"clip{index}.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24", "-f", "lavfi", "-i",
                            "sine=frequency=220:sample_rate=48000", "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", clip], check=True)
            clips.append(self.entry(clip))
        pack = {"version": 2, "prompt": "@image1 dances like @video1 in the street of @video2.", "video_fps": 24.0,
                "max_seconds": 15.0, "images": [self.entry(self.image)], "videos": clips, "audios": [], "refmods": []}
        plan = tn.pack_plan(pack, 256, 384, 22, "match", "", None, None, self.root)
        self.assertEqual(plan["route"], "ref2va")
        self.assertIn("<Video 1>", plan["prompt"])
        self.assertIn("<Video 2>", plan["prompt"])
        self.assertEqual([os.path.basename(tn.split_ref(r)[0]) for r in plan["refs"][1:]], ["ref_video_1.mp4", "ref_video_2.mp4"])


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
        with open(self.record, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        return [row["value"] for row in rows if row["kind"] == kind]

    def test_lip_sync_inputs_reach_tela_and_the_video_returns(self):
        node = tn.SECoursesTelaH3()
        audio = {"waveform": torch.zeros(1, 1, 48000 * 2), "sample_rate": 48000}
        image = torch.rand(1, 128, 96, 3)
        noise = types.SimpleNamespace(seed=20261001)
        result = node.render("A man speaks.", 96, 128, 0, 5, True, tn.DEFAULT_CHECKPOINT, tn.DEFAULT_SPEED_LORA, 1.0, "euler",
                             tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "forced", first_frame=image, audio=audio, noise=noise)
        video, images, out_audio, report = result["result"]
        self.assertEqual(self.requests("/render"), [])  # Tela 0.5.21 answers the old route with 404
        body = self.requests("/v1/videos")[0]
        self.assertEqual(body["frames"], 56)            # 2 s -> 48 frames -> 56 on the 17k+5 grid
        self.assertEqual(body["seed"], 20261001)        # the preset's RandomNoise seed drives Tela too
        self.assertEqual(body["audio"], "forced")
        self.assertEqual(body["size"], "96x128")
        self.assertEqual(body["crf"], tn.TELA_MP4_CRF)  # near-lossless intermediate MP4 (Tela 0.4.5+)
        self.assertNotIn("out", body)                   # the server names the job's MP4; the node downloads it
        # every path is relative to the server's working folder, without a drive letter
        for path in [body["first_frame"], *body["refs"]]:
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
        self.assertEqual(argv[argv.index("--spark-reblock-reuse") + 1], "off")   # 4 steps with Spark
        self.assertEqual(video.get_components().images.shape[0], 56)
        self.assertEqual(images.shape[0], 1)
        self.assertIn("Spark", report)
        self.assertIn(f"Tela {rt.TELA_VERSION}", report)
        self.assertIn("(DiT 1.5 s)", report)

    def test_spark_reblock_reuse_stays_on_for_longer_schedules_and_dense(self):
        node = tn.SECoursesTelaH3()
        eight = "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"
        for spark, knots, expected in ((True, eight, False), (False, tn.TURBO_4STEP_KNOTS, False), (True, "", False),
                                       (True, tn.REF2VA_4STEP_KNOTS, True)):
            rt.SERVER.stop()
            node.render("x", 64, 64, 5, 1, spark, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", knots, "6/3", 1.0, "generate")
            argv = self.requests("argv")[-1]
            self.assertEqual("--spark-reblock-reuse" in argv, expected, (spark, knots))

    def test_new_samplers_are_offered_and_the_old_ones_kept(self):
        offered = tn.SECoursesTelaH3.INPUT_TYPES()["required"]["sampler"][0]
        for name in ("euler", "lcm", "piflow", "res_multistep", "res_2s", "er_sde", "dpmpp_2m", "dpmpp_2m_sde",
                     "dpmpp_3m_sde", "euler_ancestral"):
            self.assertIn(name, offered)
        node = tn.SECoursesTelaH3()
        node.render("x", 64, 64, 5, 1, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "res_multistep", "", "6/3", 1.0, "generate")
        self.assertEqual(self.requests("/v1/videos")[-1]["sampler"], "res_multistep")
        argv = self.requests("argv")[-1]
        self.assertEqual(argv[argv.index("--sampler") + 1], "res_multistep")

    def test_samplers_with_a_step_history_render_their_windows_pinned(self):
        node = tn.SECoursesTelaH3()
        for sampler, blend, expected in (("res_multistep", "auto", "pin"), ("dpmpp_3m_sde", "auto", "pin"),
                                         ("euler", "auto", None), ("euler", "average", "average"), ("er_sde", "pin", "pin")):
            rt.SERVER.stop()
            node.render("x", 64, 64, 5, 1, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, sampler, "", "6/3", 1.0, "generate",
                        window_blend=blend)
            argv = self.requests("argv")[-1]
            got = argv[argv.index("--window-blend") + 1] if "--window-blend" in argv else None
            self.assertEqual(got, expected, (sampler, blend))

    def test_a_still_renders_through_the_images_endpoint(self):
        node = tn.SECoursesTelaH3()
        result = node.render("A red chair.", 96, 64, 1, 3, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler",
                             tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "none")
        video, images, audio, report = result["result"]
        body = self.requests("/v1/images/generations")[0]
        self.assertEqual((body["frames"], body["size"]), (1, "96x64"))
        self.assertNotIn("audio", body)
        self.assertEqual(tuple(images.shape), (1, 64, 96, 3))
        self.assertIn("still 96x64", report)

    def test_a_multi_frame_continuation_reaches_tela_as_extend(self):
        import subprocess as sp
        context = {"image": torch.rand(22, 64, 64, 3), "context_frames": 22,
                   "audio": {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 48000}}
        node = tn.SECoursesTelaH3()
        node.render("He keeps walking.", 64, 64, 56, 1, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", "", "6/3", 1.0,
                    "generate", continuation_frame=context)
        body = self.requests("/v1/videos")[-1]
        self.assertNotIn("first_frame", body)
        # keyframe conditioning like ComfyUI's MiniMaxH3AddGuide (Tela's hard lock refuses sound on a 22-frame span)
        self.assertTrue(body["extend"].endswith("context.mp4:soft"))
        clip = os.path.join(rt.io_dir(), body["extend"][:-len(":soft")])
        probe = sp.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames", "-of", "json", clip],
                       capture_output=True, text=True, check=True)
        streams = json.loads(probe.stdout)["streams"]
        self.assertEqual(sorted(s["codec_type"] for s in streams), ["audio", "video"])
        self.assertEqual(int(next(s for s in streams if s["codec_type"] == "video")["nb_frames"]), 22)
        locked = {"waveform": torch.zeros(1, 1, 48000 * 2), "sample_rate": 48000}
        node.render("He keeps walking.", 64, 64, 56, 1, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", "", "6/3", 1.0,
                    "forced", continuation_frame=context, audio=locked)
        self.assertTrue(self.requests("/v1/videos")[-1]["extend"].endswith("context.mp4:soft"))  # beside a forced soundtrack too
        node.render("He keeps walking.", 64, 64, 56, 1, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", "", "6/3", 1.0,
                    "none", continuation_frame=context)
        self.assertTrue(self.requests("/v1/videos")[-1]["extend"].endswith("context.mp4:soft:no-audio"))

    def test_several_guide_videos_with_locked_audio_send_it_as_its_own_track(self):
        import subprocess as sp
        clips = []
        for index in (1, 2):
            clip = os.path.join(self.tmp.name, f"guide{index}.mp4")
            sp.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=64x64:r=24", "-t", "1", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", clip], check=True)
            clips.append({"kind": "path", "value": clip, "size": ""})
        node = tn.SECoursesTelaH3()
        node.render("<Video 1> meets <Video 2>.", 64, 64, 22, 1, True, tn.DEFAULT_CHECKPOINT, tn.NONE, 1.0, "euler", "",
                    "6/3", 1.0, "forced", audio={"waveform": torch.zeros(1, 2, 48000), "sample_rate": 48000}, tela_refs=clips)
        body = self.requests("/v1/videos")[-1]
        self.assertEqual([os.path.basename(r) for r in body["refs"]], ["guide1.mp4", "guide2.mp4", "audio.wav"])
        self.assertEqual(body["audio"], "forced")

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
            body = self.requests("/v1/videos")[-1]
            for key, white in zip(("first_frame", "last_frame"), top_white):
                png = Image.open(os.path.join(rt.io_dir(), body[key]))
                self.assertEqual(png.size, (96, 96), f"{fit} {key}")
                # stretched: the band stays at the top; cover-cropped (last frame, comfyui): the band is cut off
                self.assertEqual(png.getpixel((48, 2))[0] > 200, white, f"{fit} {key}")
        node.render("A man walks.", 96, 96, 22, 5, True, tn.DEFAULT_CHECKPOINT, tn.DEFAULT_SPEED_LORA, 1.0, "euler",
                    tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "generate", first_frame=frame, keyframe_fit="tela")
        body = self.requests("/v1/videos")[-1]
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
        body = self.requests("/v1/videos")[0]
        names = [os.path.basename(r) for r in body["refs"]]
        self.assertEqual(names, ["ref_0_0.png:0.92mp", "ref_1_0.png", "ref_1_1.png", "ref_2.wav"])
        argv = self.requests("argv")[0]
        self.assertEqual(argv[argv.index("--checkpoint") + 1], tn.DEFAULT_REF2VA_CHECKPOINT)
        self.assertEqual(argv[argv.index("--shift") + 1], "12/3")
        self.assertIn("ref2v.safetensors:1", argv)

    def test_refmods_input_reaches_tela_and_switches_to_ref2va(self):
        from safetensors.torch import save_file
        rm_dir = os.path.join(self.tmp.name, "refmods")
        os.makedirs(rm_dir, exist_ok=True)
        v2 = os.path.join(rm_dir, "vanellope.safetensors")
        save_file({"latent": torch.zeros(1, 24, 2, 4, 4)}, v2, metadata={"refmod_meta": json.dumps({
            "name": "vanellope", "kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 4, "_format_version": 2})})
        node = tn.SECoursesTelaH3()
        sel = json.dumps([{"file": "vanellope.safetensors", "enabled": True, "strength": 0.85, "components": "all", "slot": 1}])
        with mock.patch.object(tn, "_refmod_nodes", return_value=None):
            node.render("@refmod1 waves.", 64, 64, 5, 1, True, tn.DEFAULT_CHECKPOINT, tn.DEFAULT_SPEED_LORA, 1.0, "euler",
                        tn.TURBO_4STEP_KNOTS, "6/3", 1.0, "generate", refmods=sel)
        body = self.requests("/v1/videos")[-1]
        self.assertEqual(body["refmod"], ["vanellope.safetensors:0.85"])
        self.assertEqual(body["prompt"], "<Video 1> waves.")
        self.assertNotIn("refs", body)
        argv = self.requests("argv")[-1]
        self.assertEqual(argv[argv.index("--checkpoint") + 1], tn.DEFAULT_REF2VA_CHECKPOINT)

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
        body = self.requests("/v1/videos")[0]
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

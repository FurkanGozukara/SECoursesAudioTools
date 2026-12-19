"""Tela runtime for the MiniMax H3 presets: install the pinned Tela release, link the model files Tela reads from one
models folder, and keep one warm `tela serve` per ComfyUI process.

Tela (https://github.com/sfumato-ai/tela) is a standalone C++/CUDA engine for MiniMax H3. ComfyUI never loads an H3 model
while a preset runs through Tela: the node unloads ComfyUI's models, hands the inputs to the server and returns its MP4.
Docs: docs/tela_h3.md. Tests: tests/test_tela_h3.py."""

import atexit
import base64
import functools
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

# 0.4.7: no Video VAE tile seams, the FP16 Video VAE file optional. 0.5.x: faster kernels (sm_86/89/120), multi-video Ref2VA,
# --extend continuation, FastH3 Omni and unpruned checkpoints, more samplers, prompt cache; 0.5.21 serves /v1/videos (with
# progress) and turns the old POST /render off by default. Two builds per platform: cu134 (CUDA 13.4, L2 cache hints) for
# drivers with CUDA 13.0+ (R580+), cu128 for CUDA 12.8+ drivers.
TELA_VERSION = "0.5.21"
RELEASES = {
    ("linux", "cu134"): ("tela-linux-x86_64-cu134.tar.gz", 499365688, "591026dd4b57363c82c85073b246552e227e4feb3cea05c5776965d9efb3e7ec"),
    ("linux", "cu128"): ("tela-linux-x86_64-cu128.tar.gz", 632868070, "6d3f4bfaaa75481b8471010152157d8f2f2cfeca147d4deee3f97a60175ad81f"),
    ("win32", "cu134"): ("tela-windows-x86_64-cu134.zip", 479485050, "44669d715816fa1e16beb6280f7038b1ba4117d0d5d1da2921e0be25feae996b"),
    ("win32", "cu128"): ("tela-windows-x86_64-cu128.zip", 604272017, "5070637e50f69696ae19f60f13c9c3c858047b8c7a573b9738405f701bc98f30"),
}
RELEASE_URL = "https://github.com/sfumato-ai/tela/releases/download/v{version}/{name}"

# Files Tela finds by name in <models>/vae and <models>/text_encoders. Tela reads every model as <models>/<category>/<name>
# (diffusion_models, loras, text_encoders, vae) and searches no subfolder.
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
VIDEO_VAE_INT8 = "minimax_h3_video_vae_int8_convrot.safetensors"  # INT8 decoder plus the full encoder (Tela 0.4.6+)
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"            # optional: Tela encodes with it when present
IMAGE_VAES = ("ostris_h3_image_vae_fp16.safetensors", "minimax_h3_image_vae_fp16.safetensors")
DOWNLOADS = {
    TEXT_ENCODER: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    VIDEO_VAE_INT8: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors",
    AUDIO_VAE: "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors",
}

WORK_DIR = "work"  # tela serve's --work-dir, under io_dir(): where it writes each job's MP4 until the node collects it

_LOCK = threading.RLock()


def log(message):
    print(f"[Tela H3] {message}", flush=True)


def platform_key():
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "win32":
        return "win32"
    raise RuntimeError(f"Tela ships for Linux and Windows only; this system is {sys.platform}")


@functools.lru_cache(maxsize=None)
def cuda_build():
    """'cu134' when the NVIDIA driver runs CUDA 13.0 or newer, else 'cu128' (Tela's own installer rule);
    SECOURSES_TELA_CUDA (or Tela's TELA_CUDA) picks one. nvidia-smi prints 'CUDA Version: 13.0' up to the 59x drivers and
    'CUDA UMD Version: 13.4' from the 600 drivers on (Tela 0.5.21's install.ps1 reads only the first form)."""
    forced = (os.environ.get("SECOURSES_TELA_CUDA") or os.environ.get("TELA_CUDA") or "").strip().lower()
    if forced:
        if forced not in ("cu134", "cu128"):
            raise ValueError(f"SECOURSES_TELA_CUDA must be cu134 or cu128, got '{forced}'")
        return forced
    smi = shutil.which("nvidia-smi") or os.path.join(os.environ.get("ProgramFiles", ""), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")
    try:
        text = subprocess.run([smi], capture_output=True, text=True, errors="replace", timeout=30,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        text = ""
    match = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.", text)
    return "cu134" if match and int(match.group(1)) >= 13 else "cu128"


def home():
    """Where the release and the model links live: SECOURSES_TELA_HOME, else ComfyUI's models/tela."""
    if os.environ.get("SECOURSES_TELA_HOME"):
        return os.path.abspath(os.environ["SECOURSES_TELA_HOME"])
    import folder_paths
    return os.path.join(folder_paths.models_dir, "tela")


def io_dir():
    """The Tela server's working folder. Every file a render reads or writes is passed relative to it, because Tela's
    `path[:size]` and `file:strength` syntax cannot carry a Windows drive colon."""
    path = os.path.join(home(), "io")
    os.makedirs(path, exist_ok=True)
    return path


def prune_io(max_age_hours=24):
    """Remove this node's own render folders (`YYYYMMDD_<10 hex>` under io_dir()) older than `max_age_hours`.

    Several ComfyUI services can share one io_dir() and prune at the same moment: a folder another service removes between the
    scan and its stat is skipped, never an error (five services on one host, December 13, 2026: four renders failed with
    FileNotFoundError from entry.stat())."""
    cutoff = time.time() - max_age_hours * 3600
    for entry in os.scandir(io_dir()):
        if not (entry.is_dir(follow_symlinks=False) and re.fullmatch(r"\d{8}_[0-9a-f]{10}", entry.name)):
            continue
        try:
            stale = entry.stat().st_mtime < cutoff
        except FileNotFoundError:
            continue
        if stale:
            shutil.rmtree(entry.path, ignore_errors=True)
    # the servers' --work-dir: job MP4s a stopped server never handed over (the node deletes each job it collects)
    if os.path.isdir(os.path.join(io_dir(), WORK_DIR)):
        for entry in os.scandir(os.path.join(io_dir(), WORK_DIR)):
            try:
                if entry.is_file(follow_symlinks=False) and entry.stat().st_mtime < cutoff:
                    os.remove(entry.path)
            except FileNotFoundError:
                continue


def place(path, folder):
    """`path` reachable inside `folder` (under io_dir()): itself when already there, else a link (or a copy)."""
    path = os.path.abspath(path)
    try:
        if os.path.commonpath([path, os.path.abspath(io_dir())]) == os.path.abspath(io_dir()):
            return path
    except ValueError:  # another drive
        pass
    target = os.path.join(folder, os.path.basename(path))
    if not os.path.lexists(target):
        try:
            os.symlink(path, target)
        except (OSError, NotImplementedError):
            try:
                os.link(path, target)
            except OSError:
                shutil.copy2(path, target)
    return target


def relative(path):
    """`path` (under io_dir()) as the forward-slash relative path Tela gets."""
    return os.path.relpath(path, io_dir()).replace("\\", "/")


def sha256(path, block=16 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, target, size=None, expected=None):
    part = target + ".part"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    done = os.path.getsize(part) if os.path.exists(part) else 0
    request = urllib.request.Request(url, headers={"User-Agent": "SECoursesAudioTools-Tela", **({"Range": f"bytes={done}-"} if done else {})})
    with urllib.request.urlopen(request, timeout=60) as response:
        if done and response.status != 206:
            done = 0
        total = (size or 0) or (done + int(response.headers.get("Content-Length") or 0))
        mode = "ab" if done else "wb"
        last = time.monotonic()
        with open(part, mode) as handle:
            while chunk := response.read(8 << 20):
                handle.write(chunk)
                done += len(chunk)
                if time.monotonic() - last > 5:
                    last = time.monotonic()
                    log(f"downloading {os.path.basename(target)}: {done / 1e9:.2f} / {total / 1e9:.2f} GB")
    if size and os.path.getsize(part) != size:
        raise IOError(f"{os.path.basename(target)}: {os.path.getsize(part)} bytes, expected {size}; delete {part} and retry")
    if expected and sha256(part) != expected:
        raise IOError(f"{os.path.basename(target)}: checksum differs from the pinned release; the partial file is kept at {part}")
    os.replace(part, target)


def binary():
    """Path of the Tela executable: SECOURSES_TELA_BIN, else the pinned release under home(), installed on first use."""
    if os.environ.get("SECOURSES_TELA_BIN"):
        path = os.environ["SECOURSES_TELA_BIN"]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"SECOURSES_TELA_BIN points to a missing file: {path}")
        return path
    key, build = platform_key(), cuda_build()
    name, size, digest = RELEASES[key, build]
    root = os.path.join(home(), f"v{TELA_VERSION}-{build}")
    exe = os.path.join(root, "bin", "tela.exe" if key == "win32" else "tela")
    with _LOCK:
        if os.path.isfile(exe):
            return exe
        archive = os.path.join(home(), "downloads", f"v{TELA_VERSION}", name)
        if not os.path.isfile(archive) or os.path.getsize(archive) != size:
            log(f"installing Tela {TELA_VERSION} {build} ({size / 1e6:.0f} MB, once)")
            _download(RELEASE_URL.format(version=TELA_VERSION, name=name), archive, size, digest)
        staging = tempfile.mkdtemp(prefix=f"v{TELA_VERSION}-{build}.", dir=home())
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    target = os.path.realpath(os.path.join(staging, member))
                    if os.path.commonpath([target, os.path.realpath(staging)]) != os.path.realpath(staging):
                        raise ValueError(f"unsafe path in the Tela archive: {member}")
                z.extractall(staging)
        else:
            with tarfile.open(archive) as t:
                try:
                    t.extractall(staging, filter="data")
                except TypeError:  # Python without extraction filters: check the paths ourselves
                    for member in t.getmembers():
                        target = os.path.realpath(os.path.join(staging, member.name))
                        if os.path.commonpath([target, os.path.realpath(staging)]) != os.path.realpath(staging) or member.issym() or member.islnk():
                            raise ValueError(f"unsafe entry in the Tela archive: {member.name}")
                    t.extractall(staging)
        if os.path.isdir(root):
            os.replace(root, root + f".old{int(time.time())}")
        os.replace(staging, root)
        if key == "linux":
            os.chmod(exe, 0o755)
        log(f"Tela {TELA_VERSION} {build} installed in {root}")
        return exe


# ------------------------------------------------------------------------------------------------ models
def find_model(category, name):
    """Absolute path of a model by file name (any subfolder of any configured folder of `category`), or None."""
    import folder_paths
    wanted = name.replace("\\", "/").split("/")[-1].casefold()
    for relative in folder_paths.get_filename_list(category):
        if relative.replace("\\", "/").split("/")[-1].casefold() == wanted:
            return folder_paths.get_full_path(category, relative)
    return None


def _same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _junction(link, target):
    """A directory junction `link` -> `target`. mklink prints why it failed (a drive without NTFS, a network drive) to
    stderr, so a failure carries that text."""
    done = subprocess.run(["cmd", "/c", "mklink", "/J", link, target], capture_output=True, encoding="oem", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if done.returncode:
        raise OSError(f"mklink /J failed: {(done.stderr or done.stdout).strip() or f'exit code {done.returncode}'}")


def _is_junction(path):
    return os.path.isdir(path) and (os.path.islink(path) or (hasattr(os.path, "isjunction") and os.path.isjunction(path)))


def link_category(view, category, files):
    """Make `view/category` show every file of `files` ({name: absolute path}) at its top level: a link per file
    (symbolic, else hard), else (Windows without symlink rights, other drive) a directory junction to their one folder."""
    folder = os.path.join(view, category)
    parents = {os.path.dirname(p) for p in files.values()}
    if _is_junction(folder):
        if len(parents) == 1 and _same_file(folder, next(iter(parents))):
            return folder
        os.rmdir(folder)  # removes only the junction itself, never its target
    os.makedirs(folder, exist_ok=True)
    failed = {}
    for name, source in files.items():
        link = os.path.join(folder, name)
        if os.path.lexists(link):
            if _same_file(link, source):
                continue
            os.unlink(link)
        try:
            os.symlink(source, link)
            continue
        except (OSError, NotImplementedError):
            pass
        try:
            os.link(source, link)
            continue
        except OSError as exc:
            if category == "refmods":
                shutil.copy2(source, link)
                continue
            failed[name] = exc
    if not failed:
        return folder
    reasons = "; ".join(f"{k}: {v}" for k, v in failed.items())
    if sys.platform == "win32" and len(parents) == 1 and not any(os.scandir(folder)):
        os.rmdir(folder)
        try:
            _junction(folder, next(iter(parents)))
        except OSError as exc:
            raise OSError(f"Tela cannot link {sorted(failed)} into {folder}. Hard link: {reasons}. Junction: {exc}") from exc
        return folder
    raise OSError(f"Tela needs {sorted(failed)} in one folder it can read. Turn on Windows Developer Mode (allows links), "
                  f"or keep these files on the same drive as {view}, or in one folder: " + reasons)


def models_root(found):
    """The folder that already holds every file of `found` ({category: {name: path}}) as <folder>/<category>/<name>
    (ComfyUI's own models folder, as a rule), or None. Tela reads exactly these paths, so that folder serves as --models."""
    roots = {}
    for category, files in found.items():
        for name, path in files.items():
            folder, base = os.path.split(os.path.abspath(path))
            if os.path.normcase(base) != os.path.normcase(name) or os.path.normcase(os.path.basename(folder)) != os.path.normcase(category):
                return None
            roots[os.path.normcase(os.path.dirname(folder))] = os.path.dirname(folder)
    return next(iter(roots.values())) if len(roots) == 1 else None


def model_view(image_mode=False, extra=None):
    """The folder passed as Tela's --models: vae/, text_encoders/, and the DiT and LoRAs of this run (`extra`,
    {category: {file name: absolute path}}) as links to the ComfyUI model files; where no link can be made, the folder
    that holds them all (models_root). Tela gets bare file names: its `file:strength` syntax cannot carry a Windows drive
    colon."""
    needed = {"text_encoders": [TEXT_ENCODER], "vae": [AUDIO_VAE]}
    optional = {"vae": [VIDEO_VAE_INT8, VIDEO_VAE] + list(IMAGE_VAES)}
    found, missing = {"text_encoders": {}, "vae": {}}, []
    for category, files in (extra or {}).items():
        found.setdefault(category, {}).update(files)
    for category, names in needed.items():
        for name in names:
            path = find_model(category, name)
            if path is None:
                missing.append((category, name))
            else:
                found[category][name] = path
    for category, names in optional.items():
        for name in names:
            path = find_model(category, name)
            if path is not None:
                found[category][name] = path
    if not any(n in found["vae"] for n in (VIDEO_VAE_INT8, VIDEO_VAE)):
        # either Video VAE file serves Tela: the INT8 ConvRot file (the presets' own) or the FP16 one
        missing.append(("vae", VIDEO_VAE_INT8))
    if image_mode and not any(n in found["vae"] for n in IMAGE_VAES):
        missing.append(("vae", IMAGE_VAES[1]))
    if missing:
        import folder_paths
        rows = "\n".join(f"  models/{c}/{n}" + (f"  <- {DOWNLOADS[n]}" if n in DOWNLOADS else "") for c, n in missing)
        # the folders ComfyUI scans (its own, extra_model_paths.yaml and SwarmUI's), so a file kept elsewhere shows at once
        searched = "\n".join(f"  {c}: " + "; ".join(folder_paths.get_folder_paths(c)) for c in sorted({c for c, _ in missing}))
        raise FileNotFoundError("Tela needs these model files (download them with the SwarmUI model downloader's MiniMax H3 "
                                "bundle, or from the links):\n" + rows + "\nComfyUI looks for them in these folders:\n" + searched)
    view = os.path.join(home(), "models")
    with _LOCK:
        try:
            for category, files in found.items():
                # one folder per category: when the files sit in different folders, the junction fallback is impossible,
                # so the per-file links are the only route
                link_category(view, category, files)
        except OSError as exc:
            # a drive without links (exFAT, FAT32, a network share): Tela reads the files in place when one folder holds
            # them all, on the drive of its working folder (the node passes --models relative to it)
            root = models_root(found)
            if root is None or os.path.splitdrive(root)[0].casefold() != os.path.splitdrive(view)[0].casefold():
                raise OSError(f"{exc}\nWithout links Tela also reads the files in place when one folder on the drive of {view} "
                              f"holds every one of them directly in its {', '.join(sorted(found))} subfolders, "
                              f"as ComfyUI's models folder does") from exc
            log(f"this drive takes no links: Tela reads the model files in place from {root}")
            return root
    return view


# ------------------------------------------------------------------------------------------------ server
def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _job_object():
    """Windows: a job object that ends the Tela server with this process, even after a crash."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                   "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    job = kernel.CreateJobObjectW(None, None)
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    return kernel, job


class Server:
    """One warm `tela serve`; a different configuration (checkpoint, LoRAs, Spark, schedule) restarts it."""

    def __init__(self):
        self.proc = None
        self.key = None
        self.url = None
        self.log_path = None
        self._job = None

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)
        self.proc, self.key, self.url = None, None, None

    def tail(self, lines=25):
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as handle:
                return "".join(handle.readlines()[-lines:])
        except (OSError, TypeError):
            return ""

    def ensure(self, args, env_extra=None, startup_timeout=1800, late_args=None):
        """A warm server for `args`. `late_args` (a function) adds flags measured only when a server starts, such as the
        VRAM budget; a `--vram-budget-choice X` pair in `args` only keys the server and is not passed to Tela."""
        key = json.dumps([args, env_extra or {}])
        if self.alive() and self.key == key:
            return self.url
        self.stop()
        exe = binary()
        port = _free_port()
        flags = list(args)
        if "--vram-budget-choice" in flags:
            i = flags.index("--vram-budget-choice")
            del flags[i:i + 2]
        flags += list(late_args() if late_args else [])
        # the node hands Tela files from io_dir() by path, and its job MP4s land in io_dir()/work
        argv = [exe, "serve", "--listen", f"127.0.0.1:{port}", "--preview", "off", "--allow-local-paths",
                "--work-dir", WORK_DIR] + flags
        if exe.endswith(".py"):  # a Python stand-in (tests)
            # the base interpreter: a Windows venv python.exe is a launcher whose child would outlive terminate()
            argv = [getattr(sys, "_base_executable", None) or sys.executable] + argv
        env = dict(os.environ, NO_COLOR="1", TELA_OVERWRITE="1", **(env_extra or {}))
        # Tela 0.5.21 stops when it finds no ffmpeg: it uses the one this node uses (FFMPEG, else PATH)
        ffmpeg = shutil.which(os.environ.get("FFMPEG") or "ffmpeg")
        if ffmpeg and "TELA_FFMPEG" not in env:
            env["TELA_FFMPEG"] = ffmpeg
        # Tela's disk cache (prompt encodings, NVFP4 calibrations, RAM-short spill files) lives with its other files,
        # not in the user profile (its default ~/.cache/tela)
        env.setdefault("TELA_CACHE", os.path.join(home(), "cache"))
        if sys.platform == "win32":
            # tela.exe loads cudart/cublasLt from its own folder
            env["PATH"] = os.path.dirname(exe) + os.pathsep + env.get("PATH", "")
        self.log_path = os.path.join(home(), "logs", f"serve_{os.getpid()}.log")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        log("starting: " + " ".join(argv[1:]))
        stream = open(self.log_path, "ab")
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            def _bind_to_parent():
                try:
                    import ctypes
                    ctypes.CDLL("libc.so.6").prctl(1, 15)  # PR_SET_PDEATHSIG, SIGTERM
                except OSError:
                    pass
            kwargs["preexec_fn"] = _bind_to_parent
        self.proc = subprocess.Popen(argv, cwd=io_dir(), env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, **kwargs)
        stream.close()
        if sys.platform == "win32":
            try:
                import ctypes
                if self._job is None:
                    self._job = _job_object()
                kernel, job = self._job
                handle = kernel.OpenProcess(0x0100 | 0x0001, False, self.proc.pid)  # SET_QUOTA | TERMINATE
                kernel.AssignProcessToJobObject(job, handle)
                kernel.CloseHandle(handle)
            except Exception as exc:  # noqa: BLE001 - the atexit stop still covers a normal exit
                log(f"job object unavailable ({exc}); the server stops with ComfyUI's normal exit")
        self.url = f"http://127.0.0.1:{port}"
        self.key = key
        deadline = time.monotonic() + startup_timeout
        while True:
            if self.proc.poll() is not None:
                code, tail = self.proc.returncode, self.tail()
                self.proc, self.key, self.url = None, None, None
                hint = ("\nThis is Tela's CUDA 13 build (cu134); with an older NVIDIA driver update the driver or set "
                        "SECOURSES_TELA_CUDA=cu128.") if "-cu134" in exe else ""
                raise RuntimeError(f"Tela server exited with code {code} during startup:\n{tail}{hint}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as response:
                    health = json.load(response)
                if health.get("ready"):
                    log(f"ready on {health.get('gpu')} ({health.get('vram_free_mb')} MB free)")
                    return self.url
            except (OSError, ValueError):
                pass
            if time.monotonic() > deadline:
                tail = self.tail()
                self.stop()
                raise TimeoutError(f"Tela server not ready within {startup_timeout} s:\n{tail}")
            time.sleep(1.0)

    def call(self, path, body=None, timeout=60, method=None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.url + path, data=data, method=method or ("POST" if body is not None else "GET"),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:4000]
            raise RuntimeError(f"Tela {path} failed (HTTP {exc.code}): {detail}") from None

    def _cancel(self, interrupted):
        """True (and the server stopped) when ComfyUI's cancel was pressed: a running Tela job cannot be aborted otherwise."""
        if interrupted is not None and interrupted():
            log("cancel requested: stopping the Tela server (its next run starts it again)")
            self.stop()
            return True
        return False

    def render(self, body, out, interrupted=None, progress=None, timeout=7200):
        """A video job: POST /v1/videos, its 0-100 progress passed to `progress` while it runs, then its MP4 written to
        `out` and the job deleted. The job reply (frames, width, height, tela timings), or None after a cancel."""
        job = self.call("/v1/videos", body)["id"]
        deadline = time.monotonic() + timeout
        while True:
            if self._cancel(interrupted):
                return None
            try:
                reply = self.call(f"/v1/videos/{job}")
            except OSError:
                if self.alive():
                    raise
                raise RuntimeError("Tela server stopped during the render:\n" + self.tail()) from None
            if progress is not None:
                progress(int(reply.get("progress") or 0))
            if reply.get("status") == "completed":
                break
            if reply.get("status") == "failed":
                error = (reply.get("error") or {}).get("message") or "no message"
                raise RuntimeError(f"Tela render failed: {error}\n{self.tail(12)}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"Tela render not done within {timeout} s:\n{self.tail(12)}")
            time.sleep(0.5)
        with urllib.request.urlopen(f"{self.url}/v1/videos/{job}/content", timeout=600) as response, open(out, "wb") as handle:
            shutil.copyfileobj(response, handle, 8 << 20)
        try:
            self.call(f"/v1/videos/{job}", method="DELETE")
        except (OSError, RuntimeError) as exc:  # the server reaps finished jobs after an hour by itself
            log(f"could not delete job {job}: {exc}")
        return reply

    def image(self, body, out, interrupted=None, timeout=7200):
        """A still: POST /v1/images/generations, waiting in a thread so a ComfyUI cancel can stop the server; the PNG is
        written to `out`. The reply ('size' WxH), or None after a cancel."""
        result = {}

        def worker():
            try:
                result["value"] = self.call("/v1/images/generations", dict(body, response_format="b64_json"), timeout=timeout)
            except Exception as exc:  # noqa: BLE001 - re-raised in the caller
                result["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        while thread.is_alive():
            thread.join(0.5)
            if self._cancel(interrupted):
                return None
            if not self.alive():
                thread.join(5)
                if "value" not in result:
                    raise RuntimeError("Tela server stopped during the render:\n" + self.tail())
        if "error" in result:
            error = result["error"]
            raise RuntimeError(f"Tela image request failed: {type(error).__name__}: {error}\n{self.tail(12)}")
        reply = result["value"]
        with open(out, "wb") as handle:
            handle.write(base64.b64decode(reply["data"][0]["b64_json"]))
        return reply

    def free(self):
        if self.alive():
            try:
                return self.call("/free", {}, timeout=120)
            except Exception as exc:  # noqa: BLE001
                log(f"/free failed: {exc}")
        return None


# One warm server per process, even when two copies of this node pack load (ComfyUI's custom_nodes and SwarmUI's DLNodes):
# every copy shares the first one's server, so the VRAM hooks always see the server that is actually running.
_SHARED = sys.modules.setdefault("_secourses_tela_shared", type(sys)("_secourses_tela_shared"))
if not hasattr(_SHARED, "SERVER"):
    _SHARED.SERVER = Server()
    atexit.register(_SHARED.SERVER.stop)
SERVER = _SHARED.SERVER
HOOK_VERSION = 2  # the newest loaded copy's hooks replace an older copy's

"""A stand-in for `tela serve` 0.5.21 used by test_tela_h3.py: answers /health, /free, /v1/videos (an async job with
progress, its MP4 in --work-dir, /content and DELETE) and /v1/images/generations (b64_json) like Tela, refuses the old
POST /render (off without --allow-legacy-render) and local file paths without --allow-local-paths, writes a tiny MP4 (or
PNG) with ffmpeg and records every request in FAKE_TELA_LOG. FAKE_TELA_FAIL makes every video job fail with that text."""
import base64
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--listen") + 1].rsplit(":", 1)[1])
work = args[args.index("--work-dir") + 1] if "--work-dir" in args else "."
local_paths = "--allow-local-paths" in args
record = os.environ.get("FAKE_TELA_LOG")
jobs = {}


def note(kind, value):
    if record:
        with open(record, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": kind, "value": value}) + "\n")


note("argv", args)
note("env", {k: os.environ.get(k) for k in ("TELA_FFMPEG", "TELA_CACHE")})


def error(message):
    return {"error": {"message": message, "type": "invalid_request_error", "param": None, "code": "invalid_request"}}


def check(body):
    """The request checks tela serve makes before it queues a job, or None."""
    if "out" in body and not local_paths:
        return "'out' is not allowed over HTTP"
    paths = list(body.get("refs") or []) + [body[k] for k in ("first_frame", "last_frame", "extend") if k in body]
    if paths and not local_paths:
        return "local file paths are not allowed over HTTP"
    audio = body.get("audio")
    if audio is not None and audio not in ("forced", "generate", "none") and not audio.startswith("forced:"):
        return f"'audio' must be forced, generate, or none, got '{audio}'"
    for item in body.get("refmod") or []:
        if "/" in item or "\\" in item:
            return f"'refmod' must be a bare model identifier without path separators, got '{item}'"
    return None


def run_job(job, body):
    w, h = map(int, body["size"].split("x"))
    frames = int(body["frames"])
    for step in (25, 50, 75):
        time.sleep(0.05)
        job.update(status="in_progress", progress=step)
    if os.environ.get("FAKE_TELA_FAIL"):
        job.update(status="failed", error={"code": "server_error", "message": os.environ["FAKE_TELA_FAIL"]})
        return
    out = os.path.join(work, job["id"] + ".mp4")
    os.makedirs(work, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=s={w}x{h}:r=24", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000", "-frames:v", str(frames), "-t", str(frames / 24), "-c:v",
                    "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out], check=True)
    job.update(status="completed", progress=100, frames=frames, width=w, height=h, path=out,
               tela={"wall_ms": 2.0, "dit_ms": 1500.0, "encode_ms": 0.0, "decode_ms": 0.0, "io_ms": 0.0})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def job(self):
        return jobs.get(self.path.split("/")[3])

    def do_GET(self):
        if self.path == "/health":
            return self.reply({"status": "ok", "ok": True, "ready": True, "version": "0.5.21", "gpu": "fake", "vram_free_mb": 1})
        if self.path.startswith("/v1/videos/"):
            job = self.job()
            if job is None:
                return self.reply(error("video job not found"), 404)
            if self.path.endswith("/content"):
                if job["status"] != "completed":
                    return self.reply(error("video job is not completed yet"), 409)
                data = open(job["path"], "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            return self.reply({k: v for k, v in job.items() if k != "path"})
        self.reply(error("no route"), 404)

    def do_DELETE(self):
        job = self.job()
        note("DELETE", self.path)
        if job is None:
            return self.reply(error("video job not found"), 404)
        if job["status"] == "in_progress":
            return self.reply(error("cannot delete a video job while in_progress"), 409)
        if job.get("path") and os.path.exists(job["path"]):
            os.remove(job["path"])
        del jobs[job["id"]]
        self.reply({"id": job["id"], "object": "video.deleted", "deleted": True})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        note(self.path, body)
        if self.path == "/free":
            return self.reply({"ok": True, "status": "ok"})
        if self.path == "/render":  # Tela 0.5.21 without --allow-legacy-render
            return self.reply(error("legacy POST /render is disabled (pass --allow-legacy-render to enable)"), 404)
        problem = check(body)
        if problem:
            return self.reply(error(problem), 400)
        if self.path == "/v1/videos":
            job = {"id": f"vid_{len(jobs) + 1:08d}_fake", "object": "video", "status": "queued", "progress": 0, "error": None}
            jobs[job["id"]] = job
            threading.Thread(target=run_job, args=(job, body), daemon=True).start()
            return self.reply(dict(job), 202)
        if self.path == "/v1/images/generations":
            w, h = map(int, body["size"].split("x"))
            out = os.path.join(work, "img_fake.png")
            os.makedirs(work, exist_ok=True)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s={w}x{h}", "-frames:v", "1", out],
                           check=True)
            data = base64.b64encode(open(out, "rb").read()).decode()
            os.remove(out)
            return self.reply({"created": 0, "data": [{"b64_json": data}], "output_format": "png", "size": f"{w}x{h}"})
        self.reply(error("no route"), 404)


ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

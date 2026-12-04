"""A stand-in for `tela serve` used by test_tela_h3.py: answers /health, /render and /free like Tela, writes a tiny
MP4 (or PNG) with ffmpeg when available and records every request in FAKE_TELA_LOG."""
import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
port = int(args[args.index("--listen") + 1].rsplit(":", 1)[1])
record = os.environ.get("FAKE_TELA_LOG")


def note(kind, value):
    if record:
        with open(record, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": kind, "value": value}) + "\n")


note("argv", args)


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

    def do_GET(self):
        if self.path == "/health":
            self.reply({"ok": True, "ready": True, "gpu": "fake", "vram_free_mb": 1})
        else:
            self.reply({"ok": False}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        note(self.path, body)
        if self.path == "/free":
            return self.reply({"ok": True})
        if body.get("audio") not in (None, "forced", "generate", "none"):  # as tela serve: no audio file in the body
            return self.reply({"ok": False, "error": f"'audio' must be forced, generate, or none, got '{body['audio']}'"}, 400)
        out = body["out"]
        w, h = map(int, body["size"].split("x"))
        frames = int(body["frames"])
        if out.endswith(".png"):
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=gray:s={w}x{h}", "-frames:v", "1", out]
        else:
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=s={w}x{h}:r=24", "-f", "lavfi", "-i",
                   "sine=frequency=440:sample_rate=48000", "-frames:v", str(frames), "-t", str(frames / 24), "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out]
        subprocess.run(cmd, check=True)
        self.reply({"ok": True, "out": out, "frames": frames, "width": w, "height": h, "dit_ms": 1.0})


HTTPServer(("127.0.0.1", port), Handler).serve_forever()

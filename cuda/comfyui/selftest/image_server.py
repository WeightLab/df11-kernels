"""Fake ComfyUI for --seeds (2026-10-27): every prompt succeeds; the image is a 4 x 4 PNG whose colour is the
sampler's seed modulo 256, so equal seeds give equal images. Records each prompt's loader class and seed in
image_server.log. Options: --df11-off SEED makes the DF11 image of that seed differ; --one-colour gives every seed
the same image; --cached marks the sampler as served from cache.

    python image_server.py [--df11-off SEED] [--one-colour] [--cached] &   # port 8199
"""
import argparse, io, itertools, json
from http.server import BaseHTTPRequestHandler, HTTPServer

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--df11-off", type=int)
ap.add_argument("--one-colour", action="store_true")
ap.add_argument("--cached", action="store_true")
a = ap.parse_args()
n, prompts = itertools.count(), {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def _send(self, b, ctype="application/json"):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        wf = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        pid = f"p{next(n)}"
        prompts[pid] = (wf["loader"]["class_type"], wf["sample"]["inputs"]["seed"])
        with open("image_server.log", "a") as f:
            f.write(f"{pid} {prompts[pid][0]} {prompts[pid][1]}\n")
        self._send(json.dumps({"prompt_id": pid}).encode())

    def do_GET(self):
        if self.path.startswith("/view"):
            pid = self.path.split("filename=")[1].split("&")[0]
            cls, seed = prompts[pid]
            c = 7 if a.one_colour else seed % 256
            if a.df11_off == seed and cls == "WeightLabDFloat11Loader":
                c = (c + 1) % 256
            buf = io.BytesIO(); Image.new("RGB", (4, 4), (c, c, c)).save(buf, "PNG")
            return self._send(buf.getvalue(), "image/png")
        pid = self.path.rsplit("/", 1)[-1]
        msgs = [["execution_cached", {"nodes": ["sample"] if a.cached else []}]]
        self._send(json.dumps({pid: {"status": {"status_str": "success", "messages": msgs},
                                     "outputs": {"save": {"images": [{"filename": pid, "subfolder": "", "type": "output"}]}}}}).encode())


HTTPServer(("127.0.0.1", 8199), H).serve_forever()

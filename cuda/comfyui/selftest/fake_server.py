"""Fake ComfyUI: every prompt fails; the first with a CUDA error, so the driver must stop after one case."""
import itertools, json
from http.server import BaseHTTPRequestHandler, HTTPServer
n = itertools.count()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, o):
        b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"])); self._send({"prompt_id": f"p{next(n)}"})
    def do_GET(self):
        pid = self.path.rsplit("/", 1)[-1]
        msg = "CUDA error: an illegal memory access was encountered" if pid == "p0" else "other failure"
        self._send({pid: {"status": {"status_str": "error", "messages": [["execution_error", {"exception_message": msg}]]}}})
HTTPServer(("127.0.0.1", 8199), H).serve_forever()

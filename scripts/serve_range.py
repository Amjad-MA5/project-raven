#!/usr/bin/env python3
"""Static file server with HTTP Range + CORS support (Potree 2.0 reads octree.bin by byte range).
Python's built-in http.server ignores Range headers, so it cannot serve Potree 2.0 data.
Usage: serve_range.py [directory] [port] [bind]   (default: . 8080 127.0.0.1)"""
import os, re, sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

class _Limited:
    def __init__(self, f, n): self.f, self.n = f, n
    def read(self, k=-1):
        if self.n <= 0: return b""
        k = self.n if k is None or k < 0 else min(k, self.n)
        b = self.f.read(k); self.n -= len(b); return b
    def close(self): self.f.close()

class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def send_head(self):
        path = self.translate_path(self.path)
        rng = self.headers.get("Range")
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        size = os.path.getsize(path)
        if not m or (m.group(1) == "" and m.group(2) == ""):
            return super().send_head()
        if m.group(1) == "":                       # suffix range: last N bytes
            start, end = max(0, size - int(m.group(2))), size - 1
        else:
            start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
        end = min(end, size - 1)
        if start >= size or start > end:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0"); self.end_headers(); return None
        f = open(path, "rb"); f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        return _Limited(f, end - start + 1)

if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
    bind = sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1"
    print(f"serving {os.path.abspath(d)} on http://{bind}:{port}  (Range+CORS)", flush=True)
    ThreadingHTTPServer((bind, port), partial(Handler, directory=d)).serve_forever()

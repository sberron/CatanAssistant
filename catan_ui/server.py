"""A tiny local web server for the placement UI (standard library only).

    python -m catan_ui            # then open http://127.0.0.1:8765
    python -m catan_ui --open     # ...and open the browser for you

It listens on this computer only (127.0.0.1) and never talks to colonist.io:
you paste a screenshot, it answers.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import api

STATIC = Path(__file__).with_name("static")


class Handler(BaseHTTPRequestHandler):
    server_version = "catan-ui"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        if self.server.verbose:
            super().log_message(fmt, *args)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/layout":
            self._json(api.layout())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > api.MAX_IMAGE_BYTES:
            self._json({"error": "request too big"}, 413)
            return
        body = self.rfile.read(n)
        try:
            if self.path == "/api/read":
                self._json(api.read_image(body))
            elif self.path == "/api/analyze":
                self._json(api.analyze(json.loads(body or b"{}")))
            else:
                self._json({"error": "not found"}, 404)
        except (api.InputError, json.JSONDecodeError) as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # show it on the page rather than hang
            traceback.print_exc()
            self._json({"error": f"internal error: {e}"}, 500)


def make_server(port: int = 8765, verbose: bool = False) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.verbose = verbose
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="catan_ui", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    ap.add_argument("--verbose", action="store_true", help="log each request")
    a = ap.parse_args(argv)
    srv = make_server(a.port, a.verbose)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"Catan placement helper running at {url}  (Ctrl+C to stop)")
    if a.open:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

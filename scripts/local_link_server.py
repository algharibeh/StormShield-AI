"""Loopback file server for moving files between this computer and a Colab runtime.

The browser tab that shows the Colab notebook runs on this computer, so a script in a
notebook cell can reach a server bound to 127.0.0.1 here. This server hands out the files
of one folder (inputs for a run) and accepts files into another (the outputs of a run).
It listens on the loopback address only, and every request must carry the token printed at
start-up.

Usage:
  python scripts/local_link_server.py --serve colab/private/step1_inputs --inbox results/runs/_incoming
Then paste colab/local_link_relay.js into the browser console of the notebook page and run
  linkRelay.start({token: "<token>"})
The notebook side is scripts/colab_local_link.py.
"""
import argparse
import hashlib
import http.server
import json
import os
import re
import secrets
from urllib.parse import parse_qs, urlparse

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+_-]{0,150}$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def make_handler(serve_dir, inbox, token):
    listing = {}
    seen = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _cors(self):
            # Colab runs cell output in a sandboxed frame whose origin varies (it can be "null"), so the
            # origin is echoed and the token, not the origin, is what admits a request
            origin = self.headers.get("Origin", "")
            if origin not in seen:
                seen.add(origin)
                print("request origin:", origin or "(none)", flush=True)
            self.send_header("Access-Control-Allow-Origin", origin or "*")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "content-type")

        def _send(self, code, body=b"", ctype="application/octet-stream"):
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _query(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            ok = secrets.compare_digest(q.get("token", ""), token)
            return u.path, q, ok

        def do_OPTIONS(self):
            self._send(204)

        def do_GET(self):
            path, q, ok = self._query()
            if not ok:
                return self._send(403, b"token")
            if path == "/list":
                out = []
                for name in sorted(os.listdir(serve_dir)):
                    p = os.path.join(serve_dir, name)
                    if os.path.isfile(p) and SAFE_NAME.match(name) and not name.endswith(".part"):
                        key = (name, os.path.getsize(p), os.path.getmtime(p))
                        if key not in listing:
                            listing[key] = sha256(p)
                        out.append(dict(name=name, bytes=key[1], sha256=listing[key]))
                return self._send(200, json.dumps(out).encode(), "application/json")
            if path == "/inbox":
                out = [dict(name=n, bytes=os.path.getsize(os.path.join(inbox, n))) for n in sorted(os.listdir(inbox))
                       if os.path.isfile(os.path.join(inbox, n)) and not n.endswith(".part")]
                return self._send(200, json.dumps(out).encode(), "application/json")
            if path == "/get":
                name = q.get("name", "")
                p = os.path.join(serve_dir, name)
                if not SAFE_NAME.match(name) or not os.path.isfile(p):
                    return self._send(404, b"name")
                with open(p, "rb") as fh:
                    fh.seek(int(q.get("offset", 0)))
                    return self._send(200, fh.read(int(q.get("length", 1 << 21))))
            self._send(404, b"path")

        def do_POST(self):
            path, q, ok = self._query()
            if not ok:
                return self._send(403, b"token")
            name = q.get("name", "")
            if path != "/put" or not SAFE_NAME.match(name):
                return self._send(404, b"name")
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            offset = int(q.get("offset", 0))
            part = os.path.join(inbox, name + ".part")
            if offset == 0:
                open(part, "wb").close()
            if os.path.getsize(part) != offset:
                return self._send(409, str(os.path.getsize(part)).encode())
            with open(part, "ab") as fh:
                fh.write(body)
            if q.get("last") == "1":
                digest = sha256(part)
                if q.get("sha256") and q["sha256"] != digest:
                    return self._send(422, digest.encode())
                os.replace(part, os.path.join(inbox, name))
                print("received", name, os.path.getsize(os.path.join(inbox, name)), "bytes", flush=True)
            self._send(200, b"ok")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True, help="folder whose files a notebook may fetch")
    ap.add_argument("--inbox", required=True, help="folder that receives files sent from a notebook")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token-file", default=None, help="write the token here instead of only printing it")
    args = ap.parse_args()
    os.makedirs(args.inbox, exist_ok=True)
    token = secrets.token_urlsafe(18)
    if args.token_file and os.path.exists(args.token_file) and open(args.token_file).read().strip():
        token = open(args.token_file).read().strip()        # keep the token across restarts
    elif args.token_file:
        with open(args.token_file, "w") as fh:
            fh.write(token)
    print(f"serving {args.serve} on http://127.0.0.1:{args.port}  inbox {args.inbox}", flush=True)
    print("token:", token if not args.token_file else f"written to {args.token_file}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.serve, args.inbox, token)).serve_forever()


if __name__ == "__main__":
    main()

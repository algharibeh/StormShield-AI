"""Copy files between a Colab runtime and the computer whose browser shows the notebook.

The Colab runtime cannot reach that computer, and the computer cannot reach the runtime,
but the notebook page runs in a browser on the computer. These two functions use the page
as the link: a script in the cell's output fetches from, or posts to, a server on the
computer's loopback address (scripts/local_link_server.py) and passes the bytes to or from
the runtime in pieces. Every file is checked by SHA-256 on arrival.

    import sys; sys.path.insert(0, "/content/StormShield-AI/scripts")
    import colab_local_link as link
    link.pull("<token>", "/content/inputs")            # computer -> runtime, skips files already there
    link.push("<token>", ["/content/x_core.zip"])      # runtime -> computer (the server's inbox folder)
"""
import base64
import hashlib
import json
import os

CHUNK = 2 * 1024 * 1024


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _js(code):
    from google.colab import output
    return output.eval_js("(async () => {" + code + "})()", timeout_sec=300)


def pull(token, dest, port=8765, only=None):
    base = f"http://127.0.0.1:{port}"
    os.makedirs(dest, exist_ok=True)
    files = json.loads(_js(f"const r = await fetch('{base}/list?token={token}'); if (!r.ok) throw new Error('list ' + r.status); return await r.text();"))
    for f in files:
        name, size = f["name"], f["bytes"]
        if only and name not in only:
            continue
        path = os.path.join(dest, name)
        if os.path.exists(path) and os.path.getsize(path) == size and _sha256(path) == f["sha256"]:
            print(f"have      {name}")
            continue
        with open(path + ".part", "wb") as fh:
            offset = 0
            while offset < size:
                b64 = _js(
                    f"const r = await fetch('{base}/get?token={token}&name=' + encodeURIComponent({json.dumps(name)}) + '&offset={offset}&length={CHUNK}');"
                    "if (!r.ok) throw new Error('get ' + r.status);"
                    "const b = new Uint8Array(await r.arrayBuffer()); let s = '';"
                    "for (let k = 0; k < b.length; k += 0x8000) s += String.fromCharCode.apply(null, b.subarray(k, k + 0x8000));"
                    "return btoa(s);")
                data = base64.b64decode(b64)
                if not data:
                    raise RuntimeError(f"{name}: empty piece at {offset}")
                fh.write(data)
                offset += len(data)
        if _sha256(path + ".part") != f["sha256"]:
            raise RuntimeError(f"{name}: checksum differs after transfer")
        os.replace(path + ".part", path)
        print(f"received  {name}  {size / 1e6:.1f} MB  sha256 ok", flush=True)
    return files


def push(token, paths, port=8765):
    base = f"http://127.0.0.1:{port}"
    for path in paths:
        name, size, digest = os.path.basename(path), os.path.getsize(path), _sha256(path)
        with open(path, "rb") as fh:
            offset = 0
            while True:
                data = fh.read(CHUNK)
                last = offset + len(data) >= size
                url = f"{base}/put?token={token}&name=' + encodeURIComponent({json.dumps(name)}) + '&offset={offset}" + (f"&last=1&sha256={digest}" if last else "")
                status = _js(
                    f"const s = atob('{base64.b64encode(data).decode()}'); const b = new Uint8Array(s.length);"
                    "for (let k = 0; k < s.length; k++) b[k] = s.charCodeAt(k);"
                    f"const r = await fetch('{url}', {{method: 'POST', body: b, headers: {{'content-type': 'application/octet-stream'}}}});"
                    "return r.status;")
                if status != 200:
                    raise RuntimeError(f"{name}: the local server answered {status} at offset {offset}")
                offset += len(data)
                if last:
                    break
        print(f"sent      {name}  {size / 1e6:.1f} MB  sha256 checked by the receiver", flush=True)

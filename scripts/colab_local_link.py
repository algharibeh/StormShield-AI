"""Notebook side of the link between a Colab runtime and the computer that shows the notebook.

The notebook page relays files between the two machines (colab/local_link_relay.js, with
scripts/local_link_server.py on the local computer). On the runtime nothing needs network
access: inputs appear in a folder, and outputs are placed in an outbox folder.

    import colab_local_link as link
    link.wait_for_inputs("/content/inputs")                 # blocks until the relay has delivered and they verify
    link.run_and_bundle(cmd, run_root, "/content/outbox")   # runs cmd; new files of run_root leave as zip bundles
    link.publish(["/content/x_core.zip"], "/content/outbox")
"""
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import zipfile

COMPLETE = "inputs_complete.txt"      # written last into the served folder of the local computer


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def wait_for_inputs(dest, timeout_min=240, poll=10):
    """Wait until the relay has delivered every file of the local folder, then check each by SHA-256."""
    listing = os.path.join(dest, "_from_local.json")
    t0, shown = time.time(), -1
    while True:
        files = json.load(open(listing)) if os.path.exists(listing) else []
        here = [f for f in files if os.path.exists(os.path.join(dest, f["name"]))
                and os.path.getsize(os.path.join(dest, f["name"])) == f["bytes"]]
        if len(here) != shown:
            shown = len(here)
            print(f"inputs received: {len(here)} of {len(files)} listed", flush=True)
        if files and len(here) == len(files) and any(f["name"] == COMPLETE for f in files):
            break
        if time.time() - t0 > timeout_min * 60:
            raise TimeoutError("the inputs did not arrive; is the relay running in this page and the local server up?")
        time.sleep(poll)
    for f in files:
        if _sha256(os.path.join(dest, f["name"])) != f["sha256"]:
            raise RuntimeError(f"{f['name']}: checksum differs after transfer")
    print(f"all {len(files)} input files verified by SHA-256", flush=True)
    return files


def publish(paths, outbox):
    """Place files in the outbox; the relay sends a file once its .sha256 companion exists."""
    os.makedirs(outbox, exist_ok=True)
    for p in paths:
        dst = os.path.join(outbox, os.path.basename(p))
        if os.path.abspath(p) != os.path.abspath(dst):
            shutil.copyfile(p, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        with open(dst + ".sha256", "w") as fh:
            fh.write(_sha256(dst))
        print(f"in the outbox: {os.path.basename(dst)}  {os.path.getsize(dst) / 1e6:.1f} MB", flush=True)


def run_and_bundle(cmd, watch_dir, outbox=None, every=600, remember=None):
    """Run a command and print its output. With an outbox, every new or changed file under
    watch_dir is also put there as numbered zip bundles (relative paths kept), every `every`
    seconds and once more at the end, so the local computer holds the run while it is in progress.
    remember: a file that keeps the list of what has been sent, so that a later call on the same
    runtime does not send unchanged files again."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def reader():
        for line in proc.stdout:
            line = line.rstrip()
            if line and "%|" not in line:
                print(line, flush=True)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    sent, count = {}, [0]
    if remember and os.path.exists(remember):
        sent = {k: tuple(v) for k, v in json.load(open(remember)).items()}

    def sweep():
        new = []
        for base, _, names in os.walk(watch_dir):
            for n in names:
                if ".part" in n:
                    continue
                p = os.path.join(base, n)
                key = (os.path.getsize(p), os.path.getmtime(p))
                if sent.get(p) != key:
                    new.append((p, key))
        if not new:
            return
        os.makedirs(outbox, exist_ok=True)
        bundle = os.path.join(outbox, f"bundle_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{count[0]:03d}.zip")
        with zipfile.ZipFile(bundle + ".tmp", "w", zipfile.ZIP_STORED) as z:
            for p, _ in new:
                z.write(p, os.path.relpath(p, watch_dir))
        os.replace(bundle + ".tmp", bundle)
        publish([bundle], outbox)
        for p, key in new:
            sent[p] = key
        count[0] += 1
        if remember:
            with open(remember + ".part", "w") as fh:
                json.dump(sent, fh)
            os.replace(remember + ".part", remember)

    last = time.time()
    while proc.poll() is None:
        time.sleep(5)
        if outbox and time.time() - last >= every:
            sweep()
            last = time.time()
    th.join(timeout=30)
    if outbox:
        sweep()
    return proc.returncode

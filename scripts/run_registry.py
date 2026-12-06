"""Run registry: one folder and one log row per recorded run.

Every recorded run writes a folder named <date>-step<N>-<slug>-<id> that holds
  manifest.json   what ran: notebook, commit of the scripts, machine (CPU, RAM, GPU model),
                  library versions, inputs and checkpoints with SHA-256, nuScenes blobs,
                  seeds, every setting, and the outputs with their checksums
  log.txt         the full log
  raw/            raw outputs (detections, per-box match tables, bootstrap replicates)
  summary/        the summary tables
  run_log_row.csv the row for RUN_LOG.csv at the repository root

The folder is written where the caller says (Google Drive in Colab, so a disconnected
session loses nothing) and later copied into results/runs/ of this repository. Download
links for licensed data are never written to the manifest: inputs are recorded by file
name, size and checksum.

Use from a notebook or script:
    from run_registry import Run
    run = Run(root, step=1, slug="bootstrap", gap="Gap 3; Gap 4", description="...",
              notebook="colab/step1_bootstrap.ipynb", repo_dir="/content/StormShield-AI",
              settings={...}, seeds={...}, blobs=[1, 2, ...])
    run.add_input("fused_blob05.tar.xz", path)
    run.log("...")
    run.finish()

Append a finished run to the log:
    python scripts/run_registry.py append results/runs/<run_id>
"""
import csv
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid

LOG_COLUMNS = ["run_id", "date_utc", "step", "gap", "description", "notebook", "script_commit",
               "machine", "inputs", "outputs_drive", "outputs_local", "status", "duration_min", "notes"]


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _cmd(args, cwd=None):
    try:
        return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:  # the tool is absent on this machine
        return f"unavailable ({type(exc).__name__})"


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _ram_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1e6, 1)
    except OSError:
        pass
    return None


def _libraries():
    try:
        from importlib import metadata
        return {d.metadata["Name"]: d.version for d in sorted(metadata.distributions(), key=lambda d: str(d.metadata["Name"]).lower())
                if d.metadata["Name"]}
    except Exception as exc:
        return {"error": str(exc)}


def environment():
    gpu = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpu": gpu if gpu and not gpu.startswith("unavailable") else "none",
        "libraries": _libraries(),
    }


def git_state(repo_dir):
    if not repo_dir or not os.path.isdir(os.path.join(repo_dir, ".git")):
        return {"commit": "unknown", "dirty": None}
    return {"commit": _cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir),
            "dirty": bool(_cmd(["git", "status", "--porcelain"], cwd=repo_dir)),
            "remote": _cmd(["git", "config", "--get", "remote.origin.url"], cwd=repo_dir)}


class Run:
    def __init__(self, root, step, slug, gap, description, notebook, repo_dir=None, settings=None,
                 seeds=None, blobs=None, run_id=None):
        now = datetime.datetime.utcnow()
        self.run_id = run_id or f"{now:%Y%m%d}-step{step}-{slug}-{uuid.uuid4().hex[:4]}"
        self.dir = os.path.join(root, self.run_id)
        self.raw = os.path.join(self.dir, "raw")
        self.summary = os.path.join(self.dir, "summary")
        for d in (self.raw, self.summary):
            os.makedirs(d, exist_ok=True)
        self._t0 = time.time()
        path = os.path.join(self.dir, "manifest.json")
        if os.path.exists(path):  # a resumed run keeps its manifest and adds to it
            self.manifest = json.load(open(path))
            self.manifest.setdefault("resumed_utc", []).append(now.isoformat(timespec="seconds"))
        else:
            self.manifest = {
                "run_id": self.run_id, "started_utc": now.isoformat(timespec="seconds"),
                "step": step, "gap": gap, "description": description, "notebook": notebook,
                "scripts": git_state(repo_dir), "environment": environment(),
                "settings": settings or {}, "seeds": seeds or {}, "nuscenes_blobs": blobs or [],
                "inputs": [], "checkpoints": [], "outputs": [], "status": "running",
            }
        self.save()
        self.log(f"run {self.run_id} started; scripts at {self.manifest['scripts'].get('commit')}")

    def save(self):
        tmp = os.path.join(self.dir, "manifest.json.part")
        with open(tmp, "w") as fh:
            json.dump(self.manifest, fh, indent=2)
        os.replace(tmp, os.path.join(self.dir, "manifest.json"))

    def log(self, message):
        line = f"[{datetime.datetime.utcnow():%Y-%m-%d %H:%M:%S}Z] {message}"
        print(line, flush=True)
        with open(os.path.join(self.dir, "log.txt"), "a") as fh:
            fh.write(line + "\n")

    def add_input(self, name, path=None, note=None, kind="inputs"):
        entry = {"name": name}
        if path and os.path.isfile(path):
            entry.update(bytes=os.path.getsize(path), sha256=sha256(path))
        if note:
            entry["note"] = note
        if not any(e.get("name") == name and e.get("sha256") == entry.get("sha256") for e in self.manifest[kind]):
            self.manifest[kind].append(entry)
            self.save()
        return entry

    def add_checkpoint(self, name, path=None, address=None):
        entry = self.add_input(name, path, kind="checkpoints")
        if address:
            entry["address"] = address
            self.save()
        return entry

    def set(self, key, value):
        self.manifest[key] = value
        self.save()

    def finish(self, status="completed", notes="", outputs_drive="", outputs_local=""):
        outputs = []
        for base, _, names in os.walk(self.dir):
            for name in sorted(names):
                if name in ("manifest.json", "manifest.json.part", "run_log_row.csv"):
                    continue
                p = os.path.join(base, name)
                outputs.append({"path": os.path.relpath(p, self.dir).replace(os.sep, "/"),
                                "bytes": os.path.getsize(p), "sha256": sha256(p)})
        minutes = round((time.time() - self._t0) / 60.0, 1)
        self.manifest.update(outputs=outputs, status=status, notes=notes,
                             finished_utc=datetime.datetime.utcnow().isoformat(timespec="seconds"),
                             duration_min=self.manifest.get("duration_min", 0) + minutes)
        self.save()
        env = self.manifest["environment"]
        machine = f"{env['cpu_model']} x{env['cpu_count']}, {env['ram_gb']} GB RAM, GPU {env['gpu']}"
        row = {
            "run_id": self.run_id, "date_utc": self.manifest["started_utc"][:10], "step": self.manifest["step"],
            "gap": self.manifest["gap"], "description": self.manifest["description"],
            "notebook": self.manifest["notebook"], "script_commit": self.manifest["scripts"].get("commit", "")[:12],
            "machine": machine, "inputs": "; ".join(e["name"] for e in self.manifest["inputs"]),
            "outputs_drive": outputs_drive, "outputs_local": outputs_local or f"results/runs/{self.run_id}",
            "status": status, "duration_min": self.manifest["duration_min"], "notes": notes,
        }
        with open(os.path.join(self.dir, "run_log_row.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
            w.writeheader()
            w.writerow(row)
        self.log(f"run {self.run_id} {status} after {minutes} min; {len(outputs)} output files")
        return row


def append_to_log(run_dir, log_csv):
    """Add a finished run's row to RUN_LOG.csv (once)."""
    row = next(csv.DictReader(open(os.path.join(run_dir, "run_log_row.csv"), newline="")))
    rows = list(csv.DictReader(open(log_csv, newline=""))) if os.path.exists(log_csv) else []
    if any(r["run_id"] == row["run_id"] for r in rows):
        print("already in the log:", row["run_id"])
        return
    rows.append(row)
    with open(log_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print("logged", row["run_id"], "->", log_csv)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "append":
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        append_to_log(sys.argv[2], os.path.join(root, "RUN_LOG.csv"))
    else:
        print(__doc__)

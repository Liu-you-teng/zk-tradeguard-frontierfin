"""執行紀錄：環境版本、輸入檔 SHA-256、隨機種子、輸出檔 SHA-256。"""
from __future__ import annotations

import datetime as _dt
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

from . import paths


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def package_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "matplotlib", "requests"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except ImportError:
            out[name] = None
    return out


def git_commit(cwd: Path) -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd,
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except Exception:
        return None


class Manifest:
    def __init__(self, step: str):
        self.step = step
        self.rec = {
            "step": step,
            "started": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "smoke_mode": paths.is_smoke(),
            "env": package_versions(),
            "git_commit": git_commit(paths.EXP3),
            "inputs": {},
            "outputs": {},
            "seeds": {},
            "notes": [],
        }

    def add_input(self, path: Path, label: str | None = None):
        path = Path(path)
        if path.exists():
            self.rec["inputs"][label or str(path)] = {"path": str(path), "sha256": sha256(path)}

    def add_output(self, path: Path, label: str | None = None):
        path = Path(path)
        if path.exists():
            self.rec["outputs"][label or path.name] = {"path": str(path), "sha256": sha256(path)}

    def seed(self, name: str, value: int):
        self.rec["seeds"][name] = int(value)

    def note(self, text: str):
        self.rec["notes"].append(text)

    def save(self) -> Path:
        self.rec["finished"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
        p = paths.out_dir("manifests") / f"manifest_{self.step}.json"
        return paths.write_json(p, self.rec)

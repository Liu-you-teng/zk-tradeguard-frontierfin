"""路徑與安全寫檔。

寫檔只允許落在：
  <EXP3>/data/**          （本模組下載與中間資料）
  <ROOT>/outputs/exp3/**  （本模組結果；--smoke 時為 outputs/exp3/_smoke/**）
其他任何位置一律拒絕，確保不覆蓋 exp1/exp2/exp4/exp5/exp6 既有成果。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

EXP3 = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ZKTG_ROOT", EXP3.parent)).resolve()
CONFIG = EXP3 / "config"
DATA = EXP3 / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

_SMOKE = os.environ.get("EXP3_SMOKE", "0") == "1"


def set_smoke(flag: bool) -> None:
    global _SMOKE
    _SMOKE = bool(flag)
    os.environ["EXP3_SMOKE"] = "1" if flag else "0"


def is_smoke() -> bool:
    return _SMOKE


def out_root() -> Path:
    base = ROOT / "outputs" / "exp3"
    return base / "_smoke" if _SMOKE else base


def data_root() -> Path:
    return DATA / "_smoke" if _SMOKE else DATA


def out_dir(sub: str) -> Path:
    p = out_root() / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _allowed(path: Path) -> bool:
    path = path.resolve()
    for base in (DATA.resolve(), (ROOT / "outputs" / "exp3").resolve()):
        try:
            path.relative_to(base)
            return True
        except ValueError:
            continue
    return False


def guard(path: Path) -> Path:
    path = Path(path)
    if not _allowed(path):
        raise PermissionError(
            f"拒絕寫入 {path}：exp3 只能寫入 {DATA} 或 {ROOT / 'outputs' / 'exp3'}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, obj) -> Path:
    path = guard(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    return path


def write_csv(path: Path, df, **kw) -> Path:
    path = guard(path)
    kw.setdefault("index", False)
    df.to_csv(path, encoding="utf-8-sig", **kw)
    return path


def write_text(path: Path, text: str) -> Path:
    path = guard(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

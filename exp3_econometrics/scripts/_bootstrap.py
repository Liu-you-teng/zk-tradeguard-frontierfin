"""讓 scripts/ 下的腳本能 import exp3 套件，並處理 --smoke 旗標。"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from exp3 import paths  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--smoke", action="store_true",
                    help="以合成測試資料執行（輸出寫入 outputs/exp3/_smoke，不得作為研究結果）")
    return ap


def init(args) -> None:
    paths.set_smoke(bool(getattr(args, "smoke", False)))
    if paths.is_smoke():
        print("[SMOKE] 合成測試資料模式：結果僅供檢查程式流程，不得寫入論文。")


def raw_dir(sub: str) -> Path:
    p = paths.data_root() / "raw" / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def processed_dir() -> Path:
    p = paths.data_root() / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def log(level: str, msg: str) -> None:
    print(f"[{level}] {msg}", flush=True)

#!/usr/bin/env python3
"""V00 以 SHA-256 核對資料檔是否為書面報告所用的版本。

  --stage inputs     核對原始輸入（央行 23 檔與資源清單、財政部出進口 2 檔、掛單簿滑價 2 檔）；缺檔或不符＝FAIL
  --stage processed  核對重建後的中間檔（a02、a03 產出）；不符只列 WARN，最終以 v01 的報告數字比對為準
參考值：<repo>/reference/data_sha256.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import _bootstrap as B
from exp3 import paths


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--stage", choices=["inputs", "processed"], required=True)
    ap.add_argument("--reference", default=None)
    args = ap.parse_args()
    B.init(args)
    ref_path = Path(args.reference) if args.reference else paths.ROOT / "reference" / "data_sha256.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))[args.stage]
    base = paths.EXP3
    bad, ok = [], 0
    for rel, h in sorted(ref.items()):
        p = base / rel
        if not p.exists():
            bad.append(f"{rel}：缺檔")
        elif sha256(p) != h:
            bad.append(f"{rel}：SHA-256 不符")
        else:
            ok += 1
    if args.stage == "inputs":
        for b in bad:
            B.log("FAIL", b)
        B.log("PASS" if not bad else "FAIL", f"原始輸入檔核對：{ok}／{len(ref)} 相符")
        sys.exit(1 if bad else 0)
    for b in bad:
        B.log("WARN", b + "（中間檔格式可能因套件版本而異，請以報告數字比對結果為準）")
    B.log("PASS" if not bad else "WARN", f"中間檔核對：{ok}／{len(ref)} 與 lab-509 原始執行逐位元相同")


if __name__ == "__main__":
    main()

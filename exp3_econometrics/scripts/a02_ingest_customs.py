#!/usr/bin/env python3
"""A02 讀入關務署國別出（進）口統計（手動下載檔），轉為長表。

把檔案放在 data/raw/customs/ 後執行：
  python scripts/a02_ingest_customs.py --unit USD_thousand
檔名含 import 或 進口 者視為進口，其餘視為出口；或以 --flow 強制指定。
建議格式（範本長表）：period,country,value,unit[,flow][,hs]，見 docs/DATA_DOWNLOAD.md。
"""
from __future__ import annotations

import pandas as pd

import _bootstrap as B
from exp3 import paths
from exp3.customs import read_customs
from exp3.manifest import Manifest
from exp3.panel import load_country_map


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--unit", default=None, help="USD / USD_thousand / USD_million（範本有 unit 欄時可省略）")
    ap.add_argument("--flow", default=None, choices=["export", "import"])
    args = ap.parse_args()
    B.init(args)
    rawdir = B.raw_dir("customs")
    files = sorted([p for p in rawdir.iterdir() if p.suffix.lower() in {".csv", ".xlsx", ".xls"}])
    if not files:
        B.log("FAIL", f"{rawdir} 下沒有關務署檔案。請依 docs/DATA_DOWNLOAD.md 下載後放入。")
        raise SystemExit(2)
    cmap = load_country_map()
    man = Manifest("a02_ingest_customs")
    parts, reports = [], []
    for f in files:
        low = f.name.lower()
        is_imp = ("import" in low or "進口" in f.name or low.endswith("im.csv"))  # 財政部統計處 u2010im.csv
        flow = args.flow or ("import" if is_imp else "export")
        df, rep = read_customs(f, cmap, unit=args.unit, default_flow=flow)
        parts.append(df)
        reports.append(rep)
        man.add_input(f)
        B.log("INFO", f"{f.name}: 格式={rep['format']} 國家數={rep['n_countries']} 期間={rep['period_range']}")
        if rep.get("declared_unit"):
            B.log("INFO", f"{f.name}: 檔案標題宣告單位={rep['declared_unit']}（已自動採用／核對）")
        if rep["unmatched_countries"]:
            B.log("WARN", f"{f.name}: 未對應國名（不影響其他國家）：{rep['unmatched_countries'][:15]}")
        if rep["bad_periods"]:
            B.log("INFO", f"{f.name}: 已略過非月資料列（年合計、註腳等）：{rep['bad_periods'][:10]}")
    out = pd.concat(parts, ignore_index=True)
    dup = out.duplicated(["iso3", "period", "flow", "hs"], keep=False)
    if dup.any():
        B.log("WARN", f"{int(dup.sum())} 筆國別×月×流向×HS 重複（不同檔案重疊期間），以加總前先取平均處理")
        out = out.groupby(["iso3", "period", "year", "month", "flow", "hs"], as_index=False)["value_usd_mn"].mean()
    out["period"] = out["period"].astype(str)
    p = paths.write_csv(B.processed_dir() / "customs_long.csv", out)
    paths.write_json(B.processed_dir() / "customs_report.json", reports)
    man.add_output(p)
    man.save()
    B.log("PASS", f"關務署長表 {len(out)} 列 → {p}")


if __name__ == "__main__":
    main()

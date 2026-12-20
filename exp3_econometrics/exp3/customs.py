"""關務署／財政部國別貿易統計讀取。

因關務署查詢系統需手動操作，本模組接受三種格式，皆轉為長表
  iso3, period(M), flow, hs, value_usd_mn
1) 範本長表（建議）：period,country,value,unit[,flow][,hs]
     period 例：2026-10 或 115年10月；unit ∈ {USD, USD_thousand, USD_million}
2) 寬表：第一欄為期間，其餘欄為國名（需另以 --unit 指定單位）
3) 其他：嘗試以欄名辨識（期間／年月、國家／地區、金額／美元），失敗即報錯並列出欄名
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .periods import make_period, parse_number, parse_period

_UNIT = {"usd": 1e-6, "usd_thousand": 1e-3, "usd_million": 1.0, "千美元": 1e-3,
         "美元": 1e-6, "百萬美元": 1.0}
_ENCODINGS = ("utf-8-sig", "utf-8", "cp950", "big5", "big5hkscs")


def _read_any(path: Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str)
    raw = path.read_bytes()
    for enc in _ENCODINGS:
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"無法解碼 {path}")


def build_alias_index(country_map: pd.DataFrame) -> dict:
    idx = {}
    for _, r in country_map.iterrows():
        names = {r["cbc_name"], *str(r["customs_aliases"]).split("|")}
        for n in names:
            n = norm_name(n)
            if n:
                idx[n] = r["iso3"]
    return idx


def norm_name(s: str) -> str:
    s = str(s).strip().replace("（", "(").replace("）", ")").replace(" ", "").replace("　", "")
    s = re.sub(r"\((?:Million|100Million)?USD\)$", "", s)
    # 單位後綴：中國大陸(千元)、美國(千美元)、(US$Thousand)…；不動「庫達(卡達)」這類國名括號
    s = re.sub(r"\((?:[^()]*元|[^()]*US\$?[^()]*|[^()]*Thousand[^()]*)\)$", "", s)
    return s


def _find_header_row(path: Path, alias: dict, max_rows: int = 15) -> int | None:
    """表頭可能不在第一列（例如第一列是標題）：找出含 >=3 個可辨識國名的列。"""
    raw = Path(path).read_bytes()
    for enc in _ENCODINGS:
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        return None
    import csv
    for i, row in enumerate(csv.reader(io.StringIO(txt))):
        if i >= max_rows:
            break
        if sum(norm_name(c) in alias for c in row) >= 3:
            return i
    return None


def _unit_factor(u: str) -> float:
    key = str(u).strip().lower()
    if key not in _UNIT:
        raise ValueError(f"未知單位 {u!r}；請用 USD、USD_thousand 或 USD_million")
    return _UNIT[key]


def read_customs(path: Path, country_map: pd.DataFrame, unit: str | None = None,
                 default_flow: str = "export") -> tuple[pd.DataFrame, dict]:
    df = _read_any(path)
    df.columns = [str(c).strip() for c in df.columns]
    alias = build_alias_index(country_map)
    report = {"file": str(path), "columns": df.columns.tolist(), "format": None,
              "unmatched_countries": [], "bad_periods": []}
    lower = [c.lower() for c in df.columns]

    if {"period", "country", "value"}.issubset(lower):
        report["format"] = "template_long"
        col = {c.lower(): c for c in df.columns}
        recs = []
        for _, r in df.iterrows():
            p = parse_period(r[col["period"]])
            if not p or p["freq"] != "M":
                report["bad_periods"].append(r[col["period"]])
                continue
            iso = alias.get(norm_name(r[col["country"]]))
            if iso is None:
                report["unmatched_countries"].append(r[col["country"]])
                continue
            u = r[col["unit"]] if "unit" in col else unit
            if u is None:
                raise ValueError("範本缺 unit 欄，請以 --unit 指定")
            recs.append({"iso3": iso, "year": p["year"], "month": p["month"],
                         "flow": (r[col["flow"]] if "flow" in col and r[col["flow"]] else default_flow),
                         "hs": (r[col["hs"]] if "hs" in col and r[col["hs"]] else "TOTAL"),
                         "value_usd_mn": parse_number(r[col["value"]]) * _unit_factor(u)})
        out = pd.DataFrame(recs)
    else:
        # 寬表：第一欄期間，其餘欄若能對到國名；表頭不在第一列時自動往下找
        if sum(norm_name(c) in alias for c in df.columns[1:]) < 3:
            hr = _find_header_row(path, alias)
            if hr is not None and Path(path).suffix.lower() == ".csv":
                raw = Path(path).read_bytes()
                for enc in _ENCODINGS:
                    try:
                        txt = raw.decode(enc)
                        break
                    except UnicodeDecodeError:
                        continue
                df = pd.read_csv(io.StringIO(txt), skiprows=hr, header=0, dtype=str, keep_default_na=False,
                                 on_bad_lines="skip", engine="python")
                df.columns = [str(c).strip() for c in df.columns]
                report["header_row"] = hr
        first = df.columns[0]
        country_cols = [c for c in df.columns[1:] if norm_name(c) in alias]
        if len(country_cols) >= 3:
            # 財政部統計處檔案在第一欄標題自帶單位，例如 'Exports to Country (Unit: US$ Thousand)'
            m_unit = re.search(r"Unit\s*:\s*US\$\s*(Thousand|Million)?", str(first), flags=re.I)
            declared = None
            if m_unit:
                declared = {"thousand": "USD_thousand", "million": "USD_million"}.get(
                    (m_unit.group(1) or "").lower(), "USD")
                report["declared_unit"] = declared
            if unit is None:
                if declared is None:
                    raise ValueError("寬表格式需以 --unit 指定單位（USD／USD_thousand／USD_million）")
                unit = declared
            elif declared is not None and declared != unit:
                raise ValueError(f"--unit {unit} 與檔案標題宣告之單位 {declared} 不一致：{first!r}")
            report["format"] = "wide"
            fac = _unit_factor(unit)
            recs = []
            for _, r in df.iterrows():
                p = parse_period(r[first])
                if not p or p["freq"] != "M":
                    if str(r[first]).strip():
                        report["bad_periods"].append(r[first])
                    continue
                for c in country_cols:
                    recs.append({"iso3": alias[norm_name(c)], "year": p["year"], "month": p["month"],
                                 "flow": default_flow, "hs": "TOTAL",
                                 "value_usd_mn": parse_number(r[c]) * fac})
            out = pd.DataFrame(recs)
            report["unmatched_countries"] = [c for c in df.columns[1:] if c not in country_cols]
        else:
            raise ValueError(
                "無法辨識關務署檔案格式。請轉成範本長表 period,country,value,unit[,flow][,hs]。"
                f" 偵測到的欄名：{df.columns.tolist()}")
    if out.empty:
        raise ValueError(f"{path} 解析後無資料；請檢查期間與國名。報告：{report}")
    out["period"] = make_period(out["year"], out["month"])
    out = (out.groupby(["iso3", "period", "year", "month", "flow", "hs"], as_index=False)["value_usd_mn"]
              .sum(min_count=1))
    report["n_rows"] = int(len(out))
    report["unmatched_countries"] = sorted(set(map(str, report["unmatched_countries"])))[:50]
    report["bad_periods"] = sorted(set(map(str, report["bad_periods"])))[:50]
    report["period_range"] = [str(out["period"].min()), str(out["period"].max())]
    report["n_countries"] = int(out["iso3"].nunique())
    return out, report

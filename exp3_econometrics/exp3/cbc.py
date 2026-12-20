"""央行出進口外匯收支統計開放資料：探索、下載、讀取、整理。"""
from __future__ import annotations

import io
import re
import time
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

from . import paths
from .periods import parse_number, parse_period

UA = {"User-Agent": "Mozilla/5.0 (zk-tradeguard exp3 research; contact: team)"}
_RX_CSV = re.compile(r"https?://[^\s\"'<>]*?FTDOpenData\d{3}\.csv", re.I)
_ENCODINGS = ("utf-8-sig", "utf-8", "cp950", "big5", "big5hkscs")


def _get(url: str, timeout: int = 30, retries: int = 3):
    import requests
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"下載失敗 {url}: {last}")


def csv_url(base_url: str, name: str) -> str:
    # 路徑含中文「外匯局」；requests 會自動編碼，但保險起見先做 percent-encoding
    if "外匯局" in base_url:
        base_url = base_url.replace("外匯局", quote("外匯局"))
    return base_url + name


def discover_csv_urls(dataset_id: str) -> list[str]:
    """依序嘗試 data.gov.tw API v2、資料集頁面 HTML，抓出 FTDOpenDataNNN.csv 連結。"""
    found: list[str] = []
    for url in (f"https://data.gov.tw/api/v2/rest/dataset/{dataset_id}",
                f"https://data.gov.tw/dataset/{dataset_id}"):
        try:
            r = _get(url, retries=2)
            found += _RX_CSV.findall(r.text)
        except Exception:  # noqa: BLE001
            continue
        if found:
            break
    # 去重、保序
    seen, out = set(), []
    for u in found:
        key = u.split("/")[-1].lower()
        if key not in seen:
            seen.add(key)
            out.append(u)
    return out


def download(url: str, dest: Path) -> Path:
    r = _get(url)
    dest = paths.guard(dest)
    dest.write_bytes(r.content)
    return dest


def read_cbc_csv(path: Path) -> tuple[pd.DataFrame, str]:
    raw = Path(path).read_bytes()
    err = None
    for enc in _ENCODINGS:
        try:
            txt = raw.decode(enc)
        except UnicodeDecodeError as e:
            err = e
            continue
        df = pd.read_csv(io.StringIO(txt), dtype=str, keep_default_na=False)
        df.columns = [str(c).strip() for c in df.columns]
        return df, enc
    raise UnicodeDecodeError("cbc", b"", 0, 1, f"無法解碼 {path}: {err}")


def clean_series_name(col: str) -> str:
    s = re.sub(r"\((?:Million|100Million)?\s*(?:float)?\s*USD\)|（百萬美元）|\(百萬美元\)", "", col)
    s = re.sub(r"\s+", "", s)
    return s.strip()


def identify_scope(columns: list[str], signatures: dict) -> str | None:
    joined = "|".join(columns)
    for scope, keys in signatures.items():
        if all(k in joined for k in keys):
            return scope
    return None


def tidy(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """寬表 → 長表：series, raw_period, freq, year, month, value。回傳 (長表, 無法解析之期間字串)。"""
    pcol = df.columns[0]
    bad: list[str] = []
    recs = []
    for _, row in df.iterrows():
        p = parse_period(row[pcol])
        if p is None:
            if str(row[pcol]).strip():
                bad.append(str(row[pcol]))
            continue
        for c in df.columns[1:]:
            recs.append({
                "series": clean_series_name(c), "raw_period": row[pcol], "freq": p["freq"],
                "year": p["year"], "month": p["month"], "ytd_marked": p["ytd_marked"],
                "value": parse_number(row[c]),
            })
    out = pd.DataFrame(recs)
    return out, bad


def summarize(long: pd.DataFrame) -> dict:
    if long.empty:
        return {"n_rows": 0}
    m = long[long["freq"] == "M"]
    a = long[long["freq"] == "A"]
    s = {
        "n_series": int(long["series"].nunique()),
        "series": sorted(long["series"].unique().tolist()),
        "n_month_rows": int(len(m)), "n_year_rows": int(len(a)),
    }
    if len(m):
        mm = m.sort_values(["year", "month"])
        s["first_month"] = f"{int(mm.iloc[0]['year'])}-{int(mm.iloc[0]['month']):02d}"
        s["last_month"] = f"{int(mm.iloc[-1]['year'])}-{int(mm.iloc[-1]['month']):02d}"
        s["n_distinct_months"] = int(mm[["year", "month"]].drop_duplicates().shape[0])
        s["years_with_monthly"] = sorted({int(y) for y in mm["year"].unique()})
    if len(a):
        s["first_year"] = int(a["year"].min())
        s["last_year"] = int(a["year"].max())
    s["share_missing_values"] = float(np.isnan(long["value"]).mean())
    return s

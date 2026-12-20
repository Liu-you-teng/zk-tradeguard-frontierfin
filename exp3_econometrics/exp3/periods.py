"""期間欄位解析（民國／西元、年／月、累計）與「當年累計 → 月值」差分。

央行開放資料欄名為「當年累計(民國年月)」，但實際字串格式未能事先取得，
因此解析器同時接受下列寫法，並把無法解析的字串原樣回報，絕不默默丟棄：
  115年10月、115年10月份、115年1-10月、115年1~10月、115/10、115-10、115.10、11510、
  9912（民國 2 位年＋月）、2026-10、2026/10、202610、2026M10、
  115年、115、2026（年資料）
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_FW = str.maketrans("０１２３４５６７８９／－．～（）　", "0123456789/-.~() ")

_PATTERNS = [
    # 西元 年 + (1-)月（財政部統計處 u2010ex.csv 等）
    (re.compile(r"^(19\d{2}|20\d{2})年(?:1[-~])?(\d{1,2})月(?:份)?(?:累計)?$"), "greg_month"),
    (re.compile(r"^(19\d{2}|20\d{2})年(?:累計|全年)?$"), "greg_year"),
    # 民國 年 + (1-)月
    (re.compile(r"^(\d{2,3})年(?:1[-~])?(\d{1,2})月(?:份)?(?:累計)?$"), "roc_month"),
    (re.compile(r"^(\d{2,3})年(?:1[-~])?(\d{1,2})$"), "roc_month"),
    # 西元 年月
    (re.compile(r"^(\d{4})[-/.M](\d{1,2})$"), "greg_month"),
    (re.compile(r"^(19\d{2}|20\d{2})(\d{2})$"), "greg_month"),
    # 民國 年月（分隔）
    (re.compile(r"^(\d{2,3})[-/.](\d{1,2})$"), "roc_month"),
    # 民國 年月（連寫 5 碼）
    (re.compile(r"^(\d{3})(\d{2})$"), "roc_month"),
    # 年
    (re.compile(r"^(\d{2,3})年(?:累計|全年)?$"), "roc_year"),
    (re.compile(r"^(19\d{2}|20\d{2})$"), "greg_year"),
    (re.compile(r"^(\d{2,3})$"), "roc_year"),
    # 民國 2 位年 + 2 位月（4 碼，非 19xx/20xx）
    (re.compile(r"^(\d{2})(\d{2})$"), "roc_month"),
]


def parse_period(raw) -> dict | None:
    """回傳 {'freq': 'M'|'A', 'year': 西元年, 'month': 月或 None, 'ytd_marked': bool}；失敗回傳 None。"""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip().translate(_FW).replace(" ", "")
    if not s:
        return None
    ytd_marked = bool(re.search(r"年1[-~]\d", s)) or s.endswith("累計")
    for rx, kind in _PATTERNS:
        m = rx.match(s)
        if not m:
            continue
        if kind == "roc_month":
            y, mo = int(m.group(1)) + 1911, int(m.group(2))
        elif kind == "greg_month":
            y, mo = int(m.group(1)), int(m.group(2))
        elif kind == "roc_year":
            y, mo = int(m.group(1)) + 1911, None
        else:
            y, mo = int(m.group(1)), None
        if mo is not None and not (1 <= mo <= 12):
            continue
        if not (1980 <= y <= 2100):
            continue
        return {"freq": "M" if mo else "A", "year": y, "month": mo, "ytd_marked": ytd_marked}
    return None


def parse_number(x) -> float:
    """處理千分位、全形、破折號（視為缺值，不視為 0）。"""
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().translate(_FW).replace(",", "").replace(" ", "")
    if s in {"", "-", "--", "—", "－", "…", "...", "x", "X", "NA", "N/A", "nan"}:
        return np.nan
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return -v if neg else v


def classify_cumulative(long: pd.DataFrame, value: str = "value", key: str = "series",
                        tol_share: float = 0.10, header_cumulative_keys=None) -> pd.DataFrame:
    """判斷各序列在年內是否為累計值：年內相鄰月份遞減比例 <= tol_share 視為累計。

    若某序列每年只有一個月份（例如央行國別檔只有每年 12 月累計＋最新月累計），資料本身無法判斷，
    此時以檔案標題為準：header_cumulative_keys 內的序列（標題含「累計」）視為累計。
    """
    hk = set(header_cumulative_keys or [])
    m = long[long["freq"] == "M"].sort_values([key, "year", "month"])
    rows = []
    for k, g in m.groupby(key):
        dec = n = 0
        for _, gy in g.groupby("year"):
            v = gy[value].to_numpy()
            d = np.diff(v)
            d = d[~np.isnan(d)]
            n += d.size
            dec += int((d < -1e-9).sum())
        share = dec / n if n else np.nan
        if n:
            is_cum, basis = bool(share <= tol_share), "data"
        else:
            is_cum, basis = (k in hk), ("header" if k in hk else "undetermined")
        rows.append({key: k, "n_within_year_diffs": n, "share_decreasing": share,
                     "is_cumulative": is_cum, "basis": basis,
                     "max_months_per_year": int(g.groupby("year")["month"].nunique().max())})
    return pd.DataFrame(rows)


def ytd_to_monthly(long: pd.DataFrame, value: str = "value", key: str = "series") -> pd.DataFrame:
    """把年內累計月值差分為當月值。

    規則：1 月的當月值＝1 月累計；m 月＝累計_m − 累計_{m-1}，但若 m-1 月缺漏，m 月標為缺值
    （不把兩個月合併歸到同一月）。負的差分值保留但標記 flag_negative（通常為修正）。
    """
    m = long[long["freq"] == "M"].copy()
    m = m.sort_values([key, "year", "month"])
    out = []
    for (k, y), g in m.groupby([key, "year"], sort=False):
        g = g.set_index("month")[value]
        for mo in range(1, 13):
            if mo not in g.index:
                continue
            cur = g.loc[mo]
            if mo == 1:
                flow, flag = cur, "ok"
            elif (mo - 1) in g.index and not np.isnan(g.loc[mo - 1]):
                flow, flag = cur - g.loc[mo - 1], "ok"
            else:
                flow, flag = np.nan, "prev_month_missing"
            if not np.isnan(flow) and flow < -1e-9:
                flag = "negative_diff"
            out.append({key: k, "year": y, "month": mo, "ytd": cur, "flow": flow, "flag": flag})
    res = pd.DataFrame(out)
    if not res.empty:
        res["period"] = make_period(res["year"], res["month"])
    return res


def make_period(year, month) -> pd.PeriodIndex:
    """與 pandas 2.x／3.x 相容的月期間建構。"""
    return pd.PeriodIndex([f"{int(y):04d}-{int(m):02d}" for y, m in zip(year, month)], freq="M")


def annual_consistency(long: pd.DataFrame, monthly: pd.DataFrame, value: str = "value",
                       key: str = "series", rel_tol: float = 0.005) -> pd.DataFrame:
    """年資料列 vs 12 月累計：檢查兩者是否一致（驗證累計假設）。"""
    a = long[long["freq"] == "A"][[key, "year", value]].rename(columns={value: "annual"})
    dec = monthly[monthly["month"] == 12][[key, "year", "ytd"]].rename(columns={"ytd": "dec_ytd"})
    j = a.merge(dec, on=[key, "year"], how="inner")
    if j.empty:
        return j
    j["rel_diff"] = (j["dec_ytd"] - j["annual"]) / j["annual"].abs()
    j["consistent"] = j["rel_diff"].abs() <= rel_tol
    return j

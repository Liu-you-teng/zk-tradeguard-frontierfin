"""銀行收匯捕捉率面板。

捕捉率_{c,t} = 央行：經國內指定銀行之出口外匯收入（匯款來源國 c）
              ÷ 關務署：出口 FOB（最終目的地國 c）
兩者國別口徑不同（資金來源國 vs 貨物目的地國；三角貿易、香港／新加坡轉開發票、OBU），
因此水準值不具「市占率」意義，只用其「國家內隨時間的變化」做 DID。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import paths
from .customs import build_alias_index, norm_name


def load_country_map() -> pd.DataFrame:
    return pd.read_csv(paths.CONFIG / "country_map.csv", dtype=str)


def cbc_series_to_iso(long: pd.DataFrame, cmap: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    alias = build_alias_index(cmap)
    long = long.copy()
    long["iso3"] = long["series"].map(lambda s: alias.get(norm_name(s)))
    unmatched = sorted(long.loc[long["iso3"].isna(), "series"].unique().tolist())
    return long[long["iso3"].notna()], unmatched


def rolling_sum(df: pd.DataFrame, col: str, k: int, key="iso3", time="period") -> pd.Series:
    """各國依時間的 k 期滾動和；要求 k 期連續且皆非缺值，否則為 NaN。"""
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.sort_values(time).groupby(key):
        t = g[time]
        ords = t.map(lambda p: p.ordinal) if isinstance(t.dtype, pd.PeriodDtype) else t.astype(int)
        v = g[col].to_numpy(dtype=float)
        o = ords.to_numpy()
        for i in range(len(g)):
            if i + 1 < k:
                continue
            win_o = o[i - k + 1: i + 1]
            win_v = v[i - k + 1: i + 1]
            if (win_o[-1] - win_o[0] == k - 1) and not np.isnan(win_v).any():
                out.loc[g.index[i]] = win_v.sum()
    return out


def build_monthly(cbc_flows: pd.DataFrame, customs: pd.DataFrame, flow: str = "export",
                  lags: tuple[int, ...] = (0, 1, 2)) -> pd.DataFrame:
    """cbc_flows: iso3, period, flow_value（當月，百萬美元）；customs: iso3, period, flow, hs, value_usd_mn。"""
    cu = customs[(customs["flow"] == flow) & (customs["hs"] == "TOTAL")][["iso3", "period", "value_usd_mn"]]
    cu = cu.rename(columns={"value_usd_mn": "trade"})
    cb = cbc_flows.rename(columns={"flow_value": "fx"})[["iso3", "period", "fx"]]
    p = cb.merge(cu, on=["iso3", "period"], how="outer").sort_values(["iso3", "period"]).reset_index(drop=True)
    # ICT 占比（若有 HS 84+85）
    hs = customs[(customs["flow"] == flow) & (customs["hs"].isin(["84", "85"]))]
    if not hs.empty:
        ict = hs.groupby(["iso3", "period"], as_index=False)["value_usd_mn"].sum().rename(columns={"value_usd_mn": "ict"})
        p = p.merge(ict, on=["iso3", "period"], how="left")
        p["ict_share"] = p["ict"] / p["trade"]
    p["fx3"] = rolling_sum(p, "fx", 3)
    p["trade3"] = rolling_sum(p, "trade", 3)
    p["capture"] = p["fx"] / p["trade"]
    p["capture3"] = p["fx3"] / p["trade3"]
    with np.errstate(divide="ignore", invalid="ignore"):
        p["y_log_capture3"] = np.log(p["fx3"]) - np.log(p["trade3"])
        p["y_log_capture"] = np.log(p["fx"]) - np.log(p["trade"])
        p["y_log_fx3"] = np.log(p["fx3"])
        p["y_log_trade3"] = np.log(p["trade3"])
        # 付款落後：收匯對應 L 個月前出口
        for L in lags:
            if L == 0:
                continue
            p[f"trade3_lag{L}"] = p.groupby("iso3")["trade3"].shift(L)
            p[f"y_log_capture3_lag{L}"] = np.log(p["fx3"]) - np.log(p[f"trade3_lag{L}"])
    for c in [c for c in p.columns if c.startswith("y_")]:
        p.loc[~np.isfinite(p[c]), c] = np.nan
    return p


def build_annual(cbc_annual: pd.DataFrame, customs: pd.DataFrame, flow: str = "export",
                 months_in_last_year: int | None = None) -> pd.DataFrame:
    """年資料面板。若最新年只有 1..M 月，關務署分母同樣只加總 1..M 月。"""
    cu = customs[(customs["flow"] == flow) & (customs["hs"] == "TOTAL")].copy()
    last_year = int(cbc_annual["year"].max())
    if months_in_last_year:
        cu = cu[~((cu["year"] == last_year) & (cu["month"] > months_in_last_year))]
    ca = cu.groupby(["iso3", "year"], as_index=False).agg(trade=("value_usd_mn", "sum"),
                                                          n_months=("month", "nunique"))
    p = cbc_annual.rename(columns={"value": "fx"})[["iso3", "year", "fx"]].merge(ca, on=["iso3", "year"], how="outer")
    full = p["n_months"] == 12
    if months_in_last_year:
        full = full | ((p["year"] == last_year) & (p["n_months"] == months_in_last_year))
    p.loc[~full, "trade"] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        p["y_log_capture"] = np.log(p["fx"]) - np.log(p["trade"])
        # 分解：捕捉率變動來自分子（收匯）或分母（出口）；與月資料版的 y_log_fx3／y_log_trade3 對應
        p["y_log_fx"] = np.log(p["fx"]).where(p["trade"].notna())
        p["y_log_trade"] = np.log(p["trade"]).where(p["fx"].notna())
    for c in ("y_log_capture", "y_log_fx", "y_log_trade"):
        p.loc[~np.isfinite(p[c]), c] = np.nan
    p["capture"] = p["fx"] / p["trade"]
    return p.sort_values(["iso3", "year"]).reset_index(drop=True)


def merge_units(p: pd.DataFrame, members: list[str], new_iso: str, time="period") -> pd.DataFrame:
    """把數個國家合併為一個單位（例如香港＋中國大陸），分子分母各自加總後重算。"""
    sub = p[p["iso3"].isin(members)]
    num_cols = [c for c in ("fx", "trade", "fx3", "trade3") if c in p.columns]
    agg = sub.groupby(time, as_index=False)[num_cols].sum(min_count=len(members))
    agg["iso3"] = new_iso
    with np.errstate(divide="ignore", invalid="ignore"):
        if "fx3" in agg:
            agg["y_log_capture3"] = np.log(agg["fx3"]) - np.log(agg["trade3"])
            agg["capture3"] = agg["fx3"] / agg["trade3"]
        agg["y_log_capture"] = np.log(agg["fx"]) - np.log(agg["trade"])
        agg["capture"] = agg["fx"] / agg["trade"]
    for c in [c for c in agg.columns if c.startswith("y_")]:
        agg.loc[~np.isfinite(agg[c]), c] = np.nan
    return pd.concat([p[~p["iso3"].isin(members)], agg], ignore_index=True)

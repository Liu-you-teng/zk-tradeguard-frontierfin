#!/usr/bin/env python3
"""A03 建立銀行收匯捕捉率面板（月、年兩種頻率）與付款方式、結售比例序列。

輸入：a01 的 data/raw/cbc/resolved_resources.json、a02 的 data/processed/customs_long.csv
輸出（data/processed/）：
  cbc_country_long.csv     央行國別序列（含原始累計值、差分月值、旗標）
  panel_monthly_export.csv / panel_monthly_import.csv
  panel_annual_export.csv  / panel_annual_import.csv
  paymethod_monthly.csv    付款方式月值與占比（全體，無國別）
  conversion_share.csv     出口收匯當下結售臺幣比例（若有 7233 概況資料）
  data_audit.json          資料結構稽核：頻率、涵蓋期間、累計判斷、年資料一致性
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import cbc, paths
from exp3.manifest import Manifest
from exp3.panel import build_annual, build_monthly, cbc_series_to_iso, load_country_map
from exp3.periods import annual_consistency, classify_cumulative, make_period, ytd_to_monthly

COUNTRY_SCOPES = {"asean", "asia_ex_asean", "americas", "europe", "mideast", "oceania"}


def load_scope(rawdir, resolved, scopes, flow):
    parts = []
    for r in resolved:
        if r["scope"] in scopes and r["flow"] == flow:
            df, _ = cbc.read_cbc_csv(rawdir / r["csv"])
            long, bad = cbc.tidy(df)
            long["source_csv"] = r["csv"]
            long["cum_hint"] = "累計" in str(df.columns[0])
            parts.append(long)
            if bad:
                B.log("WARN", f"{r['csv']} 無法解析期間：{bad[:5]}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def monthly_from_long(long, key="series"):
    """依累計判斷結果，回傳當月值表（含旗標）與判斷表。"""
    if long.empty or (long["freq"] == "M").sum() == 0:
        return pd.DataFrame(), pd.DataFrame()
    hint = set(long.loc[long["cum_hint"], key]) if "cum_hint" in long else set()
    cls = classify_cumulative(long, key=key, header_cumulative_keys=hint)
    cum_keys = set(cls.loc[cls["is_cumulative"], key])
    m = long[long["freq"] == "M"]
    ytd = ytd_to_monthly(m[m[key].isin(cum_keys)], key=key)
    flow_keys = set(m[key]) - cum_keys
    if flow_keys:
        f = m[m[key].isin(flow_keys)][[key, "year", "month", "value"]].rename(columns={"value": "flow"})
        f["ytd"] = np.nan
        f["flag"] = "already_monthly"
        f["period"] = make_period(f["year"], f["month"])
        ytd = pd.concat([ytd, f], ignore_index=True)
    return ytd, cls


def annual_from_long(long, monthly, key="iso3"):
    """年值：優先用年資料列；無年資料列之年份以 12 月累計補；最新年若僅部分月份則以最後一月累計（標記 partial）。"""
    a = long[long["freq"] == "A"][[key, "year", "value"]].copy()
    a["months"] = 12
    a["origin"] = "annual_row"
    rows = [a]
    if not monthly.empty and "ytd" in monthly:
        mm = monthly.dropna(subset=["ytd"]).sort_values([key, "year", "month"])
        last = mm.groupby([key, "year"]).tail(1)[[key, "year", "month", "ytd"]]
        last = last.rename(columns={"ytd": "value", "month": "months"})
        last["origin"] = np.where(last["months"] == 12, "dec_ytd", "partial_ytd")
        have = set(zip(a[key], a["year"]))
        last = last[[(k, y) not in have for k, y in zip(last[key], last["year"])]]
        rows.append(last)
    return pd.concat(rows, ignore_index=True)


def direction_check(ann_by_flow, customs, scope_of_csv):
    """以財政部國別進出口核對央行檔案的收入／支出方向（資料導向，不靠檔名猜測）。

    對同一資料集（同一地區）的兩個檔案，比較「現行標示」與「互換標示」何者與財政部資料較吻合：
    吻合度 = corr(log 央行收入檔, log 出口) + corr(log 央行支出檔, log 進口)，跨國家 × 完整年份計算。
    台灣對各國的出口與進口結構差異很大（例如對沙烏地、卡達以進口為主，對香港以出口為主），
    方向標錯時，互換標示的吻合度會明顯較高。單一檔案的相關只列為資訊（國家太少時不穩定）。
    """
    cu = customs[customs["hs"] == "TOTAL"]
    full = cu.groupby(["iso3", "year", "flow"])["month"].nunique().reset_index(name="nm")
    tot = cu.groupby(["iso3", "year", "flow"], as_index=False)["value_usd_mn"].sum().merge(full)
    tot = tot[tot["nm"] == 12].pivot_table(index=["iso3", "year"], columns="flow", values="value_usd_mn").reset_index()
    per = {}
    for flow, ann in ann_by_flow.items():
        other = "import" if flow == "export" else "export"
        a = ann[ann["months"] == 12].merge(tot, on=["iso3", "year"], how="inner")
        for csv, g in a.groupby("source_csv"):
            g = g[(g["value"] > 0) & (g[flow] > 0) & (g[other] > 0)]
            if len(g) < 8 or g["iso3"].nunique() < 2:
                continue
            lv = np.log(g["value"])
            per[csv] = {"csv": csv, "scope": scope_of_csv.get(csv), "labelled_flow": flow, "n": int(len(g)),
                        "countries": sorted(g["iso3"].unique()),
                        "corr_same": round(float(np.corrcoef(lv, np.log(g[flow]))[0, 1]), 4),
                        "corr_other": round(float(np.corrcoef(lv, np.log(g[other]))[0, 1]), 4),
                        "median_ratio_same": round(float((g["value"] / g[flow]).median()), 4)}
    rows = []
    scopes = sorted({v["scope"] for v in per.values()}, key=str)
    for sc in scopes:
        fs = [v for v in per.values() if v["scope"] == sc]
        ex = [v for v in fs if v["labelled_flow"] == "export"]
        im = [v for v in fs if v["labelled_flow"] == "import"]
        if len(ex) == 1 and len(im) == 1:
            e, i = ex[0], im[0]
            fit_now = e["corr_same"] + i["corr_same"]
            fit_swap = e["corr_other"] + i["corr_other"]
            ok = fit_now >= fit_swap - 0.02
            B.log("INFO" if ok else "WARN",
                  f"方向核對 {sc}：{e['csv']}（標為出口收入）與財政部出口相關 {e['corr_same']:.3f}、"
                  f"{i['csv']}（標為進口支出）與財政部進口相關 {i['corr_same']:.3f}；"
                  f"現行標示吻合度 {fit_now:.3f} vs 互換 {fit_swap:.3f}"
                  + ("" if ok else "　→ 方向可能相反，請勿繼續，把此訊息與 discovery_report.csv 傳給負責人"))
            rows.append({"scope": sc, "export_csv": e["csv"], "import_csv": i["csv"], "fit_current": round(fit_now, 4),
                         "fit_swapped": round(fit_swap, 4), "consistent": bool(ok), "files": [e, i]})
        else:
            B.log("INFO", f"方向核對 {sc}：無成對檔案，只列單檔相關供參考 {[(v['csv'], v['corr_same'], v['corr_other']) for v in fs]}")
            rows.append({"scope": sc, "consistent": None, "files": fs})
    return rows


def main():
    ap = B.parser(__doc__)
    args = ap.parse_args()
    B.init(args)
    rawdir = B.raw_dir("cbc")
    proc = B.processed_dir()
    man = Manifest("a03_build_panel")
    resolved = paths.load_json(rawdir / "resolved_resources.json")
    cmap = load_country_map()
    crit = paths.load_json(paths.CONFIG / "gonogo_criteria.json")
    start = pd.Period(crit["sample_start"], freq="M")
    audit = {"sample_start": str(start)}

    cust_path = proc / "customs_long.csv"
    if not cust_path.exists():
        B.log("FAIL", "缺 data/processed/customs_long.csv，請先執行 a02_ingest_customs.py")
        raise SystemExit(2)
    customs = pd.read_csv(cust_path, dtype={"hs": str})
    customs["period"] = pd.PeriodIndex(customs["period"], freq="M")
    man.add_input(cust_path)

    all_long = []
    ann_by_flow = {}
    for flow in ("export", "import"):
        long = load_scope(rawdir, resolved, COUNTRY_SCOPES, flow)
        if long.empty:
            B.log("WARN", f"無央行國別 {flow} 檔")
            continue
        long, unmatched = cbc_series_to_iso(long, cmap)
        if unmatched:
            B.log("WARN", f"央行 {flow} 欄名未對應國家：{unmatched}")
        monthly, cls = monthly_from_long(long, key="iso3")
        audit[f"{flow}_cumulative_classification"] = cls.to_dict(orient="records") if not cls.empty else []
        if not monthly.empty:
            cons = annual_consistency(long, monthly, key="iso3")
            audit[f"{flow}_annual_vs_dec_ytd"] = {
                "n_checked": int(len(cons)),
                "share_consistent": float(cons["consistent"].mean()) if len(cons) else None,
            }
            m_after = monthly[monthly["period"] >= start]
            cov = m_after.dropna(subset=["flow"]).groupby("iso3")["period"].nunique()
            audit[f"{flow}_monthly_coverage"] = {
                "n_countries": int(cov.size), "months_per_country": cov.to_dict(),
                "first": str(monthly["period"].min()), "last": str(monthly["period"].max()),
                "years_with_monthly": sorted({int(y) for y in monthly["year"].unique()}),
                "flags": monthly["flag"].value_counts().to_dict(),
            }
            mo = monthly[["iso3", "period", "flow"]].rename(columns={"flow": "flow_value"})
            panel_m = build_monthly(mo, customs, flow=flow)
            panel_m["period"] = panel_m["period"].astype(str)
            p = paths.write_csv(proc / f"panel_monthly_{flow}.csv", panel_m)
            man.add_output(p)
            B.log("INFO", f"月面板（{flow}）{panel_m['iso3'].nunique()} 國，{len(panel_m)} 列")
        if not cls.empty:
            single = cls[cls["max_months_per_year"] <= 1]
            if len(single) == len(cls):
                B.log("INFO", f"央行國別 {flow} 檔每年只有 1 個月份（每年 12 月累計＋最新月累計）："
                              "等同年資料，無法拆成月值；Go/No-Go 的 G1 會改用年面板")
            undet = cls.loc[cls["basis"] == "undetermined", "iso3"].tolist()
            if undet:
                B.log("WARN", f"{flow} 無法判斷是否為累計值（標題也未寫累計）：{undet}")
        ann = annual_from_long(long, monthly, key="iso3")
        if ann.empty:
            B.log("FAIL", f"央行國別 {flow} 檔無法產生任何年值，請把 data/raw/cbc/ 的檔案傳給負責人核對格式")
            raise SystemExit(2)
        ann_by_flow[flow] = ann.merge(long[["iso3", "source_csv"]].drop_duplicates("iso3"), on="iso3", how="left")
        last_year = int(ann["year"].max()) if len(ann) else None
        partial = ann[(ann["year"] == last_year) & (ann["origin"] == "partial_ytd")]
        mlast = int(partial["months"].mode().iloc[0]) if len(partial) else None
        panel_a = build_annual(ann.rename(columns={}), customs, flow=flow, months_in_last_year=mlast)
        p = paths.write_csv(proc / f"panel_annual_{flow}.csv", panel_a)
        man.add_output(p)
        audit[f"{flow}_annual"] = {"years": [int(ann["year"].min()), last_year] if len(ann) else None,
                                   "last_year_months": mlast, "origins": ann["origin"].value_counts().to_dict()}
        B.log("INFO", f"年面板（{flow}）{panel_a['iso3'].nunique()} 國，{panel_a['year'].min()}–{panel_a['year'].max()}"
                      + (f"（{last_year} 年僅 1–{mlast} 月）" if mlast else ""))
        if not monthly.empty:
            monthly = monthly.assign(flow_dir=flow)
            all_long.append(monthly)

    audit["direction_check"] = direction_check(ann_by_flow, customs, {r["csv"]: r["scope"] for r in resolved})
    if all_long:
        cl = pd.concat(all_long, ignore_index=True)
        cl["period"] = cl["period"].astype(str)
        man.add_output(paths.write_csv(proc / "cbc_country_long.csv", cl))

    # 付款方式（全體）
    pm = load_scope(rawdir, resolved, {"paymethod"}, "export")
    if not pm.empty:
        pm_m, _ = monthly_from_long(pm, key="series")
        if not pm_m.empty:
            wide = pm_m.pivot_table(index="period", columns="series", values="flow", aggfunc="sum")
            tot = wide.sum(axis=1, min_count=1)
            for c in list(wide.columns):
                wide[f"share_{c}"] = wide[c] / tot
            wide = wide.reset_index()
            wide["period"] = wide["period"].astype(str)
            man.add_output(paths.write_csv(proc / "paymethod_monthly.csv", wide))
            audit["paymethod"] = {"series": [c for c in wide.columns if not str(c).startswith("share_") and c != "period"],
                                  "first": wide["period"].min(), "last": wide["period"].max()}
    # 結售比例（7233 概況；若有）
    ov = load_scope(rawdir, resolved, {"overview"}, "export")
    if not ov.empty:
        ov_m, _ = monthly_from_long(ov, key="series")
        if not ov_m.empty:
            w = ov_m.pivot_table(index="period", columns="series", values="flow", aggfunc="sum")
            tot = [c for c in w.columns if "總額" in c]
            sold = [c for c in w.columns if c.startswith("結售")]
            if tot and sold:
                w["conv_share"] = w[sold[0]] / w[tot[0]]
            w = w.reset_index()
            w["period"] = w["period"].astype(str)
            man.add_output(paths.write_csv(proc / "conversion_share.csv", w))

    paths.write_json(proc / "data_audit.json", audit)
    man.save()
    B.log("PASS", f"面板與稽核完成：{proc / 'data_audit.json'}")


if __name__ == "__main__":
    main()

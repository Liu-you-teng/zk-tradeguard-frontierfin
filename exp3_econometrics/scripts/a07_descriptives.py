#!/usr/bin/env python3
"""A07 敘述統計與背景數字（書面報告第 1 章、第 4 章、第 5.1 節、第 5.5 節所引用之非迴歸數字）。

輸入：data/processed/panel_annual_export.csv、paymethod_monthly.csv、conversion_share.csv、customs_long.csv、
      data_audit.json、slippage_samples.csv、slippage_by_amount.csv；data/raw/customs/u2010ex.csv（全體出口總計）。
輸出：outputs/exp3/descriptives/descriptives.json、table_4_3.csv、capture_by_country.csv
內容：
  - 表 4-3（主規格樣本 33 國 × 2018–2026 年）
  - 2018–2025 年各國平均捕捉率（最低、最高）
  - 處理國／對照國加總捕捉率（2022、2026）
  - 2022→2025 年出口與收匯成長（歐盟 8 國、美國、其他對照國）及等權 Δln 捕捉率分解
  - 出口收匯中匯款占比、結售比例（2012、2026 年 1–10 月）
  - 2025 年全體出口、36 國占比、36 國出口外匯收入
  - 進口側方向檢查之相關係數（中東）
  - 兆豐顯性費用交叉點（匯率 29–32，含／不含 2 USDT）
  - 由逐筆滑價樣本重算之摘要表（與 a06 輸出比對）、F3 區間、MAX 半價差中位數
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import costmodel as cm
from exp3 import paths
from exp3.analysis import design, load_panel
from exp3.customs import _read_any
from exp3.manifest import Manifest

EU8 = ["BEL", "DEU", "ESP", "FRA", "ITA", "LUX", "NLD", "SWE"]


def r(x, k=None):
    """保留完整精度（k 參數保留相容，不再截位）；驗證程式依論文顯示位數四捨五入比對。"""
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 10)


def main():
    ap = B.parser(__doc__)
    args = ap.parse_args()
    B.init(args)
    proc = B.processed_dir()
    od = paths.out_dir("descriptives")
    man = Manifest("a07_descriptives")
    out = {}

    # ---------- 主規格樣本 ----------
    crit = paths.load_json(paths.CONFIG / "gonogo_criteria.json")
    start = pd.Period(crit["sample_start"], freq="M").year
    pfile = proc / "panel_annual_export.csv"
    man.add_input(pfile)
    panel = load_panel(pfile, "A")
    d = design(panel, "main", "A", start).dropna(subset=["y_log_capture"]).copy()
    d["group"] = np.where(d["E"].notna(), "treated", "control")
    d["capture"] = d["fx"] / d["trade"]
    rows = []
    for g, s in [("all", d), ("treated", d[d.group == "treated"]), ("control", d[d.group == "control"])]:
        rows.append({"group": g, "n_obs": len(s), "n_countries": s["iso3"].nunique(),
                     "R_mean": s["fx"].mean(), "R_median": s["fx"].median(),
                     "X_mean": s["trade"].mean(), "X_median": s["trade"].median(),
                     "capture_median": s["capture"].median(),
                     "lncap_mean": s["y_log_capture"].mean(), "lncap_sd": s["y_log_capture"].std(ddof=1)})
    t43 = pd.DataFrame(rows)
    man.add_output(paths.write_csv(od / "table_4_3.csv", t43))
    out["table_4_3"] = {row["group"]: {k: r(v) for k, v in row.items() if k != "group"} for row in rows}
    out["sample"] = {"years": [int(d["t"].min()), int(d["t"].max())], "n_obs": int(len(d)),
                     "n_countries": int(d["iso3"].nunique()),
                     "n_treated": int(d.loc[d.group == "treated", "iso3"].nunique()),
                     "treated": sorted(d.loc[d.group == "treated", "iso3"].unique().tolist())}

    # ---------- 各國平均捕捉率（36 國，2018–2025） ----------
    pa = panel[(panel["year"] >= start) & (panel["year"] <= 2025)].copy()
    pa["capture"] = pa["fx"] / pa["trade"]
    cbc = pa.groupby("iso3")["capture"].mean().sort_values()
    man.add_output(paths.write_csv(od / "capture_by_country.csv", cbc.reset_index()))
    out["capture_mean_2018_2025"] = {"lowest": {k: r(v, 4) for k, v in cbc.head(3).items()},
                                     "highest": {k: r(v, 4) for k, v in cbc.tail(3)[::-1].items()}}

    # ---------- 加總捕捉率與成長分解 ----------
    agg = d.groupby(["group", "t"])[["fx", "trade"]].sum()
    agg["capture"] = agg["fx"] / agg["trade"]
    out["aggregate_capture"] = {g: {str(y): r(agg.loc[(g, y), "capture"], 4) for y in (2022, 2026)}
                                for g in ("treated", "control")}
    lev = panel[panel["year"].isin([2022, 2025])].copy()
    ctrl = sorted(d.loc[d.group == "control", "iso3"].unique())
    groups = {"EU8": EU8, "USA": ["USA"], "other_controls": [c for c in ctrl if c != "USA"]}
    growth = {}
    for name, members in groups.items():
        s = lev[lev["iso3"].isin(members)].groupby("year")[["fx", "trade"]].sum()
        growth[name] = {"exports_pct": r((s.loc[2025, "trade"] / s.loc[2022, "trade"] - 1) * 100, 3),
                        "receipts_pct": r((s.loc[2025, "fx"] / s.loc[2022, "fx"] - 1) * 100, 3)}
    out["growth_2022_2025"] = growth
    w = d[d["t"].isin([2022, 2025])].pivot_table(index=["iso3", "group"], columns="t",
                                                 values=["y_log_capture", "y_log_fx", "y_log_trade"]).dropna()
    dl = pd.DataFrame({k: w[(k, 2025)] - w[(k, 2022)] for k in ["y_log_capture", "y_log_fx", "y_log_trade"]}).reset_index()
    m = dl.groupby("group")[["y_log_capture", "y_log_fx", "y_log_trade"]].mean()
    gap = m.loc["treated", "y_log_capture"] - m.loc["control", "y_log_capture"]
    gap_fx = m.loc["treated", "y_log_fx"] - m.loc["control", "y_log_fx"]
    gap_tr = -(m.loc["treated", "y_log_trade"] - m.loc["control", "y_log_trade"])
    out["equal_weight_dlncap_2022_2025"] = {"treated": r(m.loc["treated", "y_log_capture"], 4),
                                            "control": r(m.loc["control", "y_log_capture"], 4),
                                            "gap": r(gap, 4), "share_from_exports": r(gap_tr / gap, 4),
                                            "share_from_receipts": r(gap_fx / gap, 4)}

    # ---------- 付款方式與結售比例 ----------
    pm = pd.read_csv(proc / "paymethod_monthly.csv")
    man.add_input(proc / "paymethod_monthly.csv")
    pm["year"] = pm["period"].str[:4].astype(int)
    cols = ["匯款", "即期信用狀", "託收", "遠期信用狀"]
    py = pm.groupby("year")[cols].sum()
    cs = pd.read_csv(proc / "conversion_share.csv")
    man.add_input(proc / "conversion_share.csv")
    cs["year"] = cs["period"].str[:4].astype(int)
    cy = cs.groupby("year")[["結售", "總額"]].sum()
    last = cs["period"].max()
    out["paymethod"] = {"remittance_share": {str(y): r(py.loc[y, "匯款"] / py.loc[y].sum(), 4) for y in (2012, 2026)},
                        "conversion_share": {str(y): r(cy.loc[y, "結售"] / cy.loc[y, "總額"], 4) for y in (2012, 2026)},
                        "last_period": last}

    # ---------- 第 1 章背景數字 ----------
    raw_ex = paths.data_root() / "raw" / "customs" / "u2010ex.csv"
    man.add_input(raw_ex)
    w2 = _read_any(raw_ex)
    tcol = [c for c in w2.columns if str(c).strip().startswith("總計")][0]
    pcol = w2.columns[0]
    per = w2[pcol].astype(str).str.strip()
    yr = per.str.extract(r"^(\d{4})")[0]
    mo = per.str.extract(r"^\d{4}\s*年\s*(\d{1,2})\s*月$")[0]
    vals = pd.to_numeric(w2[tcol].astype(str).str.replace(",", ""), errors="coerce")
    tot2025 = vals[(yr == "2025") & mo.notna()].sum() / 1e3   # 千美元 → 百萬美元
    cl = pd.read_csv(proc / "customs_long.csv")
    man.add_input(proc / "customs_long.csv")
    s36 = cl[(cl["flow"] == "export") & (cl["year"] == 2025)]["value_usd_mn"].sum()
    fx36 = panel.loc[panel["year"] == 2025, "fx"].sum()
    out["intro_2025"] = {"total_exports_usd_100m": r(tot2025 / 100, 1), "n_months_total": int(((yr == "2025") & mo.notna()).sum()),
                         "share_36": r(s36 / tot2025 * 100, 2), "cbc_receipts_36_usd_100m": r(fx36 / 100, 1)}

    # ---------- 進口側方向檢查 ----------
    audit = paths.load_json(proc / "data_audit.json")
    man.add_input(proc / "data_audit.json")
    corr = {}
    for blk in audit.get("direction_check", []):
        for f in blk["files"]:
            corr[f"{blk['scope']}_{f['labelled_flow']}"] = f["corr_same"]
    out["direction_corr_same"] = corr

    # ---------- 兆豐顯性費用交叉點 ----------
    out["mega_crossover"] = {f"e{e}_{'with' if fx else 'without'}_2usdt": r(cm.mega_crossover(e, fx), 2)
                             for e in (29, 30, 31, 32) for fx in (True, False)}

    # ---------- 通道固定費與兆豐比例費率的等值金額（3.1 節） ----------
    cfg = paths.load_json(paths.CONFIG / "cost_params.json")
    e = cfg["exchange_rate"]["value"]
    g = cfg["params"]["gw_fee_twd"]["mid"]
    out["fee_equivalence_usd"] = r((g / e - 2.0) / 0.002)      # 2 USDT + 0.2% = g/e 之金額

    # ---------- 大洋洲收支方向核對（第 4 章）：進口大於出口的年數 vs 第 012 檔大於第 011 檔的年數 ----------
    ifile = proc / "panel_annual_import.csv"
    if ifile.exists():
        man.add_input(ifile)
        pim = load_panel(ifile, "A")
        oc = {}
        for iso in ("AUS", "NZL"):
            ex_ = panel[(panel["iso3"] == iso) & panel["year"].between(start, 2025)].set_index("year")
            im_ = pim[(pim["iso3"] == iso) & pim["year"].between(start, 2025)].set_index("year")
            j = ex_[["fx", "trade"]].join(im_[["fx", "trade"]], lsuffix="_ex", rsuffix="_im", how="inner")
            oc[iso] = {"n_years": int(len(j)), "imports_gt_exports": int((j["trade_im"] > j["trade_ex"]).sum()),
                       "file012_gt_file011": int((j["fx_im"] > j["fx_ex"]).sum())}
        out["oceania_direction_check"] = oc

    # ---------- 滑價：由逐筆樣本重算 ----------
    sfile, bfile = proc / "slippage_samples.csv", proc / "slippage_by_amount.csv"
    if sfile.exists() and bfile.exists():
        man.add_input(sfile)
        man.add_input(bfile)
        smp = pd.read_csv(sfile)
        rec = smp.groupby(["exchange", "usd"])["slippage"].describe(percentiles=[0.05, 0.5, 0.95]).reset_index()
        pub = pd.read_csv(bfile)
        mg = rec.merge(pub, on=["exchange", "usd"], suffixes=("_re", "_pub"))
        diffs = [float(np.nanmax(np.abs(mg[f"{q}_re"] - mg[f"{q}_pub"]))) if mg[f"{q}_re"].notna().any() else 0.0
                 for q in ("5%", "50%", "95%")]
        bnd = pub.groupby("usd").agg(lo=("5%", "min"), hi=("95%", "max"))
        out["slippage"] = {"n_timestamps": int(smp["timestamp"].nunique()),
                           "first": str(smp["timestamp"].min()), "last": str(smp["timestamp"].max()),
                           "max_abs_diff_recomputed_vs_published": r(max(diffs), 12),
                           "max_half_spread_median_bp": r(smp.loc[smp.exchange == "MAX", "half_spread_book"].median() * 1e4, 4),
                           "max_95pct_overall_pct": r(pub["95%"].max() * 100, 4),
                           "max_median_le_20k_pct": r(pub.loc[pub.usd <= 20000, "50%"].max() * 100, 4),
                           "f3_interval_pct": {str(int(k)): [r(v.lo * 100, 4), r(v.hi * 100, 4)] for k, v in bnd.iterrows()},
                           "table_4_4": {f"{row.exchange}_{int(row.usd)}": [r(row['50%'] * 1e4, 4), r(row['5%'] * 1e4, 4),
                                                                            r(row['95%'] * 1e4, 4), r(row.share_depth_exhausted * 100, 2)]
                                         for _, row in pub.iterrows()}}
    jp = od / "descriptives.json"
    paths.write_json(jp, out)
    man.add_output(jp)
    man.save()
    B.log("PASS", f"敘述統計完成：{od}")


if __name__ == "__main__":
    main()

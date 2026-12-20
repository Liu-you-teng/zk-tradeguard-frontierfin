#!/usr/bin/env python3
"""A04 Go/No-Go 診斷（依 config/gonogo_criteria.json 事前登錄之門檻，自動判定）。

輸出：outputs/exp3/gonogo/gonogo.json、gonogo_report.md
決策：GO／GO_WITH_CAVEATS／NO_GO（定義見 config）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import paths
from exp3.analysis import DEFAULTS, design, load_panel, run_spec, treated_summary
from exp3.eventstudy import ri_sa_pretrend
from exp3.manifest import Manifest

Y_M, Y_A = "y_log_capture3", "y_log_capture"


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--B", type=int, default=1999, help="WCR 重抽次數（診斷用）")
    ap.add_argument("--n-ri", type=int, default=199)
    args = ap.parse_args()
    B.init(args)
    crit = paths.load_json(paths.CONFIG / "gonogo_criteria.json")
    C = crit["criteria"]
    proc = B.processed_dir()
    man = Manifest("a04_gonogo")
    start_m = pd.Period(crit["sample_start"], freq="M")
    out = {"criteria_file": "config/gonogo_criteria.json", "results": {}}
    R = out["results"]

    pm_path, pa_path = proc / "panel_monthly_export.csv", proc / "panel_annual_export.csv"
    have_m = pm_path.exists()
    # ---------- G1 頻率 ----------
    if have_m:
        pm = load_panel(pm_path, "M")
        man.add_input(pm_path)
        sub = pm[pm["period"] >= start_m]
        months = sub.dropna(subset=["fx"]).groupby("iso3")["period"].nunique()
        share = float((months >= C["G1_frequency"]["min_months"]).mean()) if len(months) else 0.0
        R["G1_frequency"] = {"pass": share >= C["G1_frequency"]["min_share_countries"],
                             "share_countries_ge_min_months": share, "n_countries": int(len(months)),
                             "median_months": float(months.median()) if len(months) else 0}
        if not len(months):
            R["G1_frequency"]["reason"] = "央行國別檔每年只有 12 月累計（或只有年資料），無法拆成月值"
    else:
        R["G1_frequency"] = {"pass": False, "reason": "無月面板（央行國別檔可能只有年資料＋當年累月）"}
    freq = "M" if R["G1_frequency"]["pass"] else "A"
    out["frequency_used"] = freq
    if freq == "M":
        panel, y, start = pm, Y_M, start_m
    else:
        panel = load_panel(pa_path, "A")
        man.add_input(pa_path)
        y, start = Y_A, start_m.year
    time = DEFAULTS[freq]["time"]
    sub = panel[panel[time] >= start]
    # ---------- G2 涵蓋 ----------
    span = sub[time].nunique()
    miss = sub.groupby("iso3")[y].apply(lambda s: 1 - s.notna().sum() / span)
    ok = miss[miss <= C["G2_coverage"]["max_missing_share"]]
    R["G2_coverage"] = {"pass": len(ok) >= C["G2_coverage"]["min_countries"], "n_countries_ok": int(len(ok)),
                        "countries_failing": miss[miss > C["G2_coverage"]["max_missing_share"]].round(3).to_dict()}
    # ---------- G3 處理世代 ----------
    d = design(panel, "main", freq, start)
    ts = treated_summary(d.dropna(subset=[y]), freq)
    min_post = C["G3_treated"]["min_post_periods_monthly" if freq == "M" else "min_post_periods_annual"]
    good = [c for c in ts["cohorts"] if c["n_post_periods"] >= min_post]
    R["G3_treated"] = {"pass": len(good) >= C["G3_treated"]["min_cohorts"], "cohorts": ts["cohorts"],
                       "n_cohorts_ok": len(good), "n_never_treated_units": ts["n_never_treated_units"]}
    # ---------- G4 雜訊 ----------
    sd = sub.sort_values(time).groupby("iso3")[y].apply(lambda s: s.diff().std())
    cap_col = "capture3" if freq == "M" else "capture"
    med_cap = float(sub[cap_col].median())
    lo, hi = C["G4_noise"]["capture_ratio_plausible"]
    R["G4_noise"] = {"pass": bool(sd.median() <= C["G4_noise"]["max_median_sd_dlog"] and lo <= med_cap <= hi),
                     "median_sd_dlog": float(sd.median()), "median_capture_ratio": med_cap,
                     "sd_by_country": sd.round(3).to_dict()}
    # ---------- G5、G6 需估計 ----------
    if R["G3_treated"]["n_cohorts_ok"] >= 1:
        res = run_spec(panel, "main", y, freq, B=args.B, n_ri=args.n_ri, start=start)
        cfg = DEFAULTS[freq]
        dd = design(panel, "main", freq, start).dropna(subset=[y])
        ri_pre = ri_sa_pretrend(dd, y, n_perm=args.n_ri, bin_width=cfg["bin_width"], bmin=cfg["bmin"],
                                bmax=cfg["bmax"])
        p_wcr = res.get("sun_abraham", {}).get("pretrend", {}).get("wcr_p_wcr", np.nan)
        sens = res.get("sun_abraham", {}).get("rm_sensitivity", {})
        R["G5_pretrend"] = {"pass": bool(p_wcr >= C["G5_pretrend"]["min_p"]),
                            "p_wcr": p_wcr, "p_ri_info_only": ri_pre["p_ri"],
                            "breakdown_Mbar_info": sens.get("breakdown_Mbar"),
                            "n_restrictions": res.get("sun_abraham", {}).get("pretrend", {}).get("n_restrictions")}
        mde = res.get("ri_sa_att", {}).get("mde80_two_sided_5pct", np.nan)
        R["G6_power"] = {"pass": bool(mde <= C["G6_power"]["max_mde_log_points"]), "mde_log_points": mde,
                         "att_post": res.get("sun_abraham", {}).get("att_post")}
        out["main_estimates_preview"] = {k: res.get(k) for k in ("static_twfe", "ri_static", "ri_sa_att")}
    else:
        R["G5_pretrend"] = {"pass": False, "reason": "無可估世代"}
        R["G6_power"] = {"pass": False, "reason": "無可估世代"}
    g14 = all(R[k]["pass"] for k in ("G1_frequency", "G2_coverage", "G3_treated", "G4_noise"))
    if freq == "A":
        g14 = all(R[k]["pass"] for k in ("G2_coverage", "G3_treated", "G4_noise"))
        out["note"] = ("G1 未通過，改用年資料；依事前規則，因果主張至少降一級：年資料下決策最高為 GO_WITH_CAVEATS，"
                       "上方決策說明中的「G1–G4 通過」在年資料下應讀為「G2–G4 通過」。")
    g5, g6 = R["G5_pretrend"]["pass"], R["G6_power"]["pass"]
    if g14 and g5 and g6 and freq == "M":
        decision = "GO"
    elif g14 and (g5 or g6):
        decision = "GO_WITH_CAVEATS"
    else:
        decision = "NO_GO"
    out["decision"] = decision
    out["decision_meaning"] = crit["decision_rule"][decision]
    od = paths.out_dir("gonogo")
    p = paths.write_json(od / "gonogo.json", out)
    man.add_output(p)
    md = ["# 模組 A Go/No-Go 診斷", "", f"- 使用頻率：{'月' if freq == 'M' else '年'}",
          f"- **決策：{decision}** — {out['decision_meaning']}", ""]
    for k, v in R.items():
        mark = "通過" if v.get("pass") else "未通過"
        brief = {kk: vv for kk, vv in v.items() if kk not in ("sd_by_country", "countries_failing", "cohorts", "att_post")}
        md.append(f"- {k}：**{mark}**　{brief}")
    if "note" in out:
        md += ["", f"> {out['note']}"]
    md += ["", "門檻於 2026-12-15 看資料前登錄（config/gonogo_criteria.json），不得事後修改。"]
    man.add_output(paths.write_text(od / "gonogo_report.md", "\n".join(md)))
    man.save()
    B.log("PASS" if decision == "GO" else "WARN", f"Go/No-Go 決策：{decision}（詳見 {od / 'gonogo_report.md'}）")


if __name__ == "__main__":
    main()

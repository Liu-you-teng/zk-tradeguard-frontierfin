#!/usr/bin/env python3
"""V01 逐項比對書面報告中的數字與本次重跑的輸出。

每一項檢查＝（編號、報告位置、報告中印出的數字、取值方式、適用模式）。
比對規則：把重跑值四捨五入到報告印出的位數，與報告數字完全相同才算 PASS。
  --profile quick：自助法次數縮小，p 值、隨機化推論與 MDE 標為 SKIP，其餘（點估計、標準誤、敘述統計、成本模組）照比
  --profile full ：全部比對
輸出：outputs/exp3/verify/verify_report.csv、verify_report.md；並寫出 reference/paper_values.json（報告數字清單）。
有任何 FAIL 時結束碼為 1。
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import paths

OUT = None
_cache = {}


def load(rel):
    if rel not in _cache:
        p = OUT / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        _cache[rel] = pd.read_csv(p) if p.suffix == ".csv" else json.loads(p.read_text(encoding="utf-8"))
    return _cache[rel]


def rob(label, col):
    t = load("moduleA/robustness_table.csv")
    return float(t.loc[t["label"] == label, col].iloc[0])


def iw(b):
    t = load("moduleA/iw_all.csv")
    t = t[(t["label"] == "main") & (t["spec"] == "main") & (t["y"] == "y_log_capture")]
    return float(t.loc[t["bin"].astype(int) == b, "iw_coef"].iloc[0])


def desc(*keys):
    v = load("descriptives/descriptives.json")
    for k in keys:
        v = v[k]
    return v


def pid(fam, pair, ranking, end):
    regs = load("moduleB/pid_summary.json")[fam]["pairs"][pair]["regions"]
    regs = [r for r in regs if r["ranking"] == ranking]
    return regs[0]["to_usd" if end == "to" else "from_usd"] if regs else float("nan")


def only_unidentified(fam, pair):
    regs = load("moduleB/pid_summary.json")[fam]["pairs"][pair]["regions"]
    return 1.0 if all(r["ranking"] in ("not_identified", "no_depth_data") for r in regs) else 0.0


def pidrank(fam, pair, A, col):
    t = load("moduleB/pid_rankings.csv")
    g = t[(t["family"] == fam) & (t["pair"] == pair)]
    return float(g.iloc[(g["A_usd"] - A).abs().argmin()][col])


def kappa(fam, A):
    t = load("moduleB/breakdown_kappa.csv")
    return float(t.loc[(t["family"] == fam) & (t["A_usd"] == A), "kappa_star_sharp"].iloc[0])


def mc(file, scen, A, col, dist="uniform"):
    t = load(f"moduleB/{file}")
    return float(t.loc[(t["dist"] == dist) & (t["conv_share_scenario"] == scen) & (t["A_usd"] == A), col].iloc[0])


def cross(col):
    t = load("moduleB/mc_crossover_quantiles.csv")
    return float(t.loc[(t["dist"] == "uniform") & (t["conv_share_scenario"] == "cbc_aggregate") & (t["pair"] == "G_vs_W"), col].iloc[0])


def bank(scen, dl, col):
    t = load("moduleB/mc_bank.csv")
    return float(t.loc[(t["conv_share_scenario"] == scen) & (t["delta"].astype(str).str.startswith(dl)), col].iloc[0])


def zp(N, col, scen="cbc_aggregate", dl="0.534"):
    t = load("moduleB/mc_zero_profit.csv")
    return float(t.loc[(t["conv_share_scenario"] == scen) & (t["delta"].astype(str).str.startswith(dl)) & (t["N_monthly"] == N), col].iloc[0])


def bounds(col, scen="cbc_aggregate", dl=0.534):
    t = load("moduleB/bank_bounds.csv")
    return float(t.loc[(t["conv_share_scenario"] == scen) & (np.isclose(t["delta"], dl)), col].iloc[0])


def max_mc_diff():
    a = load("moduleB/mc_cheapest_share.csv")
    a = a[(a["dist"] == "uniform") & (a["conv_share_scenario"] == "cbc_aggregate")].set_index("A_usd")
    f = load("moduleB/mc_cheapest_share_F3.csv").set_index("A_usd")
    return float(max(abs(a.loc[k, "p_cheapest_G"] - f.loc[k, "p_cheapest_G"]) for k in f.index))


def slip_times():
    s = pd.read_csv(paths.data_root() / "processed" / "slippage_samples.csv")
    ts = pd.Series(sorted(pd.to_datetime(s["timestamp"].unique())))
    hours = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / 3600
    mean_gap_main = (ts.iloc[-1] - ts.iloc[1]).total_seconds() / 60 / (len(ts) - 2)   # 第 1 筆為正式取樣前之測試
    return hours, mean_gap_main


C = []   # (id, where, paper, getter, profile)


def add(cid, where, paper, get, prof="quick"):
    C.append((cid, where, paper, get, prof))


def build_checks():
    # ---------- 第 1 章、第 4 章敘述數字（a07） ----------
    add("intro_exports_2025", "第1章", "6,399.6", lambda: desc("intro_2025", "total_exports_usd_100m"))
    add("intro_share36", "第1章", "95.0", lambda: desc("intro_2025", "share_36"))
    add("intro_cbc36_2025", "第1章", "3,720.9", lambda: desc("intro_2025", "cbc_receipts_36_usd_100m"))
    add("remit_share_2026", "第1章／第4章", "97.2", lambda: desc("paymethod", "remittance_share", "2026") * 100)
    add("remit_share_2012", "第4章", "87.2", lambda: desc("paymethod", "remittance_share", "2012") * 100)
    add("conv_share_2026", "第1章／第4章", "2.1", lambda: desc("paymethod", "conversion_share", "2026") * 100)
    add("conv_share_2012", "第4章", "7.8", lambda: desc("paymethod", "conversion_share", "2012") * 100)
    for g, lab in (("all", "全部"), ("treated", "處理國"), ("control", "對照國")):
        vals = {"all": ("7,892", "1,551", "9,870", "1,931", "0.731", "−0.374", "0.895"),
                "treated": ("7,300", "1,594", "10,030", "1,800", "0.841", "−0.089", "0.707"),
                "control": ("8,188", "1,466.5", "9,790", "2,179", "0.676", "−0.517", "0.945")}[g]
        for k, v in zip(("R_mean", "R_median", "X_mean", "X_median", "capture_median", "lncap_mean", "lncap_sd"), vals):
            add(f"t43_{g}_{k}", f"表4-3 {lab}", v, lambda g=g, k=k: desc("table_4_3", g, k))
    add("t43_nobs", "表4-3", "297", lambda: desc("sample", "n_obs"))
    add("t43_ncountries", "表4-3", "33", lambda: desc("sample", "n_countries"))
    add("t43_ntreated", "表4-3", "11", lambda: desc("sample", "n_treated"))
    for iso, v in (("LUX", "7.29"), ("CHE", "3.71"), ("GBR", "2.69")):
        add(f"cap_high_{iso}", "第4章", v, lambda iso=iso: desc("capture_mean_2018_2025", "highest", iso))
    add("cap_low_MMR", "第4章", "0.08", lambda: desc("capture_mean_2018_2025", "lowest", "MMR"))
    add("aggcap_ctrl_2022", "第4章", "1.100", lambda: desc("aggregate_capture", "control", "2022"))
    add("aggcap_ctrl_2026", "第4章", "0.585", lambda: desc("aggregate_capture", "control", "2026"))
    add("aggcap_trt_2022", "第4章", "0.705", lambda: desc("aggregate_capture", "treated", "2022"))
    add("aggcap_trt_2026", "第4章", "0.611", lambda: desc("aggregate_capture", "treated", "2026"))
    add("mideast_import_corr", "第4章", "−0.07", lambda: desc("direction_corr_same", "mideast_import"))
    # ---------- 表 4-4 與滑價敘述 ----------
    t44 = {1000: ("0.15", "0.15", "0.30", "1.55", "0.49", "3.12", "0.0"),
           5000: ("0.15", "0.15", "1.14", "2.29", "0.79", "6.33", "0.0"),
           10000: ("0.15", "0.15", "1.80", "2.83", "1.21", "8.96", "0.0"),
           20000: ("0.15", "0.15", "3.27", "3.54", "1.33", "10.69", "1.4"),
           50000: ("0.60", "0.15", "8.45", "6.32", "1.59", "10.48", "14.5"),
           100000: ("2.95", "0.71", "11.62", "7.44", "3.27", "10.14", "60.0"),
           250000: ("11.03", "6.95", "17.68", None, None, None, "100.0")}
    for A, v in t44.items():
        for i, (ex, q) in enumerate([("MAX", 0), ("MAX", 1), ("MAX", 2), ("BitoPro", 0), ("BitoPro", 1), ("BitoPro", 2)]):
            if v[i] is not None:
                add(f"t44_{ex}_{A}_{['med', 'p05', 'p95'][q]}", "表4-4", v[i],
                    lambda ex=ex, A=A, q=q: desc("slippage", "table_4_4", f"{ex}_{A}")[q])
        add(f"t44_BitoPro_{A}_exhausted", "表4-4", v[6], lambda A=A: desc("slippage", "table_4_4", f"BitoPro_{A}")[3])
    add("slip_n_timestamps", "表4-1、表4-4", "145", lambda: desc("slippage", "n_timestamps"))
    add("slip_recompute_diff", "表4-4（由逐筆樣本重算）", "0", lambda: desc("slippage", "max_abs_diff_recomputed_vs_published"))
    add("slip_hours", "表4-1、6.3", "22.7", lambda: slip_times()[0])
    add("slip_mean_gap_min", "表4-1", "9.5", lambda: slip_times()[1])
    add("slip_max_half_spread_bp", "第4章", "0.15", lambda: desc("slippage", "max_half_spread_median_bp"))
    add("slip_max95_pct", "第4章", "0.177", lambda: desc("slippage", "max_95pct_overall_pct"))
    add("slip_med_le20k_le_004", "6.2（2 萬美元以下中位數不超過 0.04%）", "1", lambda: 1.0 if desc("slippage", "max_median_le_20k_pct") <= 0.04 else 0.0)
    add("f3_lo_1000", "第4章、附錄A1", "0.0015", lambda: desc("slippage", "f3_interval_pct", "1000")[0])
    add("f3_hi_1000", "第4章、附錄A1", "0.031", lambda: desc("slippage", "f3_interval_pct", "1000")[1])
    add("f3_lo_250000", "第4章、附錄A1", "0.070", lambda: desc("slippage", "f3_interval_pct", "250000")[0])
    add("f3_hi_250000", "第4章、附錄A1", "0.177", lambda: desc("slippage", "f3_interval_pct", "250000")[1])
    # ---------- 5.1 顯性費用交叉點 ----------
    for e, w, wo in ((29, "6,241", "7,241"), (30, "6,000", "7,000"), (31, "5,774", "6,774"), (32, "5,562.5", "6,562.5")):
        add(f"mega_e{e}_with", "5.1", w, lambda e=e: desc("mega_crossover", f"e{e}_with_2usdt"))
        add(f"mega_e{e}_without", "5.1", wo, lambda e=e: desc("mega_crossover", f"e{e}_without_2usdt"))
    add("b01_pass", "3.1（重現檢查 62 項）", "62", lambda: float((load("moduleB/validation_exp4.csv")["status"] == "PASS").sum()))
    add("b01_fail", "3.1", "0", lambda: float((load("moduleB/validation_exp4.csv")["status"] == "FAIL").sum()))
    # ---------- 5.2 部分識別（表 5-1） ----------
    add("nvert_F0", "3.2", "2,048", lambda: load("moduleB/pid_summary.json")["F0_exp4_box"]["n_vertices"])
    add("nvert_F1", "3.2", "32,768", lambda: load("moduleB/pid_summary.json")["F1_cbc_aggregate"]["n_vertices"])
    for fam in ("F0_exp4_box", "F1_cbc_aggregate", "F2_sme_assumed"):
        add(f"GW_{fam[:2]}", "表5-1", "6,067", lambda fam=fam: pid(fam, "G_vs_W", "G_cheaper", "to"))
    add("GW_F0_next", "表5-1 註", "6,161", lambda: pid("F0_exp4_box", "G_vs_W", "not_identified", "from"))
    add("SW_F0", "表5-1", "2,412", lambda: pid("F0_exp4_box", "S_vs_W", "S_cheaper", "to"))
    add("SG_F0", "表5-1", "822", lambda: pid("F0_exp4_box", "G_vs_S", "S_cheaper", "to"))
    add("GS_mid_F0", "表5-1", "10,080", lambda: load("moduleB/pid_summary.json")["F0_exp4_box"]["pairs"]["G_vs_S"]["mid_crossover_usd"])
    for fam, v in (("F0_exp4_box", "147,064"), ("F1_cbc_aggregate", "16,571"), ("F2_sme_assumed", "37,468")):
        add(f"SW_mid_{fam[:2]}", "表5-1", v, lambda fam=fam: load("moduleB/pid_summary.json")[fam]["pairs"]["S_vs_W"]["mid_crossover_usd"])
    for fam in ("F1_cbc_aggregate", "F2_sme_assumed"):
        add(f"GS_mid_all_{fam[:2]}", "表5-1（G 全區間較便宜）", "1",
            lambda fam=fam: 1.0 if load("moduleB/pid_summary.json")[fam]["pairs"]["G_vs_S"]["mid_status"] == "G_cheaper_all" else 0.0)
        for pair in ("S_vs_W", "G_vs_S"):
            add(f"unident_{pair}_{fam[:2]}", "表5-1（未識別）", "1", lambda fam=fam, pair=pair: only_unidentified(fam, pair))
    add("GW_F3_from", "表5-1", "1,004", lambda: pid("F3_empirical_slippage", "G_vs_W", "G_cheaper", "from"))
    add("GW_F3_to", "表5-1", "6,067", lambda: pid("F3_empirical_slippage", "G_vs_W", "G_cheaper", "to"))
    for pair in ("S_vs_W", "G_vs_S"):
        add(f"unident_{pair}_F3", "表5-1（未識別）", "1", lambda pair=pair: only_unidentified("F3_empirical_slippage", pair))
        add(f"F3_{pair}_upper", "表5-1 註", "246,786", lambda pair=pair: pid("F3_empirical_slippage", pair, "not_identified", "to"))
    add("D_GS_F1_min_20130", "5.2", "−178.73", lambda: pidrank("F1_cbc_aggregate", "G_vs_S", 20130, "D_min"))
    add("D_GS_F1_max_20130", "5.2", "8.44", lambda: pidrank("F1_cbc_aggregate", "G_vs_S", 20130, "D_max"))
    add("D_GS_F3_min_20130", "5.2", "−139.87", lambda: pidrank("F3_empirical_slippage", "G_vs_S", 20130, "D_min"))
    add("D_GS_F3_max_20130", "5.2", "8.43", lambda: pidrank("F3_empirical_slippage", "G_vs_S", 20130, "D_max"))
    # ---------- 5.3 崩潰點與蒙地卡羅 ----------
    for fam, A, v in (("F1_cbc_aggregate", 1000, "7.43"), ("F1_cbc_aggregate", 20000, "8.43"), ("F1_cbc_aggregate", 100000, "12.65"),
                      ("F2_sme_assumed", 20000, "41.38"), ("F2_sme_assumed", 100000, "177.38")):
        add(f"kappa_{fam[:2]}_{A}", "5.3", v, lambda fam=fam, A=A: kappa(fam, A))
    t52 = {"W": ("0.000", "0.000", "0.008", "0.285", "0.599", "0.790"),
           "S": ("0.088", "0.023", "0.005", "0.001", "0.000", "0.000"),
           "G": ("0.912", "0.977", "0.987", "0.714", "0.400", "0.210")}
    t52f3 = {"W": ("0.000", "0.000", "0.008", "0.286", "0.602", "0.793"),
             "S": ("0.105", "0.024", "0.006", "0.002", "0.000", "0.000"),
             "G": ("0.895", "0.976", "0.986", "0.713", "0.398", "0.207")}
    amts = (1000, 5000, 20000, 50000, 100000, 250000)
    for route in "WSG":
        for A, v, vf in zip(amts, t52[route], t52f3[route]):
            add(f"t52_{route}_{A}", "表5-2", v, lambda route=route, A=A: mc("mc_cheapest_share.csv", "cbc_aggregate", A, f"p_cheapest_{route}"))
            add(f"t52F3_{route}_{A}", "表5-2（實測滑價）", vf,
                lambda route=route, A=A: mc("mc_cheapest_share_F3.csv", "cbc_aggregate", A, f"p_cheapest_{route}"))
    add("mc_maxdiff_F3", "5.3", "0.017", max_mc_diff)
    add("phi1_G_5000", "5.3", "0.593", lambda: mc("mc_cheapest_share.csv", "exp4_baseline", 5000, "p_cheapest_G"))
    add("phi1_G_20000", "5.3", "0.824", lambda: mc("mc_cheapest_share.csv", "exp4_baseline", 20000, "p_cheapest_G"))
    add("phi1_S_1000", "5.3", "0.9996", lambda: mc("mc_cheapest_share.csv", "exp4_baseline", 1000, "p_cheapest_S"))
    add("GW_cross_q50", "5.3", "66,984", lambda: cross("q50"))
    add("GW_cross_q05", "5.3", "27,943", lambda: cross("q05"))
    add("GW_cross_q95", "5.3", "417,627", lambda: cross("q95"))
    add("GW_cross_inrange", "5.3", "88.6", lambda: cross("share_crossover_in_range") * 100)
    add("GW_G_all", "5.3", "11.4", lambda: cross("share_G_cheaper_all") * 100)
    # ---------- 5.4 銀行門檻（表 5-3） ----------
    t53 = {"exp4_baseline": (("1,042", "426", "2,430"), ("1,009", "416", "2,290"), ("998", "412", "2,245")),
           "cbc_aggregate": (("1,015", "346", "3,118"), ("982", "339", "2,881"), ("970", "337", "2,807")),
           "sme_assumed": (("1,014", "421", "2,208"), ("983", "411", "2,088"), ("972", "407", "2,050"))}
    for scen, rows in t53.items():
        for dl, trip in zip(("0.000", "0.534", "0.728"), rows):
            for col, v in zip(("Nstar_q50", "Nstar_q05", "Nstar_q95"), trip):
                add(f"t53_{scen}_{dl}_{col}", "表5-3", v, lambda scen=scen, dl=dl, col=col: bank(scen, dl, col))
    add("nstar_drop_pct", "5.4", "3.3", lambda: (1 - bank("cbc_aggregate", "0.534", "Nstar_q50") / bank("cbc_aggregate", "0.000", "Nstar_q50")) * 100)
    add("review_cost_d0", "5.4", "61", lambda: bank("cbc_aggregate", "0.000", "median_review_cost_twd"))
    add("review_cost_d534", "5.4", "29", lambda: bank("cbc_aggregate", "0.534", "median_review_cost_twd"))
    add("revenue_median", "5.4", "1,255", lambda: bank("cbc_aggregate", "0.534", "median_revenue_twd"))
    add("fx_income_median", "5.4", "25", lambda: bank("cbc_aggregate", "0.534", "median_fx_income_twd"))
    add("dep_income_median", "5.4", "930", lambda: bank("cbc_aggregate", "0.534", "median_dep_income_twd"))
    add("fx_income_phi1", "5.4", "985", lambda: bank("exp4_baseline", "0.534", "median_fx_income_twd"))
    add("zp_N300", "5.4、6.2", "3,114", lambda: zp(300, "fee_q50"))
    add("zp_N1000", "5.4", "279", lambda: zp(1000, "fee_q50"))
    add("zp_N1000_q95", "5.4", "1,403", lambda: zp(1000, "fee_q95"))
    add("zp_N3000", "5.4", "0", lambda: zp(3000, "fee_q50"))
    add("nstar_vertex_min", "5.4", "143", lambda: bounds("N_star_min"))
    add("nstar_vertex_max", "5.4", "8,276", lambda: bounds("N_star_max"))
    # ---------- 5.5 DID（表 5-4、圖 2） ----------
    rows = (("main", "主規格", (33, 11), ("0.275", "0.116", "0.021", "0.322", "0.003", "0.764")),
            ("outcome_y_log_fx", "ln R", (33, 11), ("0.185", "0.158", "0.263", "0.075", "0.576", "0.857")),
            ("outcome_y_log_trade", "ln X", (33, 11), ("−0.090", "0.152", "0.563", "−0.247", "0.090", "0.073")),
            ("spec_announce", "公告日", (33, 13), ("0.143", "0.106", "0.195", "0.081", "0.404", "0.408")),
            ("spec_mica_full", "MiCA 全面適用日", (33, 11), ("0.315", "0.130", "0.015", "0.215", "0.018", "0.034")),
            ("spec_incl_ambiguous", "納入法制不明確國", (36, 13), ("0.246", "0.109", "0.028", "0.298", "0.005", "0.629")),
            ("hk_cn_merged", "合併港中", (33, 11), ("0.275", "0.116", "0.019", "0.322", "0.004", "0.768")),
            ("drop_small_partners(BRN+LAO+LUX+QAT)", "排除小額夥伴", (29, 10), ("0.312", "0.125", "0.012", "0.350", "0.003", "0.991")),
            ("leave_out_BEL+DEU+ESP+FRA+ITA+LUX+NLD+SWE", "剔除歐盟 8 國", (25, 3), ("0.145", "0.138", "0.375", "0.093", "0.300", "0.161")),
            ("placebo_shift_2", "安慰劑", (33, 11), ("0.018", "0.079", "0.829", "0.012", "0.836", "0.663")))
    cols = (("twfe_coef", "quick"), ("twfe_se_cr1", "quick"), ("twfe_p_wcr", "full"),
            ("sa_att", "quick"), ("sa_att_p_wcr", "full"), ("pretrend_p_wcr", "full"))
    for lab, name, (nu, nt), vals in rows:
        add(f"t54_{lab}_n_units", f"表5-4 {name}", str(nu), lambda lab=lab: rob(lab, "n_units"))
        add(f"t54_{lab}_n_treated", f"表5-4 {name}", str(nt), lambda lab=lab: rob(lab, "n_treated_units"))
        for (col, prof), v in zip(cols, vals):
            add(f"t54_{lab}_{col}", f"表5-4 {name}", v, lambda lab=lab, col=col: rob(lab, col), prof)
    add("main_twfe_p_ri", "5.5", "0.044", lambda: rob("main", "twfe_p_ri"), "full")
    add("main_sa_p_ri", "5.5", "0.012", lambda: rob("main", "sa_att_p_ri"), "full")
    add("main_mde", "5.5、6.3", "0.382", lambda: rob("main", "mde80"), "full")
    add("main_Mbar", "5.5", "0.531", lambda: rob("main", "breakdown_Mbar"), "full")
    for b, v in ((-6, "−0.013"), (-5, "−0.008"), (-4, "0.091"), (-3, "0.043"), (-2, "0.110"), (0, "0.152"), (1, "0.517"), (2, "0.314")):
        add(f"iw_{b}", "圖2", v, lambda b=b: iw(b))
    add("pre_max_change", "5.5", "0.110", lambda: max(abs(np.diff([iw(b) for b in (-6, -5, -4, -3, -2)] + [0.0]))))
    t = lambda: load("moduleA/robustness_table.csv")
    add("explore_loo_min", "5.5", "0.269", lambda: float(t().loc[t()["label"].str.startswith("explore_leave_out_country_"), "sa_att"].min()))
    add("explore_loo_max", "5.5", "0.358", lambda: float(t().loc[t()["label"].str.startswith("explore_leave_out_country_"), "sa_att"].max()))
    add("gap_dlncap_trt", "5.5", "0.141", lambda: desc("equal_weight_dlncap_2022_2025", "treated"))
    add("gap_dlncap_ctrl", "5.5", "−0.166", lambda: desc("equal_weight_dlncap_2022_2025", "control"))
    add("gap_dlncap", "5.5", "0.31", lambda: desc("equal_weight_dlncap_2022_2025", "gap"))
    add("gap_share_exports", "5.5（約六成）", "0.6", lambda: desc("equal_weight_dlncap_2022_2025", "share_from_exports"))
    add("gap_share_receipts", "5.5（約四成）", "0.4", lambda: desc("equal_weight_dlncap_2022_2025", "share_from_receipts"))
    for grp, ex, rc in (("EU8", "−16.6", "9.9"), ("USA", "164.2", "28.9"), ("other_controls", "46.9", "1.8")):
        add(f"growth_{grp}_exports", "5.5", ex, lambda grp=grp: desc("growth_2022_2025", grp, "exports_pct"))
        add(f"growth_{grp}_receipts", "5.5", rc, lambda grp=grp: desc("growth_2022_2025", grp, "receipts_pct"))
    # ---------- 事後補充穩健性（a08，表 5-4） ----------
    ph = (("exclude_USA", "剔除美國（事後）", (32, 11), ("0.259", "0.119", "0.032", "0.309", "0.006", "0.740")),
          ("full_years_only", "只用完整年度（事後）", (32, 10), ("0.265", "0.138", "0.060", "0.316", "0.015", "0.806")),
          ("exclude_SGP", "剔除新加坡（事後）", (32, 11), ("0.277", "0.120", "0.025", "0.325", "0.004", "0.713")))

    def post(lab, col):
        tt = load("moduleA/posthoc_robustness.csv")
        return float(tt.loc[tt["label"] == lab, col].iloc[0])
    for lab, name, (nu, nt), vals in ph:
        add(f"t54_{lab}_n_units", f"表5-4 {name}", str(nu), lambda lab=lab: post(lab, "n_units"))
        add(f"t54_{lab}_n_treated", f"表5-4 {name}", str(nt), lambda lab=lab: post(lab, "n_treated_units"))
        for (col, prof), val in zip(cols, vals):
            add(f"t54_{lab}_{col}", f"表5-4 {name}", val, lambda lab=lab, col=col: post(lab, col), prof)
    # ---------- 3.1 費率等值、5.4 壓力測試、第 4 章大洋洲核對 ----------
    add("fee_equivalence", "3.1", "3,566", lambda: desc("fee_equivalence_usd"))
    add("nstar_drop_pct_728", "5.4", "4.4", lambda: (1 - bank("cbc_aggregate", "0.728", "Nstar_q50") / bank("cbc_aggregate", "0.000", "Nstar_q50")) * 100)
    for iso in ("AUS", "NZL"):
        add(f"oceania_{iso}_imports_gt", "第4章（大洋洲方向）", "8", lambda iso=iso: desc("oceania_direction_check", iso, "imports_gt_exports"))
        add(f"oceania_{iso}_012_gt_011", "第4章（大洋洲方向）", "8", lambda iso=iso: desc("oceania_direction_check", iso, "file012_gt_file011"))
    add("gonogo_caveats", "5.5（附條件可用）", "1", lambda: 1.0 if load("gonogo/gonogo.json")["decision"] == "GO_WITH_CAVEATS" else 0.0)
    add("g6_threshold", "5.5（MDE 門檻 0.15）", "0.15",
        lambda: [v for k, v in paths.load_json(paths.CONFIG / "gonogo_criteria.json")["criteria"].items() if k.startswith("G6")][0]["max_mde_log_points"])


def parse_paper(s: str):
    t = s.replace(",", "").replace("−", "-").strip()
    dec = len(t.split(".")[1]) if "." in t else 0
    return float(t), dec


def main():
    global OUT
    ap = B.parser(__doc__)
    ap.add_argument("--profile", choices=["quick", "full"], default="full")
    ap.add_argument("--reference-out", default=None, help="寫出報告數字清單（JSON）")
    args = ap.parse_args()
    B.init(args)
    OUT = paths.out_root()
    build_checks()
    rows, npass, nfail, nskip = [], 0, 0, 0
    for cid, where, paper, get, prof in C:
        target, dec = parse_paper(paper)
        if args.profile == "quick" and prof == "full":
            status, val = "SKIP", None
        else:
            try:
                val = float(get())
                status = "PASS" if math.isfinite(val) and abs(round(val, dec) - target) < 10 ** (-dec) / 2 + 1e-9 else "FAIL"
            except Exception as e:  # noqa: BLE001
                status, val = "FAIL", f"錯誤：{type(e).__name__}: {e}"
        npass += status == "PASS"
        nfail += status == "FAIL"
        nskip += status == "SKIP"
        rows.append({"id": cid, "where": where, "paper": paper, "reproduced": val, "profile_required": prof, "status": status})
        if status == "FAIL":
            B.log("FAIL", f"{cid}（{where}）：報告 {paper}，重跑 {val}")
    od = paths.out_dir("verify")
    df = pd.DataFrame(rows)
    paths.write_csv(od / "verify_report.csv", df)
    md = ["# 書面報告數字比對結果", "", f"模式：{args.profile}；PASS {npass}、FAIL {nfail}、SKIP {nskip}（SKIP＝quick 模式不比對的 p 值、隨機化推論與 MDE）", "",
          "| 編號 | 報告位置 | 報告數字 | 重跑值 | 結果 |", "|---|---|---|---|---|"]
    for r in rows:
        v = r["reproduced"]
        vs = "" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))
        md.append(f"| {r['id']} | {r['where']} | {r['paper']} | {vs} | {r['status']} |")
    paths.write_text(od / "verify_report.md", "\n".join(md) + "\n")
    if args.reference_out:
        ref = [{"id": c[0], "where": c[1], "paper_value": c[2], "profile": c[4]} for c in C]
        Path(args.reference_out).write_text(json.dumps({"n_checks": len(ref), "checks": ref}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lvl = "PASS" if nfail == 0 else "FAIL"
    B.log(lvl, f"報告數字比對：PASS {npass}、FAIL {nfail}、SKIP {nskip}（共 {len(C)} 項；明細 {od / 'verify_report.md'}）")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""A05 銀行收匯捕捉率錯開式 DID：主規格＋穩健性＋安慰劑。

頻率依 a04 的 gonogo.json（G1 未過則自動用年資料）。主規格 WCR B=9999、RI 499 次；
穩健性 B=1999、RI 199 次（--fast 全部降為 999／99）。
輸出：outputs/exp3/moduleA/
  results_all.json          全部規格之完整結果
  robustness_table.csv      一列一規格（靜態 TWFE、SA 整體 ATT、前期檢定、RI、MDE）
  iw_all.csv                各規格事件研究係數
  fig_event_main.png 等     事件研究圖（英文標籤，避免伺服器缺中文字型）
  paymethod_shares.csv/png  付款方式占比（全體，描述性）
  leakage_bounds.csv        No-Go 時之描述性通道流失界限（單調假設）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import paths
from exp3.analysis import (DEFAULTS, design, iw_frame, load_panel, placebo_shift, plot_event_study,
                           run_prepared, run_spec)
from exp3.events import SPECS
from exp3.manifest import Manifest
from exp3.panel import merge_units


def flat(res: dict) -> dict:
    s = res.get("static_twfe", {})
    sa = res.get("sun_abraham", {})
    att = sa.get("att_post", {}) if isinstance(sa, dict) else {}
    pre = sa.get("pretrend", {}) if isinstance(sa, dict) else {}
    ris, ria = res.get("ri_static", {}), res.get("ri_sa_att", {})
    tr = res.get("treated", {})
    return {
        "spec": res["spec"], "y": res["y"], "freq": res["freq"], "controls": "+".join(res.get("controls", [])),
        "n_units": tr.get("n_units"), "n_treated_units": tr.get("n_treated_units"),
        "n_cohorts": len(tr.get("cohorts", [])),
        "twfe_coef": s.get("coef"), "twfe_se_cr1": s.get("se_cr1"),
        "twfe_p_wcr": (s.get("wcr") or {}).get("p_wcr"), "twfe_p_ri": ris.get("p_ri"),
        "sa_att": att.get("est"), "sa_att_se_cr1": att.get("se_cr1"),
        "sa_att_p_wcr": (att.get("wcr") or {}).get("p_wcr"), "sa_att_p_ri": ria.get("p_ri"),
        "mde80": ria.get("mde80_two_sided_5pct"),
        "pretrend_q": pre.get("n_restrictions"), "pretrend_p_wcr": pre.get("wcr_p_wcr"),
        "breakdown_Mbar": (sa.get("rm_sensitivity") or {}).get("breakdown_Mbar") if isinstance(sa, dict) else None,
        "error": s.get("error") or (sa.get("error") if isinstance(sa, dict) else None),
    }


def leakage_bounds(panel: pd.DataFrame, freq: str, pre_end, post_start) -> pd.DataFrame:
    """描述性界限：假設其他通道（OBU、海外收款等）在前後期占比不增（單調假設），
    則捕捉率下降幅度為『流向非銀行通道（含穩定幣）』比例之上界；上升則上界為 0。"""
    time = DEFAULTS[freq]["time"]
    cap = "capture3" if freq == "M" else "capture"
    pre = panel[panel[time] <= pre_end].groupby("iso3").agg(cap_pre=(cap, "median"))
    post = panel[panel[time] >= post_start].groupby("iso3").agg(cap_post=(cap, "median"),
                                                               trade_post=("trade", "sum"))
    j = pre.join(post, how="inner")
    j["drop_share_upper"] = np.clip((j["cap_pre"] - j["cap_post"]) / j["cap_pre"], 0, None)
    j["usd_mn_upper"] = j["drop_share_upper"] * j["cap_pre"] * j["trade_post"]
    return j.reset_index()


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--freq", choices=["M", "A"], default=None, help="覆寫 a04 決定的頻率")
    args = ap.parse_args()
    B.init(args)
    proc = B.processed_dir()
    od = paths.out_dir("moduleA")
    man = Manifest("a05_did")
    gng_path = paths.out_root() / "gonogo" / "gonogo.json"
    freq = args.freq or (paths.load_json(gng_path)["frequency_used"] if gng_path.exists() else "M")
    crit = paths.load_json(paths.CONFIG / "gonogo_criteria.json")
    start_m = pd.Period(crit["sample_start"], freq="M")
    start = start_m if freq == "M" else start_m.year
    fn = "panel_monthly_export.csv" if freq == "M" else "panel_annual_export.csv"
    panel = load_panel(proc / fn, freq)
    man.add_input(proc / fn)
    y_main = "y_log_capture3" if freq == "M" else "y_log_capture"
    Bm, Rm = (999, 99) if args.fast else (9999, 499)
    Br, Rr = (999, 99) if args.fast else (1999, 199)
    man.seed("wcr_ri_base", 20261215)
    results = []

    def go(label, res):
        res["label"] = label
        results.append(res)
        r = flat(res)
        B.log("INFO", f"{label}: TWFE={r['twfe_coef']} (p_wcr={r['twfe_p_wcr']}, p_ri={r['twfe_p_ri']}) "
                      f"SA-ATT={r['sa_att']} (p_wcr={r['sa_att_p_wcr']}) 前期 p_wcr={r['pretrend_p_wcr']}")

    # 主規格
    main = run_spec(panel, "main", y_main, freq, B=Bm, n_ri=Rm, start=start)
    go("main", main)
    plot_event_study(main, od / "fig_event_main.png", freq,
                     "Bank FX-receipt capture ratio around partner stablecoin regimes (main spec)")
    # 控制 ICT 占比
    if "ict_share" in panel.columns and panel["ict_share"].notna().any():
        go("main_ict_control", run_spec(panel, "main", y_main, freq, B=Br, n_ri=Rr, start=start,
                                        controls=["ict_share"]))
    # 規格穩健性
    for spec in [s for s in SPECS if s != "main"]:
        go(f"spec_{spec}", run_spec(panel, spec, y_main, freq, B=Br, n_ri=Rr, start=start))
    # 合併香港＋中國大陸
    if {"HKG", "CHN"}.issubset(set(panel["iso3"])):
        pm = merge_units(panel, ["HKG", "CHN"], "HKC", time=DEFAULTS[freq]["time"])
        go("hk_cn_merged", run_spec(pm, "main", y_main, freq, B=Br, n_ri=Rr, start=start))
    # 結果變數穩健性
    alt_y = (["y_log_capture", "y_log_capture3_lag1", "y_log_capture3_lag2", "y_log_fx3", "y_log_trade3"]
             if freq == "M" else ["y_log_fx", "y_log_trade"])  # 年資料：分子／分母分解（月資料版事前已設定，年資料版 2026-12-18 補上）
    for y in [y for y in alt_y if y in panel.columns]:
        go(f"outcome_{y}", run_spec(panel, "main", y, freq, B=Br, n_ri=Rr, start=start))
    # 逐一剔除世代
    d_main = design(panel, "main", freq, start).dropna(subset=[y_main])
    for e in sorted(d_main["E"].dropna().unique()):
        units = sorted(d_main.loc[d_main["E"] == e, "iso3"].unique())
        dd = d_main[~d_main["iso3"].isin(units)]
        if dd["E"].notna().any():
            go(f"leave_out_{'+'.join(units)}", run_prepared(dd, "main", y_main, freq, B=Br, n_ri=Rr))
    # 排除小額貿易夥伴（事前設定，2026-12-18，只依分母決定、未看央行資料）：
    # 2018–2022 年月出口中位數 < 1,000 萬美元者（依財政部統計處資料約為寮國、汶萊、盧森堡、卡達）
    time = DEFAULTS[freq]["time"]
    pre_cut = pd.Period("2022-12", "M") if freq == "M" else 2022
    pre_trade = panel[(panel[time] >= start) & (panel[time] <= pre_cut)].groupby("iso3")["trade"].median()
    if freq == "A":
        pre_trade = pre_trade / 12.0
    small = sorted(pre_trade[pre_trade < 10.0].index)
    if small:
        man.note(f"drop_small_partners 排除：{small}")
        go(f"drop_small_partners({'+'.join(small)})",
           run_prepared(d_main[~d_main["iso3"].isin(small)], "main", y_main, freq, B=Br, n_ri=Rr))
    # 事後探索（2026-12-18 看到主結果後加入，不作主結論）：逐一剔除每個處理國，檢查結果是否由單一國家主導
    for c in sorted(d_main.loc[d_main["E"].notna(), "iso3"].unique()):
        go(f"explore_leave_out_country_{c}",
           run_prepared(d_main[d_main["iso3"] != c], "main", y_main, freq, B=Br, n_ri=Rr))
    man.note("explore_leave_out_country_*：看到主結果後加入的事後探索，只供解讀，不作主結論")
    # 安慰劑時點（提前 12 個月／2 年，只用真實處理前資料）
    shift = 12 if freq == "M" else 2
    go(f"placebo_shift_{shift}", run_prepared(placebo_shift(d_main, shift), "main", y_main, freq, B=Br, n_ri=Rr))
    # 進口端對照（非純安慰劑：夥伴國法制也可能改變臺灣進口商付匯方式）
    imp_fn = "panel_monthly_import.csv" if freq == "M" else "panel_annual_import.csv"
    if (proc / imp_fn).exists():
        pi = load_panel(proc / imp_fn, freq)
        if pi[y_main].notna().sum() > 50:
            go("import_side", run_spec(pi, "main", y_main, freq, B=Br, n_ri=Rr, start=start))

    # 輸出
    tab = pd.DataFrame([{"label": r["label"], **flat(r)} for r in results])
    man.add_output(paths.write_csv(od / "robustness_table.csv", tab))
    iw = pd.concat([iw_frame(r).assign(label=r["label"]) for r in results], ignore_index=True)
    man.add_output(paths.write_csv(od / "iw_all.csv", iw))
    man.add_output(paths.write_json(od / "results_all.json", results))
    # 付款方式描述
    pmf = proc / "paymethod_monthly.csv"
    if pmf.exists():
        pmd = pd.read_csv(pmf)
        man.add_output(paths.write_csv(od / "paymethod_shares.csv", pmd))
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            en = {"匯款": "remittance (T/T)", "即期信用狀": "sight L/C", "遠期信用狀": "usance L/C", "託收": "collection"}
            sh = [c for c in pmd.columns if str(c).startswith("share_")]
            fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
            x = pd.PeriodIndex(pmd["period"].astype(str), freq="M").to_timestamp()
            for c in sh:
                k = c.replace("share_", "")
                ax.plot(x, pmd[c], lw=1.2, label=en.get(k, k))
            ax.set_yscale("log")
            ax.set_ylabel("share of export FX proceeds (log)")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(od / "paymethod_shares.png")
            plt.close(fig)
        except Exception as ex:  # noqa: BLE001
            B.log("WARN", f"付款方式圖失敗：{ex}")
    # 描述性流失界限（無論 Go/No-Go 都輸出，供 No-Go 時主文使用）
    if freq == "M":
        lb = leakage_bounds(panel, freq, pd.Period("2022-12", "M"), pd.Period("2025-01", "M"))
    else:
        lb = leakage_bounds(panel, freq, 2022, 2025)
    man.add_output(paths.write_csv(od / "leakage_bounds.csv", lb))
    man.save()
    B.log("PASS", f"模組 A 完成：{od}")


if __name__ == "__main__":
    main()

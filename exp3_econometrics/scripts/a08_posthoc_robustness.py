#!/usr/bin/env python3
"""A08 事後補充穩健性（2026-12-20 依審閱意見加做；非事前登錄規格，報告中標示為事後檢驗）。

與 a05 主規格相同的年面板、樣本起點、結果變數（ln 捕捉率）與推論設定（WCR 1,999 次、RI 199 次、種子 20261215），
只改樣本：
  exclude_USA        剔除美國（檢驗正向 ATT 是否由對美出口激增造成的分母位移帶動）
  full_years_only    只用完整年度 2018–2025（剔除只含 1–10 月的 2026 年；香港唯一處理年為 2026，故一併剔除）
  exclude_SGP        剔除新加坡（只有監理框架、未有具拘束力規範生效，主規格列為對照組）
輸入：data/processed/panel_annual_export.csv；輸出：outputs/exp3/moduleA/posthoc_robustness.csv
"""
from __future__ import annotations

import pandas as pd

import _bootstrap as B
from exp3 import paths
from exp3.analysis import load_panel, run_spec
from exp3.manifest import Manifest

import a05_did  # noqa: E402  沿用 a05 的結果攤平函數


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--fast", action="store_true", help="WCR 999 次、RI 99 次（quick 模式）")
    args = ap.parse_args()
    B.init(args)
    proc = B.processed_dir()
    od = paths.out_dir("moduleA")
    man = Manifest("a08_posthoc_robustness")
    crit = paths.load_json(paths.CONFIG / "gonogo_criteria.json")
    start = pd.Period(crit["sample_start"], freq="M").year
    pfile = proc / "panel_annual_export.csv"
    man.add_input(pfile)
    panel = load_panel(pfile, "A")
    Bn, R = (999, 99) if args.fast else (1999, 199)
    man.seed("wcr_ri_base", 20261215)
    samples = {
        "exclude_USA": panel[panel["iso3"] != "USA"],
        "full_years_only": panel[(panel["year"] <= 2025) & (panel["iso3"] != "HKG")],
        "exclude_SGP": panel[panel["iso3"] != "SGP"],
    }
    rows = []
    for lab, p in samples.items():
        res = run_spec(p, "main", "y_log_capture", "A", B=Bn, n_ri=R, start=start)
        res["label"] = lab
        r = {"label": lab, **a05_did.flat(res)}
        rows.append(r)
        B.log("INFO", f"{lab}: 國數 {r['n_units']}（處理 {r['n_treated_units']}） TWFE={r['twfe_coef']:.4f}"
                      f"（p_wcr={r['twfe_p_wcr']:.4f}） SA-ATT={r['sa_att']:.4f}（p_wcr={r['sa_att_p_wcr']:.4f}）"
                      f" 前期 p_wcr={r['pretrend_p_wcr']:.4f}")
    out = od / "posthoc_robustness.csv"
    man.add_output(paths.write_csv(out, pd.DataFrame(rows)))
    man.save()
    B.log("PASS", f"事後補充穩健性完成：{out}")


if __name__ == "__main__":
    main()

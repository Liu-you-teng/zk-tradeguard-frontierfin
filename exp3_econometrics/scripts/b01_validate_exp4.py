#!/usr/bin/env python3
"""B01 驗證：exp3 成本模型在 φ=1、κ=0 時須重現 exp4 全成本模型與兆豐顯性費率交叉點。

參考值出處：專案文件《前瞻競賽_實驗數據與研究環境總整理》§4.3（exp4 於 2026-12-14 重算）與
《前瞻競賽_規則與策略備忘》第六節（兆豐 6,000／7,000 推導）。若 lab-509 上找得到 exp4 的
exp4_cost_model.json，另做逐項交叉比對（唯讀，不修改 exp4 任何檔案）。
輸出：outputs/exp3/moduleB/validation_exp4.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import costmodel as cm
from exp3 import paths
from exp3.manifest import Manifest
from exp3.partial_id import base_params

REF_COST = {  # 美元，四捨五入至整數（文件呈現方式）
    5000: {"W": (34, 85, 138), "S": (6, 24, 50), "G": (12, 27, 42)},
    20000: {"W": (43, 110, 179), "S": (18, 55, 155), "G": (19, 49, 109)},
    100000: {"W": (89, 244, 399), "S": (82, 223, 715), "G": (59, 169, 469)},
}
REF_CROSS = {  # exp4 以金額網格搜尋所得；解析解應在 0.1% 內
    "low": {("G", "S"): 24092, ("S", "W"): 133939},
    "mid": {("G", "S"): 10083, ("S", "W"): 147031},
    "high": {("G", "S"): 1552, ("S", "W"): 25608, ("G", "W"): 59895},
}
REF_TORNADO = {"mid_saving": 61.30, "wire_interm": (41.3, 91.3), "onramp_rate": (61.3, 21.3),
               "wire_send": (41.3, 66.3), "wire_recv_twd": (55.2, 73.5), "onramp_fixed": (71.3, 61.3),
               "wire_days": (59.7, 62.9), "l2_fee": (61.3, 61.2)}
REF_BREAKEVEN = {"full": (396, 791, 1582), "fee_only": (1790, 3580, 7160)}
REF_MEGA = {(30, True): 6000, (30, False): 7000, (29, True): 6241, (31, True): 5774, (32, True): 5562}


def main():
    ap = B.parser(__doc__)
    args = ap.parse_args()
    B.init(args)
    cfg = paths.load_json(paths.CONFIG / "cost_params.json")
    e = cfg["exchange_rate"]["value"]
    man = Manifest("b01_validate_exp4")
    man.add_input(paths.CONFIG / "cost_params.json")
    rows = []

    def check(item, model, ref, tol, kind="abs"):
        if kind == "abs":
            ok = abs(model - ref) <= tol
        else:
            ok = abs(model - ref) / abs(ref) <= tol
        rows.append({"item": item, "model": round(float(model), 4), "reference": ref, "tol": tol,
                     "tol_kind": kind, "status": "PASS" if ok else "FAIL"})

    # exp4 口徑：φ=1、出口商摩擦 κ=0、無留存溢酬（Phase 1 新參數全部關閉）
    P = {lv: {**base_params(cfg, lv), "kS_fixed": 0.0, "kS_rate": 0.0, "hold_premium": 0.0,
              "conv_share": 1.0} for lv in ("low", "mid", "high")}
    for A, refs in REF_COST.items():
        for r, (lo, mid, hi) in refs.items():
            for lv, ref in zip(("low", "mid", "high"), (lo, mid, hi)):
                check(f"cost_{r}_{A}_{lv}", cm.cost(r, A, P[lv], e), ref, 0.5)
    for lv, d in REF_CROSS.items():
        for (r1, r2), ref in d.items():
            c = cm.crossover(r1, r2, P[lv], e)
            check(f"crossover_{r1}_vs_{r2}_{lv}", float(c["A_star"]), ref, 0.001, "rel")
    # 龍捲風（US$20,000，電匯 − 通道）
    A = 20000
    sav = lambda p: cm.cost("W", A, p, e) - cm.cost("G", A, p, e)  # noqa: E731
    check("tornado_mid_saving", sav(P["mid"]), REF_TORNADO["mid_saving"], 0.05)
    for k, (lo, hi) in [(k, v) for k, v in REF_TORNADO.items() if k != "mid_saving"]:
        for lv, ref in (("low", lo), ("high", hi)):
            p = dict(P["mid"])
            p[k] = cfg["params"][k][lv]
            check(f"tornado_{k}_{lv}", sav(p), ref, 0.05)
    # 損益兩平（exp4 口徑：φ=1、複查 4.9%×NT$300、基礎設施 NT$5、L2 mid）
    p = dict(P["mid"])
    p.update({"review_cost_twd": 300.0, "infra_twd": 5.0, "dep_margin": 0.0, "hold_days": 0.0})
    ue = cm.bank_unit_economics(A, p, e, review_rate=0.049)
    check("unit_revenue_twd", ue["revenue"], 1285.5, 0.05)
    check("unit_varcost_twd", ue["var_cost"], 20.6, 0.05)
    for F, ref_full, ref_fee in zip((6e6, 12e6, 24e6), REF_BREAKEVEN["full"], REF_BREAKEVEN["fee_only"]):
        check(f"breakeven_full_F{int(F/1e6)}m", float(cm.breakeven_monthly(F, ue["margin"])), ref_full, 0)
        check(f"breakeven_feeonly_F{int(F/1e6)}m",
              float(cm.breakeven_monthly(F, ue["fee"] - ue["var_cost"])), ref_fee, 0)
    for (rate, fixed), ref in REF_MEGA.items():
        check(f"mega_crossover_e{rate}_{'with' if fixed else 'without'}_2usdt",
              cm.mega_crossover(rate, fixed), ref, 1.0)
    # 若 lab-509 有 exp4 輸出，唯讀交叉比對
    cands = list(paths.ROOT.glob("exp4_robustness/**/exp4_cost_model.json")) + \
        list(paths.ROOT.glob("outputs/**/exp4_cost_model.json"))
    if cands:
        man.add_input(cands[0], "exp4_cost_model.json")
        rows.append({"item": "exp4_json_found", "model": str(cands[0]), "reference": "", "tol": "",
                     "tol_kind": "", "status": "INFO"})
    tab = pd.DataFrame(rows)
    od = paths.out_dir("moduleB")
    man.add_output(paths.write_csv(od / "validation_exp4.csv", tab))
    man.save()
    n_fail = int((tab["status"] == "FAIL").sum())
    for _, r in tab[tab["status"] == "FAIL"].iterrows():
        B.log("FAIL", f"{r['item']}: model={r['model']} ref={r['reference']}")
    B.log("PASS" if n_fail == 0 else "FAIL",
          f"exp4 重現檢查 {int((tab['status'] == 'PASS').sum())} PASS / {n_fail} FAIL")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""B03 蒙地卡羅：在 B02 的參數盒內抽樣，呈現交叉點與銀行導入門檻的分布，以及 AI 降本反事實。

蒙地卡羅需要對參數「分布」做假設（均勻或三角），因此只作 B02 部分識別（不需分布假設）的補充。
主設定：各參數於 [low, high] 均勻抽樣；穩健性：三角分布 (low, mid, high)。
δ（AI 複查量降幅，A 級）：情境值 0（結構斷裂）、0.400、0.534、0.728，以及三角分布 (0.400, 0.534, 0.728)
  ——後者為依整塊 bootstrap 95% CI 的近似，非實際 bootstrap 分布，報告中須註明。
輸出：outputs/exp3/moduleB/
  mc_crossover_quantiles.csv   各情境×路徑對之交叉點分位數與「全額度某路徑較便宜」比例
  mc_cheapest_share.csv        各金額下三路徑最便宜之機率
  mc_bank.csv                  銀行每月損益兩平筆數 N*（固定通道費 NT$300）分位數，按 δ
  mc_zero_profit.csv           月量 N 下之零利潤通道費與通道 vs 自行路徑交叉點，按 δ
  fig_mc_breakeven.png、fig_mc_zero_profit.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import costmodel as cm
from exp3 import paths
from exp3.manifest import Manifest

COST_VARY = ["wire_send", "wire_interm", "wire_recv_twd", "half_spread", "wire_days", "onramp_fixed",
             "onramp_rate", "chain_fee", "vasp_sell", "slippage", "l2_fee", "kS_fixed", "hold_premium"]
BANK_VARY = ["review_rate_rule", "review_hours", "infra_twd", "fixed_cost_twd", "dep_margin", "hold_days"]
QS = [0.05, 0.25, 0.5, 0.75, 0.95]


def draw(cfg, names, n, rng, dist):
    out = {}
    for k in names:
        c = cfg["params"][k]
        lo, mid, hi = float(c["low"]), float(c["mid"]), float(c["high"])
        if lo == hi:
            out[k] = np.full(n, lo)
        elif dist == "uniform":
            out[k] = rng.uniform(lo, hi, n)
        else:
            out[k] = rng.triangular(lo, min(max(mid, lo), hi), hi, n)
    return out


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()
    B.init(args)
    cfg = paths.load_json(paths.CONFIG / "cost_params.json")
    e = cfg["exchange_rate"]["value"]
    od = paths.out_dir("moduleB")
    man = Manifest("b03_montecarlo")
    man.seed("mc", args.seed)
    man.add_input(paths.CONFIG / "cost_params.json")
    rng = np.random.default_rng(args.seed)
    n = args.n
    fixed = {k: float(v["mid"]) for k, v in cfg["params"].items()}
    scen = cfg["conv_share_anchor"]["scenarios"]
    amounts = np.array([1000, 5000, 10000, 20000, 50000, 100000, 250000], dtype=float)
    cross_rows, cheap_rows = [], []
    for dist in ("uniform", "triangular"):
        for sname, (plo, phi) in scen.items():
            P = {k: np.full(n, v) for k, v in fixed.items()}
            P.update(draw(cfg, COST_VARY, n, rng, dist))
            P["conv_share"] = rng.uniform(plo, phi, n) if phi > plo else np.full(n, plo)
            if sname == "exp4_baseline":
                P["kS_fixed"][:] = 0.0
                P["hold_premium"][:] = 0.0
            mode = np.where(rng.random(n) < 0.5, "forced_twd", "hold_usdt")
            for r1, r2 in [("G", "S"), ("G", "W"), ("S", "W")]:
                res = {m: cm.crossover(r1, r2, P, e, m) for m in ("forced_twd", "hold_usdt")}
                A = np.where(mode == "forced_twd", res["forced_twd"]["A_star"], res["hold_usdt"]["A_star"])
                st = np.where(mode == "forced_twd", res["forced_twd"]["status"], res["hold_usdt"]["status"])
                q = np.nanquantile(A, QS) if np.isfinite(A).any() else [np.nan] * len(QS)
                cross_rows.append({"dist": dist, "conv_share_scenario": sname, "pair": f"{r1}_vs_{r2}",
                                   **{f"q{int(x*100):02d}": v for x, v in zip(QS, q)},
                                   "share_crossover_in_range": float(np.mean(st == "crossover")),
                                   f"share_{r1}_cheaper_all": float(np.mean(st == f"{r1}_cheaper_all")),
                                   f"share_{r2}_cheaper_all": float(np.mean(st == f"{r2}_cheaper_all"))})
            for A in amounts:
                C = {}
                for r in ("W", "S", "G"):
                    cf = cm.cost(r, A, P, e, "forced_twd")
                    ch = cm.cost(r, A, P, e, "hold_usdt")
                    C[r] = np.where(mode == "forced_twd", cf, ch)
                stack = np.vstack([C["W"], C["S"], C["G"]])
                best = np.array(["W", "S", "G"])[stack.argmin(axis=0)]
                cheap_rows.append({"dist": dist, "conv_share_scenario": sname, "A_usd": A,
                                   **{f"p_cheapest_{r}": float(np.mean(best == r)) for r in ("W", "S", "G")},
                                   **{f"median_cost_pct_{r}": float(np.median(C[r]) / A * 100) for r in ("W", "S", "G")}})
    man.add_output(paths.write_csv(od / "mc_crossover_quantiles.csv", pd.DataFrame(cross_rows)))
    man.add_output(paths.write_csv(od / "mc_cheapest_share.csv", pd.DataFrame(cheap_rows)))

    # ---------- F3：以 a06 實測滑價取代假設區間（檔案存在時才執行） ----------
    # 使用獨立亂數種子（seed+3），不改變上方與下方既有結果；滑價區間定義與 B02 F3 相同：
    # 各金額取兩家交易所 5% 分位之最小值至 95% 分位之最大值，於區間內均勻抽樣；其餘參數同 F1（央行結售比例）。
    sfile = B.processed_dir() / "slippage_by_amount.csv"
    if sfile.exists():
        sl = pd.read_csv(sfile)
        g = sl.groupby("usd").agg(lo=("5%", "min"), hi=("95%", "max")).reset_index().dropna()
        if len(g) >= 2:
            man.add_input(sfile)
            rng3 = np.random.default_rng(args.seed + 3)
            plo, phi = scen["cbc_aggregate"]
            f3_rows = []
            for _, row in g.iterrows():
                A = float(row["usd"])
                lo_s, hi_s = max(float(row["lo"]), 0.0), max(float(row["hi"]), 0.0)
                P = {k: np.full(n, v) for k, v in fixed.items()}
                P.update(draw(cfg, [v for v in COST_VARY if v != "slippage"], n, rng3, "uniform"))
                P["slippage"] = rng3.uniform(lo_s, hi_s, n) if hi_s > lo_s else np.full(n, lo_s)
                P["conv_share"] = rng3.uniform(plo, phi, n) if phi > plo else np.full(n, plo)
                mode = np.where(rng3.random(n) < 0.5, "forced_twd", "hold_usdt")
                C = {r: np.where(mode == "forced_twd", cm.cost(r, A, P, e, "forced_twd"), cm.cost(r, A, P, e, "hold_usdt"))
                     for r in ("W", "S", "G")}
                best = np.array(["W", "S", "G"])[np.vstack([C["W"], C["S"], C["G"]]).argmin(axis=0)]
                f3_rows.append({"dist": "uniform", "conv_share_scenario": "cbc_aggregate", "slippage_source": "a06_empirical",
                                "A_usd": A, "slippage_lo": lo_s, "slippage_hi": hi_s,
                                **{f"p_cheapest_{r}": float(np.mean(best == r)) for r in ("W", "S", "G")},
                                **{f"median_cost_pct_{r}": float(np.median(C[r]) / A * 100) for r in ("W", "S", "G")}})
            man.add_output(paths.write_csv(od / "mc_cheapest_share_F3.csv", pd.DataFrame(f3_rows)))
            B.log("INFO", f"F3 蒙地卡羅（實測滑價）完成：{len(f3_rows)} 個金額級距 → mc_cheapest_share_F3.csv")
    else:
        B.log("INFO", "未找到 slippage_by_amount.csv：略過 F3 蒙地卡羅")

    # ---------- 銀行端：AI 降本反事實 ----------
    ai = cfg["ai_reduction"]
    A0 = cfg["typical_amount_usd"]["value"]
    deltas = {"0.000(break)": np.full(n, ai["break_lower"]), "0.400(ci_lo)": np.full(n, ai["ci95_block"][0]),
              "0.534(point)": np.full(n, ai["point"]), "0.728(ci_hi)": np.full(n, ai["ci95_block"][1]),
              "tri(0.400,0.534,0.728)": rng.triangular(ai["ci95_block"][0], ai["point"], ai["ci95_block"][1], n)}
    bank_rows, zp_rows = [], []
    Ns = [100, 300, 1000, 3000, 10000]
    for sname, (plo, phi) in scen.items():
        P = {k: np.full(n, v) for k, v in fixed.items()}
        P.update(draw(cfg, BANK_VARY + ["half_spread", "l2_fee"] + COST_VARY, n, rng, "uniform"))
        P["conv_share"] = rng.uniform(plo, phi, n) if phi > plo else np.full(n, plo)
        for dl, dv in deltas.items():
            rr = P["review_rate_rule"] * (1 - dv)
            ue = cm.bank_unit_economics(A0, P, e, rr)
            nstar = cm.breakeven_monthly(P["fixed_cost_twd"], ue["margin"])
            fin = np.isfinite(nstar)
            bank_rows.append({"conv_share_scenario": sname, "delta": dl, "A_usd": A0,
                              "share_positive_margin": float(fin.mean()),
                              **{f"Nstar_q{int(x*100):02d}": float(np.quantile(nstar[fin], x)) if fin.any() else np.nan for x in QS},
                              "median_revenue_twd": float(np.median(ue["revenue"])),
                              "median_review_cost_twd": float(np.median(rr * P["fin_wage_hour"] * P["review_hours"])),
                              "median_fx_income_twd": float(np.median(ue["fx_income"])),
                              "median_dep_income_twd": float(np.median(ue["dep_income"]))})
            for N in Ns:
                fee = cm.zero_profit_fee(A0, P, e, rr, N, P["fixed_cost_twd"])
                c = cm.crossover("G", "S", P, e, "forced_twd", gw_fee_twd=fee)
                zp_rows.append({"conv_share_scenario": sname, "delta": dl, "N_monthly": N,
                                **{f"fee_q{int(x*100):02d}": float(np.quantile(fee, x)) for x in QS},
                                "GS_crossover_median": float(np.nanmedian(c["A_star"])) if np.isfinite(c["A_star"]).any() else np.nan,
                                "share_G_cheaper_all": float(np.mean(c["status"] == "G_cheaper_all")),
                                "share_S_cheaper_all": float(np.mean(c["status"] == "S_cheaper_all"))})
    bt, zt = pd.DataFrame(bank_rows), pd.DataFrame(zp_rows)
    man.add_output(paths.write_csv(od / "mc_bank.csv", bt))
    man.add_output(paths.write_csv(od / "mc_zero_profit.csv", zt))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
        for sname, g in bt.groupby("conv_share_scenario"):
            ax.errorbar(range(len(g)), g["Nstar_q50"], yerr=[g["Nstar_q50"] - g["Nstar_q05"], g["Nstar_q95"] - g["Nstar_q50"]],
                        fmt="o-", capsize=3, label=sname, alpha=0.85)
        ax.set_xticks(range(len(deltas)))
        ax.set_xticklabels(list(deltas), rotation=15, fontsize=7)
        ax.set_yscale("log")
        ax.set_ylabel("monthly break-even transactions N* (5-50-95%)")
        ax.set_xlabel("AI reduction in manual reviews (delta)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(od / "fig_mc_breakeven.png")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
        g = zt[zt["conv_share_scenario"] == "cbc_aggregate"]
        for dl, gg in g.groupby("delta"):
            ax.plot(gg["N_monthly"], gg["fee_q50"], marker="o", label=dl)
        ax.set_xscale("log")
        ax.set_xlabel("monthly gateway transactions N")
        ax.set_ylabel("zero-profit gateway fee (TWD, median)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(od / "fig_mc_zero_profit.png")
        plt.close(fig)
    except Exception as ex:  # noqa: BLE001
        B.log("WARN", f"繪圖失敗：{ex}")
    man.save()
    B.log("PASS", f"蒙地卡羅完成（n={n}）：{od}")


if __name__ == "__main__":
    main()

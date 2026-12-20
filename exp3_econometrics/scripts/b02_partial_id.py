#!/usr/bin/env python3
"""B02 全成本排序與交叉點之部分識別、出口商摩擦 κ 的 breakdown、銀行損益兩平界限。

參數族（皆為參數盒 Θ 的頂點枚舉；多重線性 ⇒ 界限精確）：
  F0_exp4_box     ：exp4 的 11 個不確定參數各取 low/high（φ=1、κ=0）——比 exp4 三情境更完整的不確定性
  F1_cbc_aggregate：F0 + φ∈[0.02, 0.031]（央行全體出口商結售比例）+ κ0∈[0, 33.5] + π∈[0, 0.002] + 兩種留存模式
  F2_sme_assumed  ：同 F1，但 φ∈[0.3, 1.0]（中小企業較常即時結售之假設）
輸出：outputs/exp3/moduleB/
  pid_rankings.csv        各族×路徑對×金額之 D_min、D_max、排序識別結果
  pid_summary.json        各族×路徑對之排序區段與交叉點識別集合
  breakdown_kappa.csv     通道（G）在所有 θ 下都比自行路徑（S）便宜所需之 κ 門檻
  bank_bounds.csv         銀行每筆邊際與每月損益兩平筆數之界限（δ = 0、0.400、0.534、0.728）
  fig_pid_<family>.png    三路徑成本帶（頂點最小～最大）與中值線
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import costmodel as cm
from exp3 import paths
from exp3 import partial_id as pid
from exp3.manifest import Manifest

EXP4_VARY = ["wire_send", "wire_interm", "wire_recv_twd", "half_spread", "wire_days", "onramp_fixed",
             "onramp_rate", "chain_fee", "vasp_sell", "slippage", "l2_fee"]
PAIRS = [("G", "S"), ("G", "W"), ("S", "W")]
BANK_VARY = ["review_rate_rule", "review_hours", "infra_twd", "fixed_cost_twd", "dep_margin",
             "hold_days", "half_spread", "l2_fee"]


def families(cfg):
    sc = cfg["conv_share_anchor"]["scenarios"]
    zero = {"kS_fixed": (0.0, 0.0), "hold_premium": (0.0, 0.0), "conv_share": (1.0, 1.0)}
    return {
        "F0_exp4_box": (EXP4_VARY, zero, ("forced_twd",)),
        "F1_cbc_aggregate": (EXP4_VARY + ["conv_share", "kS_fixed", "hold_premium"],
                             {"conv_share": tuple(sc["cbc_aggregate"])}, ("forced_twd", "hold_usdt")),
        "F2_sme_assumed": (EXP4_VARY + ["conv_share", "kS_fixed", "hold_premium"],
                           {"conv_share": tuple(sc["sme_assumed"])}, ("forced_twd", "hold_usdt")),
    }


def mid_params(cfg, fam_overrides):
    p = pid.base_params(cfg, "mid")
    for k, (lo, hi) in fam_overrides.items():
        p[k] = (lo + hi) / 2 if k == "conv_share" else lo if lo == hi else p[k]
    return p


def plot_family(name, V, e, grid, modes, path, p_mid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = pid._vec(V)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    colors = {"W": "#7f7f7f", "S": "#d62728", "G": "#1f4e79"}
    labels = {"W": "bank wire (SWIFT)", "S": "self via exchange (USDT)", "G": "bank compliance gateway"}
    for r in ("W", "S", "G"):
        C = np.vstack([np.broadcast_to(cm.cost(r, grid[None, :], P, e, m), (len(V), grid.size)) for m in modes])
        pct_lo, pct_hi = C.min(axis=0) / grid * 100, C.max(axis=0) / grid * 100
        ax.fill_between(grid, pct_lo, pct_hi, color=colors[r], alpha=0.18, lw=0)
        ax.plot(grid, cm.cost(r, grid, p_mid, e, modes[0]) / grid * 100, color=colors[r], lw=1.4, label=labels[r])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("receipt amount (USD)")
    ax.set_ylabel("end-to-end cost (% of amount)")
    ax.set_title(f"{name}: identified cost bands (vertex min-max) and mid", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = B.parser(__doc__)
    args = ap.parse_args()
    B.init(args)
    cfg = paths.load_json(paths.CONFIG / "cost_params.json")
    e = cfg["exchange_rate"]["value"]
    lo, hi = cfg["amount_grid_usd"]
    grid = np.unique(np.round(np.geomspace(lo, hi, 600), 2))
    od = paths.out_dir("moduleB")
    man = Manifest("b02_partial_id")
    man.add_input(paths.CONFIG / "cost_params.json")
    rank_rows, summary, bk_rows = [], {}, []
    for fam, (vary, ov, modes) in families(cfg).items():
        V = pid.vertices(cfg, vary, overrides=ov)
        for k, (a, b) in ov.items():  # 固定為單點者
            if a == b:
                V[k] = a
        summary[fam] = {"n_vertices": int(len(V) * len(modes)), "vary": vary, "overrides": ov,
                        "modes": list(modes), "pairs": {}}
        p_mid = mid_params(cfg, ov)
        for r1, r2 in PAIRS:
            tab = pid.diff_bounds(r1, r2, V, e, grid, modes)
            tab.insert(0, "pair", f"{r1}_vs_{r2}")
            tab.insert(0, "family", fam)
            rank_rows.append(tab)
            c_mid = cm.crossover(r1, r2, p_mid, e, modes[0])
            summary[fam]["pairs"][f"{r1}_vs_{r2}"] = {
                "regions": pid.ranking_regions(tab),
                "crossover_identified_set": pid.identified_intervals(tab),
                "mid_crossover_usd": None if np.isnan(c_mid["A_star"]) else float(c_mid["A_star"]),
                "mid_status": str(c_mid["status"]),
            }
        if fam != "F0_exp4_box":
            vb = V.drop(columns=["kS_fixed"])
            bk = pid.breakdown_kappa(vb.assign(kS_fixed=0.0), e, [1000, 5000, 10000, 20000, 50000, 100000], modes)
            bk.insert(0, "family", fam)
            bk["kappa_star_mid"] = [float(cm.cost_G(A, {**p_mid, "kS_fixed": 0}, e)
                                          - cm.cost_S(A, {**p_mid, "kS_fixed": 0}, e, modes[0]))
                                    for A in bk["A_usd"]]
            bk["kS_fixed_box_high"] = cfg["params"]["kS_fixed"]["high"]
            bk_rows.append(bk)
        plot_family(fam, V, e, grid, modes, od / f"fig_pid_{fam}.png", p_mid)
        B.log("INFO", f"{fam}: {summary[fam]['n_vertices']} 個頂點；G vs S 交叉點識別集合 "
                      f"{summary[fam]['pairs']['G_vs_S']['crossover_identified_set']}")
    # F3：以 a06 掛單簿取樣之金額別滑價取代假設區間（檔案存在時才執行）
    sfile = B.processed_dir() / "slippage_by_amount.csv"
    if sfile.exists():
        sl = pd.read_csv(sfile)
        g = sl.groupby("usd").agg(lo=("5%", "min"), hi=("95%", "max")).reset_index().dropna()
        if len(g) >= 2:
            man.add_input(sfile)
            vary, ov, modes = families(cfg)["F1_cbc_aggregate"]
            vary = [v for v in vary if v != "slippage"]
            V = pid.vertices(cfg, vary, overrides=ov)
            lg = np.log(g["usd"].to_numpy())
            inside = (grid >= g["usd"].min()) & (grid <= g["usd"].max())
            slo = np.where(inside, np.interp(np.log(grid), lg, g["lo"].clip(lower=0)), np.nan)
            shi = np.where(inside, np.interp(np.log(grid), lg, g["hi"].clip(lower=0)), np.nan)
            summary["F3_empirical_slippage"] = {"slippage_source": str(sfile), "base_family": "F1_cbc_aggregate",
                                                "pairs": {}}
            for r1, r2 in PAIRS:
                tab = pid.diff_bounds_amount_slippage(r1, r2, V, e, grid, slo, shi, modes)
                tab.insert(0, "pair", f"{r1}_vs_{r2}")
                tab.insert(0, "family", "F3_empirical_slippage")
                rank_rows.append(tab)
                summary["F3_empirical_slippage"]["pairs"][f"{r1}_vs_{r2}"] = {
                    "regions": pid.ranking_regions(tab), "crossover_identified_set": pid.identified_intervals(tab)}
            B.log("INFO", f"F3（實測滑價）完成，滑價取樣 {len(g)} 個金額級距")
    else:
        B.log("WARN", "未找到 slippage_by_amount.csv：F3（實測滑價）未執行；請先跑 a06_sample_orderbook.py")
    man.add_output(paths.write_csv(od / "pid_rankings.csv", pd.concat(rank_rows, ignore_index=True)))
    man.add_output(paths.write_json(od / "pid_summary.json", summary))
    man.add_output(paths.write_csv(od / "breakdown_kappa.csv", pd.concat(bk_rows, ignore_index=True)))

    # 銀行端界限
    A = cfg["typical_amount_usd"]["value"]
    ai = cfg["ai_reduction"]
    deltas = {"break_lower(δ=0)": ai["break_lower"], "ci_low": ai["ci95_block"][0], "point": ai["point"],
              "ci_high": ai["ci95_block"][1]}
    bank_rows = []
    for scen, rng in cfg["conv_share_anchor"]["scenarios"].items():
        V = pid.vertices(cfg, BANK_VARY + ["conv_share"], overrides={"conv_share": tuple(rng)})
        for lab, dlt in deltas.items():
            b = pid.bank_bounds(V, e, A, dlt)
            bank_rows.append({"conv_share_scenario": scen, "delta_label": lab, **b})
    bt = pd.DataFrame(bank_rows)
    man.add_output(paths.write_csv(od / "bank_bounds.csv", bt))
    man.save()
    B.log("PASS", f"部分識別完成：{od}")


if __name__ == "__main__":
    main()

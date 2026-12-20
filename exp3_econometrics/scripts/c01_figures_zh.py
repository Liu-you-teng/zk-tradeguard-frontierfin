#!/usr/bin/env python3
"""C01 書面報告用中文標籤圖（不改任何數值，只重繪既有結果）。

圖 1：F1 參數族下三條路徑的成本帶（頂點最小～最大）與中值線——與 B02 的 fig_pid_F1_cbc_aggregate.png
      使用同一組頂點與同一成本函數（直接呼叫 b02 的 families／mid_params）。
圖 2：收匯捕捉率之 Sun–Abraham 交互加權事件研究（主規格），讀取 moduleA/iw_all.csv，誤差線為 CR1 之 95% 信賴區間。
圖 3：兩家交易所賣出 USDT 之滑價（中位數與 5%–95% 分位），讀取 data/processed/slippage_by_amount.csv（存在時才畫）。
輸出：outputs/exp3/figures_zh/fig1_cost_bands_F1.png、fig2_event_study.png、fig3_slippage.png
需要系統中文字型（Noto Sans CJK TC／Noto Serif CJK TC／Microsoft JhengHei 任一）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _bootstrap as B
import b02_partial_id as b02
from exp3 import costmodel as cm
from exp3 import paths
from exp3 import partial_id as pid
from exp3.manifest import Manifest

ZH_FONTS = ["Noto Sans CJK TC", "Noto Serif CJK TC", "Microsoft JhengHei", "PingFang TC", "Noto Sans CJK JP"]


def setup_font(plt):
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ZH_FONTS:
        if f in have:
            plt.rcParams["font.family"] = f
            plt.rcParams["axes.unicode_minus"] = False
            return f
    B.log("WARN", "找不到中文字型，圖中文字可能顯示為方框")
    return None


def fig_cost_bands(plt, cfg, od):
    e = cfg["exchange_rate"]["value"]
    lo, hi = cfg["amount_grid_usd"]
    grid = np.unique(np.round(np.geomspace(lo, hi, 600), 2))
    vary, ov, modes = b02.families(cfg)["F1_cbc_aggregate"]
    V = pid.vertices(cfg, vary, overrides=ov)
    for k, (a, b) in ov.items():
        if a == b:
            V[k] = a
    p_mid = b02.mid_params(cfg, ov)
    P = pid._vec(V)
    fig, ax = plt.subplots(figsize=(6.6, 3.5), dpi=200)
    colors = {"W": "#6b6b6b", "S": "#c0392b", "G": "#1f4e79"}
    labels = {"W": "電匯（W）", "S": "出口商自行經交易所換匯（S）", "G": "銀行合規通道（G）"}
    for r in ("W", "S", "G"):
        C = np.vstack([np.broadcast_to(cm.cost(r, grid[None, :], P, e, m), (len(V), grid.size)) for m in modes])
        ax.fill_between(grid, C.min(axis=0) / grid * 100, C.max(axis=0) / grid * 100, color=colors[r], alpha=0.16, lw=0)
        ax.plot(grid, cm.cost(r, grid, p_mid, e, modes[0]) / grid * 100, color=colors[r], lw=1.4, label=labels[r])
    ax.axvline(6066.97, color="#1f4e79", lw=0.8, ls=":")
    ax.text(6066.97 * 1.08, 30, "6,067 美元", color="#1f4e79", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("貨款金額（美元，對數刻度）", fontsize=8.5)
    ax.set_ylabel("端到端成本占貨款（%，對數刻度）", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    fig.tight_layout()
    p = od / "fig1_cost_bands_F1.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_event(plt, od):
    src = paths.out_dir("moduleA") / "iw_all.csv"
    d = pd.read_csv(src)
    d = d[(d["spec"] == "main") & (d["y"] == "y_log_capture") & (d["label"] == "main")].copy()
    d["bin"] = d["bin"].astype(int)
    if -1 not in set(d["bin"]):
        d = pd.concat([d, pd.DataFrame({"bin": [-1], "iw_coef": [0.0], "se_cr1": [0.0]})])
    d = d.sort_values("bin")
    d.loc[d["bin"] == -1, ["iw_coef", "se_cr1"]] = 0.0
    fig, ax = plt.subplots(figsize=(6.6, 3.0), dpi=200)
    ci = 1.96 * d["se_cr1"].fillna(0)
    pre = d["bin"] < 0
    ax.errorbar(d.loc[pre, "bin"], d.loc[pre, "iw_coef"], yerr=ci[pre], fmt="o", color="#6b6b6b", ms=4, capsize=3, lw=1)
    ax.errorbar(d.loc[~pre, "bin"], d.loc[~pre, "iw_coef"], yerr=ci[~pre], fmt="o", color="#1f4e79", ms=4, capsize=3, lw=1)
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(-0.5, color="#999999", lw=0.6, ls="--")
    ax.set_xticks(range(-6, 3))
    ax.set_xlabel("相對處理年（ℓ；ℓ = −1 為基準）", fontsize=8.5)
    ax.set_ylabel(r"$\ln$（捕捉率）之事件研究係數", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    p = od / "fig2_event_study.png"
    fig.savefig(p)
    plt.close(fig)
    return p, src


def fig_slippage(plt, od):
    src = B.processed_dir() / "slippage_by_amount.csv"
    if not src.exists():
        return None, None
    s = pd.read_csv(src)
    fig, ax = plt.subplots(figsize=(6.6, 2.9), dpi=200)
    sty = {"MAX": ("#1f4e79", "o", 0.97), "BitoPro": ("#c0392b", "s", 1.03)}
    for ex, g in s.groupby("exchange"):
        g = g.dropna(subset=["50%"]).sort_values("usd")
        c, m, sh = sty.get(ex, ("#333333", "^", 1.0))
        x = g["usd"] * sh
        y = g["50%"] * 1e4
        ax.errorbar(x, y, yerr=[y - g["5%"] * 1e4, g["95%"] * 1e4 - y], fmt=m + "-", color=c, ms=3.5, capsize=2.5, lw=1,
                    label=ex)
    ax.set_xscale("log")
    ax.set_xlabel("賣出金額（美元，對數刻度）", fontsize=8.5)
    ax.set_ylabel("滑價（基點；中位數與 5%–95% 分位）", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(True, lw=0.3, alpha=0.5)
    fig.tight_layout()
    p = od / "fig3_slippage.png"
    fig.savefig(p)
    plt.close(fig)
    return p, src


def main():
    ap = B.parser(__doc__)
    args = ap.parse_args()
    B.init(args)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    font = setup_font(plt)
    cfg = paths.load_json(paths.CONFIG / "cost_params.json")
    od = paths.out_dir("figures_zh")
    man = Manifest("c01_figures_zh")
    man.add_input(paths.CONFIG / "cost_params.json")
    man.add_output(fig_cost_bands(plt, cfg, od))
    p, src = fig_event(plt, od)
    man.add_input(src)
    man.add_output(p)
    p, src = fig_slippage(plt, od)
    if p is not None:
        man.add_input(src)
        man.add_output(p)
    man.save()
    B.log("PASS", f"中文圖完成（字型：{font}）：{od}")


if __name__ == "__main__":
    main()

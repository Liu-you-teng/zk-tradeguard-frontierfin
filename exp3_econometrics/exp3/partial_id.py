"""全成本排序與交叉點之部分識別（Manski 式界限）。

關鍵性質：成本差 D(A; θ) = c_r1(A; θ) − c_r2(A; θ) 對每個參數皆為多重線性（每項中各參數次方 <= 1），
因此在參數盒 Θ = Π[low_j, high_j] 上，D(A; ·) 的最小值與最大值必出現在頂點。
於是對每個金額 A：
  max_θ D(A) < 0 ⇒ r1 對所有 θ ∈ Θ 都較便宜（排序被識別）
  min_θ D(A) > 0 ⇒ r2 對所有 θ 都較便宜
  否則排序不被識別；所有「不被識別」金額的集合即交叉點的識別集合。
銀行每筆邊際貢獻同為多重線性，故損益兩平筆數 N* 的界限亦由頂點給出（邊際 > 0 時）。
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import costmodel as cm


def base_params(cfg: dict, level: str = "mid") -> dict:
    p = {k: float(v[level]) for k, v in cfg["params"].items()}
    return p


def vertices(cfg: dict, vary: list[str], overrides: dict | None = None,
             fixed_level: str = "mid") -> pd.DataFrame:
    """參數盒頂點。overrides: {name: (lo, hi)} 以覆寫 config 的 low/high（例如 φ 情境）。"""
    overrides = overrides or {}
    base = base_params(cfg, fixed_level)
    rng = []
    for v in vary:
        lo, hi = overrides.get(v, (cfg["params"][v]["low"], cfg["params"][v]["high"]))
        rng.append(sorted({float(lo), float(hi)}))
    rows = []
    for combo in itertools.product(*rng):
        p = dict(base)
        p.update(dict(zip(vary, combo)))
        rows.append(p)
    return pd.DataFrame(rows)


def _vec(df: pd.DataFrame) -> dict:
    return {c: df[c].to_numpy()[:, None] for c in df.columns}


def diff_bounds(r1: str, r2: str, V: pd.DataFrame, e: float, grid: np.ndarray,
                modes=("forced_twd",), gw_fee_twd=None) -> pd.DataFrame:
    P = _vec(V)
    A = grid[None, :]
    Ds = []
    for mode in modes:
        D = cm.cost(r1, A, P, e, mode, gw_fee_twd) - cm.cost(r2, A, P, e, mode, gw_fee_twd)
        Ds.append(np.broadcast_to(D, (len(V), grid.size)))
    D = np.vstack(Ds)
    out = pd.DataFrame({"A_usd": grid, "D_min": D.min(axis=0), "D_max": D.max(axis=0)})
    out["ranking"] = np.where(out["D_max"] < 0, f"{r1}_cheaper",
                              np.where(out["D_min"] > 0, f"{r2}_cheaper", "not_identified"))
    return out


def diff_bounds_amount_slippage(r1: str, r2: str, V: pd.DataFrame, e: float, grid: np.ndarray,
                                slip_lo: np.ndarray, slip_hi: np.ndarray, modes=("forced_twd",)) -> pd.DataFrame:
    """滑價隨金額變動（來自掛單簿取樣）：對每個金額 A，滑價取 [slip_lo(A), slip_hi(A)] 兩端點與其他頂點組合。"""
    out = []
    for A, lo, hi in zip(grid, slip_lo, slip_hi):
        if np.isnan(lo) or np.isnan(hi):
            out.append({"A_usd": A, "D_min": np.nan, "D_max": np.nan, "ranking": "no_depth_data"})
            continue
        Ds = []
        for s in (lo, hi):
            P = _vec(V.assign(slippage=s))
            for mode in modes:
                d = cm.cost(r1, A, P, e, mode) - cm.cost(r2, A, P, e, mode)
                Ds.append(np.ravel(np.broadcast_to(d, (len(V), 1))))
        D = np.concatenate(Ds)
        rk = f"{r1}_cheaper" if D.max() < 0 else (f"{r2}_cheaper" if D.min() > 0 else "not_identified")
        out.append({"A_usd": A, "D_min": D.min(), "D_max": D.max(), "ranking": rk})
    return pd.DataFrame(out)


def identified_intervals(tab: pd.DataFrame, label="not_identified") -> list[tuple[float, float]]:
    m = (tab["ranking"] == label).to_numpy()
    A = tab["A_usd"].to_numpy()
    out, start = [], None
    for i, flag in enumerate(m):
        if flag and start is None:
            start = A[i]
        if (not flag or i == len(m) - 1) and start is not None:
            end = A[i] if flag else A[i - 1]
            out.append((float(start), float(end)))
            start = None
    return out


def ranking_regions(tab: pd.DataFrame) -> list[dict]:
    regs, cur, start = [], None, None
    for a, r in zip(tab["A_usd"], tab["ranking"]):
        if r != cur:
            if cur is not None:
                regs.append({"ranking": cur, "from_usd": start, "to_usd": prev})
            cur, start = r, a
        prev = a
    regs.append({"ranking": cur, "from_usd": start, "to_usd": prev})
    return regs


def breakdown_kappa(V: pd.DataFrame, e: float, amounts, modes=("forced_twd", "hold_usdt")) -> pd.DataFrame:
    """出口商自行路徑（S）需額外承擔多少固定摩擦 κ（美元／筆），通道（G）才在所有 θ 下都較便宜？

    κ*(A) = max_θ [c_G(A) − c_S(A; κ=0)]；κ > κ*(A) ⇒ 排序 G<S 被識別。同時回報 mid 值。
    """
    V0 = V.copy()
    V0["kS_fixed"] = 0.0
    P = _vec(V0)
    rows = []
    for A in amounts:
        vals = []
        for mode in modes:
            d = cm.cost_G(A, P, e) - cm.cost_S(A, P, e, mode)
            vals.append(np.ravel(d))
        vals = np.concatenate(vals)
        rows.append({"A_usd": A, "kappa_star_sharp": float(vals.max()),
                     "kappa_star_min": float(vals.min())})
    return pd.DataFrame(rows)


def bank_bounds(V: pd.DataFrame, e: float, A: float, delta: float) -> dict:
    """銀行每筆邊際與 N* 的頂點界限（review_rate = review_rate_rule × (1 − δ)）。"""
    P = _vec(V)
    rr = P["review_rate_rule"] * (1.0 - delta)
    ue = cm.bank_unit_economics(A, P, e, rr)
    margin = np.ravel(ue["margin"])
    F = np.ravel(P["fixed_cost_twd"]) if "fixed_cost_twd" in P else np.full(margin.size, np.nan)
    n = cm.breakeven_monthly(F, margin)
    return {"delta": delta, "margin_min": float(margin.min()), "margin_max": float(margin.max()),
            "N_star_min": float(np.min(n)), "N_star_max": float(np.max(n)),
            "share_vertices_nonpositive_margin": float(np.mean(margin <= 0))}

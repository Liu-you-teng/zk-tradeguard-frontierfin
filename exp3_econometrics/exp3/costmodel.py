"""三條收款路徑之端到端全成本（美元／筆），以及銀行端損益。

W 電匯：  匯出費 + 中間行扣費 + 解款費/e + h·φ·A + 在途利息 r·d/365·A
S 自行經 VASP 收穩定幣：
          買方入金(b0 + b1·A) + 鏈上轉帳費 + (賣出費 + 滑價)·φ·A + 出金/e
          + 留存部分（1−φ）：
              forced_twd：交易所只能換臺幣，再向銀行買回美元 → (賣出費 + 滑價 + h)·(1−φ)·A
              hold_usdt ：留 USDT 不換 → 風險溢酬 π·(1−φ)·A
          + 出口商自身合規／申報時間成本 κ0 + κ1·A
G 銀行合規通道承接穩定幣（ZK-TradeGuard 情境）：
          買方入金 + L2 費 + 通道費/e + h·φ·A

φ（收款當下結售臺幣比例）＝ 1 時，與 exp4_robustness/run_exp4_cost_model.py 完全相同。
所有函式皆接受純量或 numpy 陣列（向量化給蒙地卡羅使用）。
"""
from __future__ import annotations

import numpy as np

ROUTES = ("W", "S", "G")
ROUTE_NAMES = {"W": "銀行電匯", "S": "自行經交易所收穩定幣", "G": "銀行合規通道承接穩定幣"}


def cost_W(A, p, e):
    return (p["wire_send"] + p["wire_interm"] + p["wire_recv_twd"] / e
            + p["half_spread"] * p["conv_share"] * A
            + p["float_rate"] * p["wire_days"] / 365.0 * A)


def cost_S(A, p, e, mode="forced_twd"):
    phi = p["conv_share"]
    base = (p["onramp_fixed"] + p["onramp_rate"] * A + p["chain_fee"]
            + (p["vasp_sell"] + p["slippage"]) * phi * A + p["withdraw_twd"] / e
            + p.get("kS_fixed", 0.0) + p.get("kS_rate", 0.0) * A)
    if mode == "forced_twd":
        keep = (p["vasp_sell"] + p["slippage"] + p["half_spread"]) * (1 - phi) * A
    elif mode == "hold_usdt":
        keep = p.get("hold_premium", 0.0) * (1 - phi) * A
    else:
        raise ValueError(mode)
    return base + keep


def cost_G(A, p, e, gw_fee_twd=None):
    fee = p["gw_fee_twd"] if gw_fee_twd is None else gw_fee_twd
    return (p["onramp_fixed"] + p["onramp_rate"] * A + p["l2_fee"] + fee / e
            + p["half_spread"] * p["conv_share"] * A)


def cost(route, A, p, e, mode="forced_twd", gw_fee_twd=None):
    if route == "W":
        return cost_W(A, p, e)
    if route == "S":
        return cost_S(A, p, e, mode)
    if route == "G":
        return cost_G(A, p, e, gw_fee_twd)
    raise ValueError(route)


def linear_coeffs(route, p, e, mode="forced_twd", gw_fee_twd=None):
    """成本為 A 的仿射函數：回傳 (截距, 斜率)。"""
    c0 = cost(route, 0.0, p, e, mode, gw_fee_twd)
    c1 = cost(route, 1.0, p, e, mode, gw_fee_twd) - c0
    return c0, c1


def crossover(r1, r2, p, e, mode="forced_twd", gw_fee_twd=None, amin=100.0, amax=1e6):
    """cost_r1(A) = cost_r2(A) 之解；回傳 dict：A*（若在 [amin, amax] 內）與 r1 較便宜的區間方向。

    因兩者皆為 A 的仿射函數，交叉點唯一：A* = (a2 − a1)/(b1 − b2)。
    cheaper_below=True 表示 A < A* 時 r1 較便宜。
    """
    a1, b1 = linear_coeffs(r1, p, e, mode, gw_fee_twd)
    a2, b2 = linear_coeffs(r2, p, e, mode, gw_fee_twd)
    db = np.asarray(b1 - b2, dtype=float)
    da = np.asarray(a2 - a1, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        astar = np.where(np.abs(db) > 1e-15, da / db, np.nan)
    # r1 − r2 在 amin 處的符號
    d_lo = (a1 - a2) + (b1 - b2) * amin
    d_hi = (a1 - a2) + (b1 - b2) * amax
    inside = (astar >= amin) & (astar <= amax)
    status = np.where(inside, "crossover",
                      np.where((d_lo <= 0) & (d_hi <= 0), f"{r1}_cheaper_all",
                               np.where((d_lo >= 0) & (d_hi >= 0), f"{r2}_cheaper_all", "edge")))
    cheaper_below = d_lo < 0
    return {"A_star": np.where(inside, astar, np.nan), "status": status, "r1_cheaper_below": cheaper_below}


# ---------- 兆豐公布之顯性費率（臺北付臺幣、目的地收當地貨幣） ----------

def mega_swift_twd(A_usd, e):
    """郵電費 NT$300 + 匯費 0.05%（最低 NT$120、最高 NT$800）。"""
    fee = np.clip(0.0005 * np.asarray(A_usd) * e, 120.0, 800.0)
    return 300.0 + fee


def mega_crossover(e, include_fixed_2usdt=True):
    """解 SWIFT 顯性費 = USDT 顯性費（2 USDT + 0.2%，或只計 0.2%）。以二分法處理分段費率。"""
    from scipy.optimize import brentq

    def f(A):
        usdt = (2.0 if include_fixed_2usdt else 0.0) + 0.002 * A
        return mega_swift_twd(A, e) / e - usdt

    return float(brentq(f, 1.0, 1e6))


# ---------- 銀行端（G 路徑）損益 ----------

def bank_unit_economics(A, p, e, review_rate, gw_fee_twd=None):
    """每筆收入與變動成本（新臺幣）。收入＝通道費＋結售臺幣部分之匯差＋留存外幣之存款利差。"""
    fee = p["gw_fee_twd"] if gw_fee_twd is None else gw_fee_twd
    phi = p["conv_share"]
    fx_income = p["half_spread"] * phi * A * e
    dep_income = p.get("dep_margin", 0.0) * p.get("hold_days", 0.0) / 365.0 * (1 - phi) * A * e
    rev = fee + fx_income + dep_income
    c_rev = p.get("review_cost_twd", p.get("fin_wage_hour", 0.0) * p.get("review_hours", 0.0))
    var = review_rate * c_rev + p["infra_twd"] + p["l2_fee"] * e
    return {"revenue": rev, "fee": fee, "fx_income": fx_income, "dep_income": dep_income,
            "var_cost": var, "margin": rev - var}


def breakeven_monthly(fixed_cost_twd, margin_twd):
    """每月損益兩平筆數 N* = 年固定成本/12 ÷ 每筆邊際貢獻（無條件進位）；邊際 <= 0 時為 inf。"""
    m = np.asarray(margin_twd, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.where(m > 0, np.ceil(fixed_cost_twd / 12.0 / m), np.inf)
    return n


def zero_profit_fee(A, p, e, review_rate, n_monthly, fixed_cost_twd):
    """在月交易量 N 下讓銀行損益兩平的通道費（新臺幣）：變動成本 + 固定成本分攤 − 匯差與存款收入（下限 0）。"""
    ue = bank_unit_economics(A, p, e, review_rate, gw_fee_twd=0.0)
    fee = ue["var_cost"] + fixed_cost_twd / 12.0 / n_monthly - ue["fx_income"] - ue["dep_income"]
    return np.maximum(fee, 0.0)

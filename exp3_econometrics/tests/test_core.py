"""exp3 單元測試（pytest）。全部使用合成資料或文件參考值，不需網路。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp3 import costmodel as cm  # noqa: E402
from exp3 import partial_id as pid  # noqa: E402
from exp3 import paths  # noqa: E402
from exp3.eventstudy import post_att_row, sun_abraham, static_twfe  # noqa: E402
from exp3.fe import PanelFE  # noqa: E402
from exp3.periods import (classify_cumulative, parse_number, parse_period,  # noqa: E402
                          ytd_to_monthly)


# ---------------- 期間與累計 ----------------
@pytest.mark.parametrize("raw,exp", [
    ("115年10月", (2026, 10)), ("115年10月份", (2026, 10)), ("115年1-10月", (2026, 10)),
    ("11510", (2026, 10)), ("115/10", (2026, 10)), ("115-1", (2026, 1)), ("9912", (2010, 12)),
    ("2026-10", (2026, 10)), ("202610", (2026, 10)), ("2026M10", (2026, 10)), ("１１５年１０月", (2026, 10)),
])
def test_parse_month(raw, exp):
    p = parse_period(raw)
    assert p["freq"] == "M" and (p["year"], p["month"]) == exp


@pytest.mark.parametrize("raw,y", [("114年", 2025), ("114", 2025), ("2025", 2025), ("99年", 2010)])
def test_parse_year(raw, y):
    p = parse_period(raw)
    assert p["freq"] == "A" and p["year"] == y


def test_parse_bad_and_numbers():
    assert parse_period("合計") is None and parse_period("115年13月") is None
    assert parse_number("1,234.5") == 1234.5 and np.isnan(parse_number("-")) and parse_number("(3)") == -3


def test_ytd_to_monthly_and_gap():
    long = pd.DataFrame({"series": "A", "freq": "M", "year": 2025, "month": [1, 2, 3, 5],
                         "value": [10.0, 25.0, 30.0, 52.0]})
    m = ytd_to_monthly(long).set_index("month")
    assert m.loc[1, "flow"] == 10 and m.loc[2, "flow"] == 15 and m.loc[3, "flow"] == 5
    assert np.isnan(m.loc[5, "flow"]) and m.loc[5, "flag"] == "prev_month_missing"
    cls = classify_cumulative(long)
    assert bool(cls["is_cumulative"].iloc[0])


# ---------------- 固定效果 OLS vs statsmodels ----------------
def _panel(seed=1, G=25, T=40, tau=0.0, het=False):
    rng = np.random.default_rng(seed)
    rows = []
    E = {g: (rng.integers(15, 30) if g < 10 else np.nan) for g in range(G)}
    gam = rng.normal(0, 0.3, T)
    for g in range(G):
        a = rng.normal(0, 1)
        u = 0
        for t in range(T):
            u = 0.4 * u + rng.normal(0, 0.2)
            D = (not np.isnan(E[g])) and t >= E[g]
            eff = 0.0
            if D:
                eff = tau * (1 + (t - E[g]) / 5 if het else 1)
            x = rng.normal()
            rows.append({"iso3": f"c{g:02d}", "t": t, "E": E[g], "x": x,
                         "y": a + gam[t] + 0.5 * x + eff + u, "D": float(D), "eff": eff})
    return pd.DataFrame(rows)


def test_fe_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    d = _panel()
    m = PanelFE(d, "y", ["D", "x"], unit="iso3", time="t")
    r = m.fit()
    X = pd.get_dummies(d[["iso3", "t"]].astype(str), drop_first=True).astype(float)
    X = pd.concat([d[["D", "x"]], X], axis=1)
    X = sm.add_constant(X)
    fit = sm.OLS(d["y"], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["iso3"])[0]})
    assert np.allclose(r.coef[["D", "x"]].to_numpy(), fit.params[["D", "x"]].to_numpy(), atol=1e-10)
    # statsmodels 的 K 含個體虛擬變數；換算 dof 後 SE 應一致
    N, Ksm, G = len(d), X.shape[1], d["iso3"].nunique()
    K_ours = m.K
    ratio = np.sqrt(((N - 1) / (N - Ksm)) / ((N - 1) / (N - K_ours)))
    assert np.allclose(r.se[["D", "x"]].to_numpy() * ratio, fit.bse[["D", "x"]].to_numpy(), rtol=1e-8)


def test_wcr_size_under_null():
    """虛無假設成立時，WCR 於 10% 顯著水準的拒絕率應接近 10%（寬鬆界限避免模擬雜訊）。"""
    rej = []
    for s in range(60):
        d = _panel(seed=100 + s, tau=0.0)
        m = PanelFE(d, "y", ["D", "x"], unit="iso3", time="t")
        m.fit()
        rej.append(m.wcr_bootstrap([{"D": 1.0}], B=199, seed=s)["p_wcr"] < 0.10)
    assert 0.02 <= np.mean(rej) <= 0.22


def test_wcr_power():
    d = _panel(seed=9, tau=0.4)
    m = PanelFE(d, "y", ["D", "x"], unit="iso3", time="t")
    m.fit()
    assert m.wcr_bootstrap([{"D": 1.0}], B=399, seed=1)["p_wcr"] < 0.05


def test_sun_abraham_recovers_dynamic_effect():
    d = _panel(seed=4, G=40, T=60, tau=0.3, het=True)
    m, iw, info = sun_abraham(d, "y", bin_width=1, bmin=-6, bmax=6, controls=["x"])
    post = iw[iw["bin"] >= 0].set_index("bin")["iw_coef"]
    truth = {b: 0.3 * (1 + b / 5) for b in post.index}
    err = np.array([post[b] - truth[b] for b in post.index])
    assert np.abs(err).mean() < 0.08
    pre = iw[(iw["bin"] <= -2)]["iw_coef"]
    assert np.abs(pre).mean() < 0.08
    att = m.lincom(post_att_row(info["meta"]))["est"]
    assert att > 0.3


# ---------------- 成本模型與部分識別 ----------------
def _cfg():
    return paths.load_json(paths.CONFIG / "cost_params.json")


def test_exp4_reproduction_mid():
    cfg = _cfg()
    p = {**pid.base_params(cfg, "mid"), "kS_fixed": 0, "hold_premium": 0, "conv_share": 1.0}
    e = cfg["exchange_rate"]["value"]
    assert abs(cm.cost("W", 20000, p, e) - 110.46) < 0.01
    assert abs(cm.cost("S", 20000, p, e) - 55.11) < 0.01
    assert abs(cm.cost("G", 20000, p, e) - 49.16) < 0.01
    assert abs(float(cm.crossover("G", "S", p, e)["A_star"]) - 10079.96) < 0.05


def test_mega_crossover():
    assert abs(cm.mega_crossover(30, True) - 6000) < 1e-6
    assert abs(cm.mega_crossover(30, False) - 7000) < 1e-6


def test_vertex_bounds_contain_interior_draws():
    """多重線性 ⇒ 內點的成本差必落在頂點界限內。"""
    cfg = _cfg()
    e = cfg["exchange_rate"]["value"]
    vary = ["wire_send", "half_spread", "vasp_sell", "slippage", "conv_share", "kS_fixed", "hold_premium"]
    V = pid.vertices(cfg, vary, overrides={"conv_share": (0.02, 1.0)})
    grid = np.array([500.0, 5000.0, 50000.0, 500000.0])
    tab = pid.diff_bounds("G", "S", V, e, grid, modes=("forced_twd", "hold_usdt"))
    rng = np.random.default_rng(0)
    base = pid.base_params(cfg, "mid")
    for _ in range(300):
        p = dict(base)
        for v in vary:
            lo, hi = (0.02, 1.0) if v == "conv_share" else (cfg["params"][v]["low"], cfg["params"][v]["high"])
            p[v] = rng.uniform(lo, hi)
        for mode in ("forced_twd", "hold_usdt"):
            D = cm.cost("G", grid, p, e, mode) - cm.cost("S", grid, p, e, mode)
            assert np.all(D >= tab["D_min"].to_numpy() - 1e-9) and np.all(D <= tab["D_max"].to_numpy() + 1e-9)


def test_guard_blocks_outside_writes(tmp_path):
    with pytest.raises(PermissionError):
        paths.guard(paths.ROOT / "exp4_robustness" / "should_not_write.csv")


def test_mof_u2010_layout(tmp_path):
    """財政部統計處 u2010ex.csv 版面：標題自帶單位、年列與月列交錯、『累計至』列、(千元) 後綴。數字為合成。"""
    import pandas as pd
    from exp3.customs import read_customs
    from exp3 import paths
    cmap = pd.read_csv(paths.CONFIG / "country_map.csv", dtype=str)
    hdr = "Exports to Country (Unit: US$ Thousand),總計,日本(千元),韓國(千元),美國,卡達(千元),中東(千元)"
    rows = [hdr, "2025年,100,10,20,30,40,50"]
    rows += [f"2025年{m}月,8,1,2,3,4,5" for m in range(1, 13)]
    rows += ["2026年累計至2月,16,2,4,6,8,10", "2026年1月,8,1,2,3,4,5", "2026年2月,8,1,2,3,4,5"]
    f = tmp_path / "u2010ex.csv"
    f.write_bytes(("\n".join(rows) + "\n").encode("cp950"))
    df, rep = read_customs(f, cmap, unit=None, default_flow="export")
    assert rep["declared_unit"] == "USD_thousand"
    assert set(df["iso3"]) == {"JPN", "KOR", "USA", "QAT"}
    assert len(df) == 14 * 4
    assert abs(df.loc[df.iso3 == "USA", "value_usd_mn"].iloc[0] - 0.003) < 1e-12
    assert "2026年累計至2月" in rep["bad_periods"] and "2025年" in rep["bad_periods"]
    import pytest
    with pytest.raises(ValueError):
        read_customs(f, cmap, unit="USD_million", default_flow="export")


def test_dec_ytd_header_hint():
    """央行國別檔每年只有 12 月累計＋最新月累計：無法由資料判斷，需以標題『當年累計』判定為累計。"""
    import pandas as pd
    from exp3.periods import classify_cumulative, ytd_to_monthly
    rows = [{"series": "X", "freq": "M", "year": y, "month": 12, "value": 100.0 + y} for y in range(2018, 2026)]
    rows.append({"series": "X", "freq": "M", "year": 2026, "month": 10, "value": 90.0})
    long = pd.DataFrame(rows)
    c0 = classify_cumulative(long)
    assert not bool(c0.loc[0, "is_cumulative"]) and c0.loc[0, "basis"] == "undetermined"
    c1 = classify_cumulative(long, header_cumulative_keys={"X"})
    assert bool(c1.loc[0, "is_cumulative"]) and c1.loc[0, "basis"] == "header"
    m = ytd_to_monthly(long)
    assert m["flow"].isna().all()                      # 不可把 12 月累計當成 12 月單月值
    assert set(m["ytd"]) == set(long["value"])

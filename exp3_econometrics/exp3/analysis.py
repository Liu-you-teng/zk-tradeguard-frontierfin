"""模組 A 的估計流程（a04 Go/No-Go 與 a05 完整估計共用）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import events
from .eventstudy import (post_att_row, prepare, pretrend_rows, ri_sa_att, ri_static,
                         rm_sensitivity, static_twfe, sun_abraham)

DEFAULTS = {
    "M": {"time": "period", "bin_width": 3, "bmin": -8, "bmax": 4},   # 前 24 個月至後 15 個月，季為一格
    "A": {"time": "year", "bin_width": 1, "bmin": -6, "bmax": 2},
}


def load_panel(path, freq: str) -> pd.DataFrame:
    p = pd.read_csv(path)
    if freq == "M":
        p["period"] = pd.PeriodIndex(p["period"], freq="M")
    else:
        p["year"] = p["year"].astype(int)
    return p


def design(panel: pd.DataFrame, spec: str, freq: str, start=None) -> pd.DataFrame:
    time = DEFAULTS[freq]["time"]
    if start is not None:
        panel = panel[panel[time] >= start]
    a = events.assign(spec, sorted(panel["iso3"].unique()), freq=freq)
    return prepare(panel, a, unit="iso3", time=time)


def treated_summary(d: pd.DataFrame, freq: str) -> dict:
    tr = d.dropna(subset=["E"])
    out = {"n_units": int(d["iso3"].nunique()), "n_treated_units": int(tr["iso3"].nunique()),
           "n_never_treated_units": int(d.loc[d["E"].isna(), "iso3"].nunique()), "cohorts": []}
    for e, g in tr.groupby("E"):
        post = g[g["t"] >= e]["t"].nunique()
        out["cohorts"].append({"cohort_t": int(e), "units": sorted(g["iso3"].unique().tolist()),
                               "n_post_periods": int(post)})
    return out


def run_spec(panel: pd.DataFrame, spec: str, y: str, freq: str, B: int = 9999, n_ri: int = 499,
             controls=None, start=None, seed: int = 20261215, do_ri: bool = True) -> dict:
    d = design(panel, spec, freq, start)
    return run_prepared(d, spec, y, freq, B=B, n_ri=n_ri, controls=controls, seed=seed, do_ri=do_ri)


def placebo_shift(d: pd.DataFrame, shift: int) -> pd.DataFrame:
    """安慰劑時點：處理組只保留真實處理前觀察值，並把首處理期提前 shift 期。"""
    d = d.copy()
    tr = d["E"].notna()
    d = d[~(tr & (d["t"] >= d["E"]))].copy()
    d.loc[d["E"].notna(), "E"] = d.loc[d["E"].notna(), "E"] - shift
    return d


def run_prepared(d: pd.DataFrame, spec: str, y: str, freq: str, B: int = 9999, n_ri: int = 499,
                 controls=None, seed: int = 20261215, do_ri: bool = True) -> dict:
    cfg = DEFAULTS[freq]
    d = d.dropna(subset=[y] + list(controls or []))
    res = {"spec": spec, "y": y, "freq": freq, "controls": list(controls or []),
           "treated": treated_summary(d, freq)}
    # 靜態 TWFE
    try:
        m_s, s = static_twfe(d, y, controls=controls)
        s["wcr"] = m_s.wcr_bootstrap([{"D": 1.0}], B=B, seed=seed)
        res["static_twfe"] = s
    except ValueError as ex:
        res["static_twfe"] = {"error": str(ex)}
        return res
    # Sun–Abraham
    try:
        m, iw, info = sun_abraham(d, y, bin_width=cfg["bin_width"], bmin=cfg["bmin"], bmax=cfg["bmax"],
                                  controls=controls)
    except ValueError as ex:
        res["sun_abraham"] = {"error": str(ex)}
        return res
    meta = info.pop("meta")
    pre = pretrend_rows(meta)
    pre_res = {"n_restrictions": len(pre)}
    if pre:
        pre_res["wald_cr1"] = m.wald(pre)
        pre_res.update({f"wcr_{k}": v for k, v in m.wcr_bootstrap(pre, B=B, seed=seed + 1).items()})
    post = post_att_row(meta)
    att = m.lincom(post) if post else {"est": np.nan, "se_cr1": np.nan}
    if post:
        att["wcr"] = m.wcr_bootstrap([post], B=B, seed=seed + 2)
    sens = rm_sensitivity(iw, att["est"], att["se_cr1"], meta) if post else {}
    res["sun_abraham"] = {"iw": iw.drop(columns=["weights"]).to_dict(orient="records"),
                          "pretrend": pre_res, "att_post": att, "rm_sensitivity": sens, **info}
    if do_ri:
        res["ri_static"] = ri_static(d, y, n_perm=n_ri, seed=seed + 3, controls=controls)
        res["ri_sa_att"] = ri_sa_att(d, y, n_perm=max(99, n_ri // 2), seed=seed + 4, controls=controls,
                                     bin_width=cfg["bin_width"], bmin=cfg["bmin"], bmax=cfg["bmax"])
    return res


def iw_frame(res: dict) -> pd.DataFrame:
    if "sun_abraham" not in res or "iw" not in res["sun_abraham"]:
        return pd.DataFrame()
    df = pd.DataFrame(res["sun_abraham"]["iw"])
    df["spec"], df["y"] = res["spec"], res["y"]
    return df


def plot_event_study(res: dict, path, freq: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["axes.unicode_minus"] = False
    df = iw_frame(res)
    if df.empty:
        return
    bw = DEFAULTS[freq]["bin_width"]
    x = df["bin"] * bw
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    ax.axhline(0, color="#888", lw=0.8)
    ax.axvline(-0.5 * bw, color="#bbb", lw=0.8, ls="--")
    ax.errorbar(x, df["iw_coef"], yerr=1.96 * df["se_cr1"], fmt="o", color="#1f4e79",
                ecolor="#7da7d9", capsize=3, ms=4)
    unit = "months" if freq == "M" else "years"
    ax.set_xlabel(f"time relative to regime in force ({unit}; bin start)")
    ax.set_ylabel("log capture ratio (IW estimate)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

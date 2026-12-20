"""錯開式 DID：靜態 TWFE、Sun & Abraham (2021) 交互作用加權事件研究、隨機化推論。

時間以整數表示（月資料為 Period.ordinal，年資料為西元年）；cohort 為首個受處理期（同尺度）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fe import PanelFE, randomization_inference


def _to_int_time(s: pd.Series) -> pd.Series:
    if isinstance(s.dtype, pd.PeriodDtype):
        return s.map(lambda p: p.ordinal).astype(int)
    return s.astype(int)


def _cohort_int(c) -> float:
    if c is None or (isinstance(c, float) and np.isnan(c)) or c is pd.NA:
        return np.nan
    if isinstance(c, pd.Period):
        return float(c.ordinal)
    try:
        return float(c)
    except (TypeError, ValueError):
        return np.nan


def prepare(panel: pd.DataFrame, assign: pd.DataFrame, unit="iso3", time="period") -> pd.DataFrame:
    d = panel.merge(assign[[unit, "include", "cohort"]], on=unit, how="left")
    d = d[d["include"].fillna(False).astype(bool)].copy()
    d["t"] = _to_int_time(d[time])
    d["E"] = [_cohort_int(c) for c in d["cohort"]]
    return d


def static_twfe(d: pd.DataFrame, y: str, controls=None, unit="iso3") -> tuple[PanelFE, dict]:
    d = d.copy()
    d["D"] = ((~np.isnan(d["E"])) & (d["t"] >= d["E"])).astype(float)
    if d["D"].sum() == 0:
        raise ValueError("無處理後觀察值")
    m = PanelFE(d, y=y, xcols=["D"], unit=unit, time="t", controls=controls)
    r = m.fit()
    return m, {"coef": float(r.coef["D"]), "se_cr1": float(r.se["D"]), "nobs": r.nobs,
               "G": r.n_clusters}


def sun_abraham(d: pd.DataFrame, y: str, bin_width: int = 3, bmin: int = -8, bmax: int = 4,
                controls=None, unit="iso3") -> tuple[PanelFE, pd.DataFrame, dict]:
    """回傳 (模型, 各期 IW 估計表, 中繼資訊)。參考期為 bin −1。處理組超出視窗之觀察值剔除。"""
    d = d.dropna(subset=[y] + list(controls or [])).copy()
    treated = ~np.isnan(d["E"])
    never = d.loc[~treated, unit].nunique()
    info = {"n_never_treated_units": int(never)}
    if never == 0:
        # 無從未處理者：以最後一個世代為對照，剔除其處理後期間
        last = np.nanmax(d["E"])
        info["control"] = f"last_cohort({last})"
        d = d[~((d["E"] == last) & (d["t"] >= last))].copy()
        d.loc[d["E"] == last, "E"] = np.nan
        treated = ~np.isnan(d["E"])
    else:
        info["control"] = "never_treated"
    rel = d["t"] - d["E"]
    d["bin"] = np.floor(rel / bin_width)
    out_win = treated & ((d["bin"] < bmin) | (d["bin"] > bmax))
    d = d[~out_win].copy()
    treated = ~np.isnan(d["E"])
    cohorts = sorted(d.loc[treated, "E"].unique())
    xcols, meta = [], []
    for e in cohorts:
        for b in range(bmin, bmax + 1):
            if b == -1:
                continue
            col = f"D_e{int(e)}_b{b}"
            mask = (d["E"] == e) & (d["bin"] == b)
            n = int(mask.sum())
            if n == 0:
                continue
            d[col] = mask.astype(float)
            xcols.append(col)
            meta.append({"col": col, "cohort": int(e), "bin": b, "n": n})
    if not xcols:
        raise ValueError("事件研究無可估之世代×期別")
    m = PanelFE(d, y=y, xcols=xcols, unit=unit, time="t", controls=controls)
    r = m.fit()
    meta = pd.DataFrame(meta)
    rows = []
    for b, g in meta.groupby("bin"):
        w = g["n"] / g["n"].sum()
        comb = dict(zip(g["col"], w))
        lc = m.lincom(comb)
        rows.append({"bin": int(b), "iw_coef": lc["est"], "se_cr1": lc["se_cr1"],
                     "n_obs": int(g["n"].sum()), "n_cohorts": int(len(g)), "weights": comb})
    iw = pd.DataFrame(rows).sort_values("bin").reset_index(drop=True)
    iw = pd.concat([iw, pd.DataFrame([{"bin": -1, "iw_coef": 0.0, "se_cr1": 0.0, "n_obs": np.nan,
                                       "n_cohorts": np.nan, "weights": {}}])]).sort_values("bin")
    info.update({"cohorts": [int(c) for c in cohorts], "nobs": r.nobs, "G": r.n_clusters,
                 "n_time": r.n_time, "meta": meta})
    return m, iw.reset_index(drop=True), info


def pretrend_rows(meta: pd.DataFrame) -> list[dict]:
    """H0：各前期 IW 係數（bin <= −2，跨世代依觀察數加權）皆 = 0。

    不直接檢定全部世代×前期係數：其個數可能接近群集數 G，群集穩健共變異矩陣秩 <= G−1，
    Wald 統計量會失真。以 IW 前期（個數 = 前期格數）檢定為 Sun & Abraham (2021) 之標準作法。
    """
    rows = []
    for _, g in meta[meta["bin"] <= -2].groupby("bin"):
        w = g["n"] / g["n"].sum()
        rows.append(dict(zip(g["col"], w)))
    return rows


def rm_sensitivity(iw: pd.DataFrame, att_est: float, att_se: float, meta: pd.DataFrame,
                   mbar_grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0), z: float = 1.96) -> dict:
    """平行趨勢偏離之敏感度（相對幅度限制，精神同 Rambachan & Roth 2023 之 Δ^RM，但為簡化保守版）。

    假設：處理後每一期平行趨勢偏離的「期間變動」不超過 M̄ × 前期最大期間變動 D̂。
    偏離自參考期（bin −1）起累積，故第 k 個後期格的偏誤 <= M̄·D̂·(k+1)；
    整體 ATT（後期格依觀察數加權 w_k）偏誤上界 B(M̄) = M̄·D̂·Σ w_k (k+1)。
    穩健區間 = [ATT − B − z·se, ATT + B + z·se]；breakdown M̄* 為區間開始涵蓋 0 的最小 M̄。
    D̂ 以估計值代入（含抽樣誤差，傾向放大 D̂ → 區間偏保守）。非 HonestDiD 之最適推論。
    """
    pre = iw[iw["bin"] <= -1].sort_values("bin")["iw_coef"].to_numpy()
    dhat = float(np.max(np.abs(np.diff(pre)))) if pre.size >= 2 else np.nan
    post = meta[meta["bin"] >= 0].groupby("bin")["n"].sum()
    w = post / post.sum()
    kfac = float((w * (w.index.to_numpy() + 1)).sum())
    rows = []
    for mb in mbar_grid:
        b = mb * dhat * kfac
        rows.append({"Mbar": mb, "bias_bound": b, "ci_lo": att_est - b - z * att_se,
                     "ci_hi": att_est + b + z * att_se})
    margin = abs(att_est) - z * att_se
    mstar = float(margin / (dhat * kfac)) if (margin > 0 and dhat > 0) else 0.0
    return {"D_hat_max_pre_change": dhat, "k_factor": kfac, "grid": rows, "breakdown_Mbar": mstar,
            "note": "簡化保守版相對幅度敏感度分析；M̄*>=1 表示即使後期偏離與前期最大變動同量級，結論仍成立"}


def post_att_row(meta: pd.DataFrame) -> dict:
    """整體處理後 ATT：所有世代×後期（bin >= 0）係數，依觀察數加權平均。"""
    g = meta[meta["bin"] >= 0]
    w = g["n"] / g["n"].sum()
    return dict(zip(g["col"], w))


def permute_cohorts(d_units: pd.DataFrame, rng: np.random.Generator, unit="iso3") -> dict:
    """把各國的首處理期（含「從未」）在國家間隨機重排，保留處理時點分布。"""
    u = d_units[[unit, "E"]].drop_duplicates(unit)
    perm = rng.permutation(u["E"].to_numpy())
    return dict(zip(u[unit], perm))


def ri_static(d: pd.DataFrame, y: str, n_perm=999, seed=20261215, controls=None, unit="iso3") -> dict:
    base = d.copy()

    def stat(assignment):
        dd = base.copy()
        if assignment is not None:
            dd["E"] = dd[unit].map(assignment)
        _, res = static_twfe(dd, y, controls=controls, unit=unit)
        return res["coef"]

    return randomization_inference(stat, lambda rng: permute_cohorts(base, rng, unit), n_perm, seed)


def ri_sa_pretrend(d: pd.DataFrame, y: str, n_perm=199, seed=20261215, controls=None, unit="iso3", **kw) -> dict:
    """前期聯合檢定的隨機化推論。

    置換後前期限制式個數 q 可能改變，Wald 值不可直接比較，因此以 −log p_χ²(W; q) 為統計量
    （越大越極端），RI p = 置換分布中 >= 觀察值之比例。
    """
    from scipy import stats as _st
    base = d.copy()

    def stat(assignment):
        dd = base.copy()
        if assignment is not None:
            dd["E"] = dd[unit].map(assignment)
        m, _, info = sun_abraham(dd, y, controls=controls, unit=unit, **kw)
        rows = pretrend_rows(info["meta"])
        if not rows:
            return np.nan
        w = m.wald(rows)
        return float(-np.log(max(_st.chi2.sf(w, len(rows)), 1e-300)))

    return randomization_inference(stat, lambda rng: permute_cohorts(base, rng, unit), n_perm, seed)


def ri_sa_att(d: pd.DataFrame, y: str, n_perm=499, seed=20261215, controls=None, unit="iso3", **kw) -> dict:
    base = d.copy()

    def stat(assignment):
        dd = base.copy()
        if assignment is not None:
            dd["E"] = dd[unit].map(assignment)
        m, _, info = sun_abraham(dd, y, controls=controls, unit=unit, **kw)
        row = post_att_row(info["meta"])
        if not row:
            return np.nan
        return m.lincom(row)["est"]

    return randomization_inference(stat, lambda rng: permute_cohorts(base, rng, unit), n_perm, seed)

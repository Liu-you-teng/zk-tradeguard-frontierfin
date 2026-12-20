"""合成測試資料（SYNTHETIC_TEST_FIXTURE）：只用於檢查程式流程與估計量是否能還原已知效果。

產生的檔案模仿央行開放資料（年內累計、民國年月、多種期間寫法）與關務署範本長表。
任何由此產生的數字都不得寫入論文。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from exp3 import events

SCOPES = {
    "asean": ["汶萊", "印尼", "柬埔塞王國", "寮國", "緬甸", "馬來西亞", "菲律賓", "新加坡", "泰國", "越南"],
    "asia_ex_asean": ["中國大陸", "香港", "日本", "韓國"],
    "americas": ["阿根廷", "巴西", "加拿大", "智利", "墨西哥", "美國"],
    "europe": ["比利時", "瑞士", "德國", "西班牙", "法國", "英國", "義大利", "盧森堡", "荷蘭", "瑞典"],
    "mideast": ["阿拉伯聯合大公國", "以色列", "庫達(卡達)", "沙烏地阿拉伯"],
}
FILES = {  # (export, import) 檔名；前兩組與真實檔名一致，其餘為測試用假編號
    "asia_ex_asean": ("FTDOpenData003.csv", "FTDOpenData004.csv"),
    "asean": ("FTDOpenData005.csv", "FTDOpenData006.csv"),
    "americas": ("FTDOpenData007.csv", "FTDOpenData008.csv"),
    "europe": ("FTDOpenData009.csv", "FTDOpenData010.csv"),
    "mideast": ("FTDOpenData013.csv", "FTDOpenData014.csv"),
}
PERIOD_STYLE = {"asia_ex_asean": "zh", "asean": "compact", "americas": "slash", "europe": "zh", "mideast": "zh"}


def fmt_period(y, m, style):
    roc = y - 1911
    if style == "zh":
        return f"{roc}年{m}月"
    if style == "compact":
        return f"{roc}{m:02d}"
    return f"{roc}/{m:02d}"


def simulate(seed=7, start="2015-01", end="2026-10", tau=-0.10, dynamic=True):
    """回傳 (truth_df, iso_by_name)。log 捕捉率 = 國家效果 + 共同時間效果 + τ·處理 + AR(1) 雜訊。"""
    rng = np.random.default_rng(seed)
    cmap = pd.read_csv(__import__("exp3.paths", fromlist=["CONFIG"]).CONFIG / "country_map.csv", dtype=str)
    names = [n for v in SCOPES.values() for n in v]
    iso = dict(zip(cmap["cbc_name"], cmap["iso3"]))
    per = pd.period_range(start, end, freq="M")
    T = len(per)
    a = events.assign("incl_ambiguous", [iso[n] for n in names], freq="M").set_index("iso3")
    gamma = np.cumsum(rng.normal(0, 0.01, T))
    rows = []
    for n in names:
        c = iso[n]
        alpha = rng.normal(-0.15, 0.25)
        base = rng.uniform(50, 3000)
        growth = rng.normal(0.004, 0.002)
        u = 0.0
        coh = a.loc[c, "cohort"]
        for i, p in enumerate(per):
            u = 0.5 * u + rng.normal(0, 0.06)
            treated = (coh is not pd.NA) and (not pd.isna(coh)) and p >= coh
            eff = 0.0
            if treated:
                k = (p - coh).n
                eff = tau * (min(k + 1, 6) / 6 if dynamic else 1.0)
            logcap = alpha + gamma[i] + eff + u
            x = base * np.exp(growth * i + rng.normal(0, 0.08))
            rows.append({"iso3": c, "name": n, "period": p, "trade": x, "logcap": logcap,
                         "fx": x * np.exp(logcap), "treated": treated, "eff": eff})
    return pd.DataFrame(rows)


def import_factor(names) -> pd.Series:
    """各國進口／出口比的固定倍數（模仿真實資料：對沙烏地、日本以進口為主，對香港以出口為主）。"""
    rng = np.random.default_rng(11)
    return pd.Series(np.exp(rng.normal(0.0, 0.7, len(names))), index=list(names))


def write_cbc(truth: pd.DataFrame, rawdir, annual_history_only=False, dec_ytd_only=False, rng_seed=3):
    """寫出央行格式 CSV（年內累計）。

    annual_history_only=True：模仿『歷年只有年資料列＋當年各月累計』。
    dec_ytd_only=True：模仿 2026-12-18 實際下載到的結構——每年只有 12 月累計一列，最新年只有最新月累計一列。
    """
    rng = np.random.default_rng(rng_seed)
    rawdir.mkdir(parents=True, exist_ok=True)
    last_year = truth["period"].max().year
    for scope, names in SCOPES.items():
        for k, flow in enumerate(("export", "import")):
            fn = FILES[scope][k]
            sub = truth[truth["name"].isin(names)].copy()
            f = import_factor(truth["name"].unique())
            val = sub["fx"] if flow == "export" else \
                sub["trade"] * sub["name"].map(f) * np.exp(rng.normal(-0.1, 0.05, len(sub)))
            sub = sub.assign(v=val.round(1), year=sub["period"].dt.year, month=sub["period"].dt.month)
            sub["ytd"] = sub.groupby(["name", "year"])["v"].cumsum().round(1)
            wide = sub.pivot_table(index=["year", "month"], columns="name", values="ytd")[names]
            lines = []
            years = sorted(sub["year"].unique())
            if dec_ytd_only:
                for y in years:
                    cur = wide[wide.index.get_level_values(0) == y]
                    (yy, mm), r = list(cur.iterrows())[-1]
                    lines.append([fmt_period(yy, mm, PERIOD_STYLE[scope])] + r.tolist())
            elif annual_history_only:
                for y in years[:-1]:
                    tot = sub[sub["year"] == y].groupby("name")["v"].sum()[names].round(1)
                    lines.append([f"{y - 1911}年"] + tot.tolist())
                cur = wide[wide.index.get_level_values(0) == last_year]
                for (y, m), r in cur.iterrows():
                    lines.append([fmt_period(y, m, PERIOD_STYLE[scope])] + r.tolist())
            else:
                for (y, m), r in wide.iterrows():
                    lines.append([fmt_period(y, m, PERIOD_STYLE[scope])] + r.tolist())
            df = pd.DataFrame(lines, columns=["當年累計(民國年月)"] + [f"{n}(MillionUSD)" for n in names])
            df.to_csv(rawdir / fn, index=False, encoding="utf-8-sig")
    # 付款方式（全體）
    tot = truth.groupby("period")["fx"].sum()
    pm = pd.DataFrame({"period": tot.index, "匯款": tot.values * 0.965, "即期信用狀": tot.values * 0.02,
                       "遠期信用狀": tot.values * 0.012, "託收": tot.values * 0.003})
    pm["year"], pm["month"] = pm["period"].dt.year, pm["period"].dt.month
    for c in ("匯款", "即期信用狀", "遠期信用狀", "託收"):
        pm[c] = pm.groupby("year")[c].cumsum().round(1)
    out = pd.DataFrame({"當年累計(民國年月)": [fmt_period(y, m, "zh") for y, m in zip(pm["year"], pm["month"])],
                        **{f"{c}(MillionUSD)": pm[c] for c in ("即期信用狀", "遠期信用狀", "託收", "匯款")}})
    out.to_csv(rawdir / "FTDOpenData022.csv", index=False, encoding="utf-8-sig")


def write_customs(truth: pd.DataFrame, rawdir, rng_seed=5):
    rng = np.random.default_rng(rng_seed)
    rawdir.mkdir(parents=True, exist_ok=True)
    t = truth.copy()
    t["period_s"] = t["period"].astype(str)
    exp = pd.DataFrame({"period": t["period_s"], "country": t["name"].str.replace("柬埔塞王國", "柬埔寨")
                        .str.replace("庫達(卡達)", "卡達", regex=False),
                        "value": (t["trade"] * 1000).round(0), "unit": "USD_thousand", "flow": "export", "hs": "TOTAL"})
    ict = exp.copy()
    ict["hs"] = "85"
    ict["value"] = (ict["value"] * rng.uniform(0.2, 0.6, len(ict))).round(0)
    imp = exp.copy()
    imp["flow"] = "import"
    f = import_factor(t["name"].unique())
    imp["value"] = (imp["value"] * t["name"].map(f).to_numpy() * np.exp(rng.normal(0.0, 0.05, len(imp)))).round(0)
    pd.concat([exp, ict], ignore_index=True).to_csv(rawdir / "customs_exports_template.csv", index=False, encoding="utf-8-sig")
    imp.to_csv(rawdir / "customs_import_template.csv", index=False, encoding="utf-8-sig")

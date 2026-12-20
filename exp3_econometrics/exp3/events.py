"""處理時點（夥伴國穩定幣法制）定義與規格。"""
from __future__ import annotations

import pandas as pd

from . import paths

SPECS = {
    "main": "處理＝status=verified 且 event_type=in_force；狀態不明者（越南、巴西、中國大陸）排除於樣本外；其餘為對照",
    "incl_ambiguous": "越南、巴西依其日期列為處理組；中國大陸列為對照",
    "announce": "改用宣告／立法日期（歐盟 2023-06-29、日本 2022-06-03、阿聯 2024-06-07、香港 2025-05-21、美國 2025-07-18、新加坡 2023-08-15）",
    "mica_full": "歐盟改用 MiCA 全面適用日 2024-12-30",
    "drop_announced_controls": "主規格，但把已宣告未生效的美國、新加坡自對照組剔除",
    "uae_alt_date": "主規格，但阿聯改用 2024-07（次級來源所載 2024-07-06）",
}


def load_events() -> pd.DataFrame:
    ev = pd.read_csv(paths.CONFIG / "treatment_events.csv", dtype=str, keep_default_na=False)
    ev["event_date"] = pd.to_datetime(ev["event_date"].replace("", None), errors="coerce")
    return ev


def first_treated_month(ts: pd.Timestamp) -> pd.Period:
    """生效日 <= 15 日 → 當月起算；否則次月起算。"""
    p = ts.to_period("M")
    return p if ts.day <= 15 else p + 1


def first_treated_year(ts: pd.Timestamp) -> int:
    """年資料：生效當年在法制下滿 6 個月（即 7 月 1 日以前生效）→ 當年；否則次年。"""
    return ts.year if ts.month <= 6 or (ts.month == 7 and ts.day == 1) else ts.year + 1


def assign(spec: str, countries: list[str], freq: str = "M") -> pd.DataFrame:
    """回傳每國 iso3, include(bool), cohort（Period 或 int 年；未處理為 NaN）。"""
    if spec not in SPECS:
        raise KeyError(f"未知規格 {spec}；可用：{list(SPECS)}")
    ev = load_events()
    ambiguous = {"VNM", "BRA", "CHN"}
    rows = {c: {"iso3": c, "include": True, "event_date": pd.NaT} for c in countries}

    def _set(iso, ts):
        if iso in rows:
            rows[iso]["event_date"] = ts

    if spec == "announce":
        for _, r in ev[ev["event_type"] == "announce"].iterrows():
            _set(r["iso3"], r["event_date"])
        for c in ambiguous:
            if c in rows:
                rows[c]["include"] = False
    else:
        main = ev[(ev["event_type"] == "in_force") & (ev["status"] == "verified")]
        for _, r in main.iterrows():
            ts = r["event_date"]
            if spec == "mica_full" and r["iso3"] in {"BEL", "DEU", "ESP", "FRA", "ITA", "LUX", "NLD", "SWE"}:
                ts = pd.Timestamp("2024-12-30")
            if spec == "uae_alt_date" and r["iso3"] == "ARE":
                ts = pd.Timestamp("2024-07-06")
            _set(r["iso3"], ts)
        if spec == "incl_ambiguous":
            for _, r in ev[(ev["event_type"] == "in_force") & (ev["iso3"].isin(["VNM", "BRA"]))].iterrows():
                _set(r["iso3"], r["event_date"])
        else:
            for c in ambiguous:
                if c in rows:
                    rows[c]["include"] = False
        if spec == "drop_announced_controls":
            for c in ("USA", "SGP"):
                if c in rows:
                    rows[c]["include"] = False

    # 合併單位：香港＋中國大陸（HKC），以香港生效日為處理時點（穩健性規格用）
    if "HKC" in rows and spec != "announce":
        hk = ev[(ev["iso3"] == "HKG") & (ev["event_type"] == "in_force")]["event_date"]
        rows["HKC"]["event_date"] = hk.iloc[0] if len(hk) else pd.NaT
    out = pd.DataFrame(rows.values())
    if freq == "M":
        out["cohort"] = [first_treated_month(t) if pd.notna(t) else pd.NA for t in out["event_date"]]
    else:
        out["cohort"] = [first_treated_year(t) if pd.notna(t) else pd.NA for t in out["event_date"]]
    return out

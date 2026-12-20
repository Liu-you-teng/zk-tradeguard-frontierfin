#!/usr/bin/env python3
"""前期聯合檢定之檢定水準模擬（gonogo_criteria.json 修訂之證據）。

在與本研究相同的設計（34 國、主規格 11 個處理國 / 4 個世代、2018-01 起月資料、3 個月滾動和、
季為一格、前 8 後 4 格）下，以「真實無前期趨勢、處理後有效果」的合成資料重複 R 次，
比較漸近 CR1 χ² 與 WCR（Webb）在名目 10% 下的拒絕率。

用法：python tests/size_pretrend_sim.py --reps 150 --B 199
2026-12-15 在雲端測試環境（Python 3.10.20、numpy 2.2.6、pandas 2.2.3）結果：WCR 0.17、CR1 χ² 0.55。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fixtures import simulate  # noqa: E402

from exp3 import events  # noqa: E402
from exp3.eventstudy import prepare, pretrend_rows, sun_abraham  # noqa: E402
from exp3.panel import rolling_sum  # noqa: E402


def one(seed: int, tau: float, B: int):
    t = simulate(seed=1000 + seed, tau=tau)
    p = t[["iso3", "period", "fx", "trade"]].copy()
    p["fx3"], p["trade3"] = rolling_sum(p, "fx", 3), rolling_sum(p, "trade", 3)
    p["y"] = np.log(p["fx3"]) - np.log(p["trade3"])
    p = p[p["period"] >= pd.Period("2018-01", "M")]
    d = prepare(p, events.assign("main", sorted(p["iso3"].unique()), "M"))
    m, _, info = sun_abraham(d, "y", bin_width=3, bmin=-8, bmax=4)
    rows = pretrend_rows(info["meta"])
    p_cr1 = stats.chi2.sf(m.wald(rows), len(rows))
    p_wcr = m.wcr_bootstrap(rows, B=B, seed=seed)["p_wcr"]
    return p_cr1, p_wcr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--B", type=int, default=199)
    ap.add_argument("--tau", type=float, default=-0.10)
    a = ap.parse_args()
    res = np.array([one(s, a.tau, a.B) for s in range(a.reps)])
    for lvl in (0.05, 0.10):
        print(f"名目 {lvl:.0%}：CR1 χ² 拒絕率 {np.mean(res[:, 0] < lvl):.3f}；WCR 拒絕率 {np.mean(res[:, 1] < lvl):.3f}"
              f"（R={a.reps}，B={a.B}）")


if __name__ == "__main__":
    main()

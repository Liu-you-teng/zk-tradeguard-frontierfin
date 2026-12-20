"""雙向固定效果 OLS、群集穩健變異數（CR1）、限制式 wild cluster bootstrap（WCR）、隨機化推論。

設計：
- 個體（國家）固定效果以組內去平均吸收（精確，非迭代）；時間固定效果以明確虛擬變數放入，
  因此 WCR 每次重抽時 y* = ŷ_r + w_g·û_r 仍保持組內均值為零，不需重新去平均（群集須巢套個體）。
- 小樣本調整 c = G/(G−1) · (N−1)/(N−K)，K 不含被群集巢套的個體固定效果（同 Stata xtreg fe / reghdfe）。
- WCR 預設 Webb 六點權重（MacKinnon & Webb 2017 建議少群集時使用）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def draw_weights(rng: np.random.Generator, G: int, B: int, kind: str = "webb") -> np.ndarray:
    if kind == "webb":
        return rng.choice(WEBB, size=(G, B))
    if kind == "rademacher":
        return rng.choice(np.array([-1.0, 1.0]), size=(G, B))
    raise ValueError(kind)


@dataclass
class FEResult:
    coef: pd.Series
    se: pd.Series
    vcov: pd.DataFrame
    nobs: int
    n_units: int
    n_clusters: int
    n_time: int
    k: int
    df_resid: int
    extra: dict = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        from scipy import stats
        t = self.coef / self.se
        p = 2 * stats.t.sf(np.abs(t), df=max(self.n_clusters - 1, 1))
        crit = stats.t.ppf(0.975, df=max(self.n_clusters - 1, 1))
        return pd.DataFrame({"coef": self.coef, "se_cr1": self.se, "t": t, "p_cr1_tG-1": p,
                             "ci95_lo": self.coef - crit * self.se, "ci95_hi": self.coef + crit * self.se})


class PanelFE:
    def __init__(self, df: pd.DataFrame, y: str, xcols: list[str], unit: str, time: str,
                 cluster: str | None = None, time_fe: bool = True, controls: list[str] | None = None):
        self.y, self.unit, self.time = y, unit, time
        self.xcols = list(xcols)
        self.controls = list(controls or [])
        self.cluster = cluster or unit
        cols = [y, unit, time] + self.xcols + self.controls
        if self.cluster not in cols:
            cols.append(self.cluster)
        d = df[cols].dropna(subset=[y] + self.xcols + self.controls).copy()
        d = d.sort_values([self.cluster, unit, time]).reset_index(drop=True)
        self.d = d
        # 時間虛擬變數（刪第一期）
        tcodes, tlev = pd.factorize(d[time], sort=True)
        self.n_time = len(tlev)
        regs = self.xcols + self.controls
        X = d[regs].to_numpy(dtype=float)
        if time_fe and self.n_time > 1:
            T = np.zeros((len(d), self.n_time - 1))
            m = tcodes > 0
            T[np.where(m)[0], tcodes[m] - 1] = 1.0
            X = np.hstack([X, T])
            self.colnames = regs + [f"_t{l}" for l in list(tlev)[1:]]
        else:
            self.colnames = regs
        yv = d[y].to_numpy(dtype=float)
        ucodes, _ = pd.factorize(d[unit], sort=False)
        self.n_units = ucodes.max() + 1
        self.Xd = self._demean(X, ucodes)
        self.yd = self._demean(yv[:, None], ucodes)[:, 0]
        # 去掉去平均後全為 0 的欄（例如只出現於單一國家且被個體效果吸收者）
        keep = np.abs(self.Xd).sum(axis=0) > 1e-12
        if not keep[: len(regs)].all():
            dropped = [c for c, k in zip(regs, keep[: len(regs)]) if not k]
            raise ValueError(f"迴歸變數被固定效果完全吸收：{dropped}")
        self.Xd = self.Xd[:, keep]
        self.colnames = [c for c, k in zip(self.colnames, keep) if k]
        gcodes, _ = pd.factorize(d[self.cluster], sort=False)
        self.gcodes = gcodes
        self.G = gcodes.max() + 1
        # reduceat 需要群集連續排列（已依 cluster 排序）
        self.gstarts = np.r_[0, np.flatnonzero(np.diff(gcodes)) + 1]
        self.N, self.K = self.Xd.shape

    @staticmethod
    def _demean(M: np.ndarray, codes: np.ndarray) -> np.ndarray:
        sums = np.zeros((codes.max() + 1, M.shape[1]))
        np.add.at(sums, codes, M)
        cnt = np.bincount(codes)[:, None]
        return M - (sums / cnt)[codes]

    def _ols(self, X, y):
        XtX = X.T @ X
        A = np.linalg.pinv(XtX)
        b = A @ (X.T @ y)
        return b, A

    def _cr1_factor(self):
        return (self.G / (self.G - 1)) * ((self.N - 1) / (self.N - self.K))

    def _scores(self, Z: np.ndarray, U: np.ndarray) -> np.ndarray:
        """Z: N×q，U: N×B → 每群集分數 G×q×B。"""
        prod = Z[:, :, None] * U[:, None, :]
        return np.add.reduceat(prod, self.gstarts, axis=0)

    def fit(self) -> FEResult:
        b, A = self._ols(self.Xd, self.yd)
        u = self.yd - self.Xd @ b
        q = len(self.xcols) + len(self.controls)
        idx = np.arange(q)
        Z = self.Xd @ A[idx, :].T
        S = self._scores(Z, u[:, None])[:, :, 0]  # G×q
        V = self._cr1_factor() * (S.T @ S)
        names = self.colnames[:q]
        coef = pd.Series(b[idx], index=names)
        se = pd.Series(np.sqrt(np.clip(np.diag(V), 0, None)), index=names)
        self._b, self._A, self._u = b, A, u
        return FEResult(coef=coef, se=se, vcov=pd.DataFrame(V, index=names, columns=names),
                        nobs=self.N, n_units=int(self.n_units), n_clusters=int(self.G),
                        n_time=self.n_time, k=self.K, df_resid=self.N - self.K - int(self.n_units))

    def restriction(self, rows: list[dict]) -> np.ndarray:
        """把 [{欄名: 權重, ...}, ...] 轉成 q×K 限制矩陣 R（H0: Rβ = 0）。"""
        R = np.zeros((len(rows), self.K))
        for i, row in enumerate(rows):
            for col, w in row.items():
                R[i, self.colnames.index(col)] = w
        return R

    def lincom(self, row: dict) -> dict:
        """線性組合 Σ w·β 之估計與 CR1 標準誤。"""
        if not hasattr(self, "_b"):
            self.fit()
        R = self.restriction([row])
        Z = self.Xd @ (self._A @ R.T)
        S = self._scores(Z, self._u[:, None])[:, :, 0]
        V = self._cr1_factor() * (S.T @ S)
        est = float((R @ self._b)[0])
        return {"est": est, "se_cr1": float(np.sqrt(V[0, 0]))}

    def wald(self, rows: list[dict]) -> float:
        if not hasattr(self, "_b"):
            self.fit()
        R = self.restriction(rows)
        Z = self.Xd @ (self._A @ R.T)
        S = self._scores(Z, self._u[:, None])[:, :, 0]
        V = self._cr1_factor() * (S.T @ S)
        rb = R @ self._b
        return float(rb @ np.linalg.pinv(V) @ rb)

    def wcr_bootstrap(self, rows: list[dict], B: int = 9999, weights: str = "webb",
                      seed: int = 20261215, batch: int = 500) -> dict:
        """限制式 wild cluster bootstrap（WCR），H0: Rβ = 0。

        受限估計：β_r = β̂ − A R'(R A R')⁻¹ R β̂（A = (X'X)⁻¹），以 û_r 產生 y* = Xβ_r + w_g·û_r。
        q=1 以 t 統計量（雙尾）；q>1 以 Wald 統計量。
        """
        if not hasattr(self, "_b"):
            self.fit()
        R = self.restriction(rows)
        q = R.shape[0]
        A, b = self._A, self._b
        RAR = R @ A @ R.T
        b_r = b - A @ R.T @ np.linalg.solve(RAR, R @ b)
        yhat_r = self.Xd @ b_r
        u_r = self.yd - yhat_r
        Z = self.Xd @ (A @ R.T)  # N×q
        c = self._cr1_factor()
        S0 = self._scores(Z, self._u[:, None])[:, :, 0]
        V0 = c * (S0.T @ S0)
        rb0 = R @ b
        stat_obs = float(rb0[0] / np.sqrt(V0[0, 0])) if q == 1 else float(rb0 @ np.linalg.pinv(V0) @ rb0)
        batch = int(min(batch, max(20, 2.5e7 // (self.N * max(q, 1)))))
        rng = np.random.default_rng(seed)
        out, done = [], 0
        while done < B:
            bsz = min(batch, B - done)
            W = draw_weights(rng, self.G, bsz, weights)
            Ystar = yhat_r[:, None] + W[self.gcodes] * u_r[:, None]
            Bstar = A @ (self.Xd.T @ Ystar)
            Ustar = Ystar - self.Xd @ Bstar
            S = self._scores(Z, Ustar)  # G×q×bsz
            V = c * np.einsum("gqb,grb->bqr", S, S)
            rb = (R @ Bstar).T  # bsz×q
            if q == 1:
                out.append(rb[:, 0] / np.sqrt(V[:, 0, 0]))
            else:
                out.append(np.einsum("bq,bqr,br->b", rb, np.linalg.pinv(V), rb))
            done += bsz
        sb = np.concatenate(out)
        p = float(np.mean(np.abs(sb) >= abs(stat_obs))) if q == 1 else float(np.mean(sb >= stat_obs))
        return {"q": q, "kind": "t" if q == 1 else "wald", "stat": stat_obs, "p_wcr": p, "B": B,
                "weights": weights, "G": int(self.G), "seed": seed}


def randomization_inference(stat_fn, assignments_fn, n_perm: int = 999, seed: int = 20261215) -> dict:
    """Fisher 隨機化推論：stat_fn(assignment) → 統計量；assignments_fn(rng) → 一組置換後的處理指派。"""
    rng = np.random.default_rng(seed)
    obs = stat_fn(None)
    draws = []
    for _ in range(n_perm):
        try:
            draws.append(stat_fn(assignments_fn(rng)))
        except ValueError:
            continue
    draws = np.array(draws, dtype=float)
    draws = draws[~np.isnan(draws)]
    p = float((1 + np.sum(np.abs(draws) >= abs(obs))) / (1 + draws.size))
    return {"stat": float(obs), "p_ri": p, "n_perm_valid": int(draws.size),
            "sd_perm": float(np.std(draws, ddof=1)) if draws.size > 1 else np.nan,
            "mde80_two_sided_5pct": float(2.8 * np.std(draws, ddof=1)) if draws.size > 1 else np.nan,
            "seed": seed}

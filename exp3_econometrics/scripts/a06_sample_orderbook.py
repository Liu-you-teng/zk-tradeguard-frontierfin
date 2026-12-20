#!/usr/bin/env python3
"""A06 取樣國內交易所 USDT/TWD 公開掛單簿，估計「賣出 X 美元等值 USDT」的滑價（相對中價）。

出口商自行路徑（S）把收到的 USDT 賣成臺幣時會吃買單（bids）；本腳本逐筆累加 bids 直到成交量足夠，
計算成交均價相對中價的偏離。取樣多個時點以呈現時間變異（例如每 10 分鐘一次、連續 24 小時）。

  python scripts/a06_sample_orderbook.py --n 144 --interval 600     # 24 小時
  python scripts/a06_sample_orderbook.py --selftest                 # 不連網，以合成掛單簿驗證計算

端點（公開、免金鑰；若交易所改版請依其官方 API 文件更新 ENDPOINTS）：
  MAX     https://max-api.maicoin.com/api/v3/depth?market=usdttwd&limit=300（失敗改 v2）
  BitoPro https://api.bitopro.com/v3/order-book/usdt_twd?limit=30
注意：雲端測試環境無法連線交易所，本腳本的網路部分僅以 --selftest 驗證解析與計算，未實際打過 API。
輸出：data/raw/orderbook/*.json（原始快照）、data/processed/slippage_samples.csv、slippage_by_amount.csv
      每次快照後立即寫檔；data/raw/orderbook/_status.json 記錄進度與最近錯誤。
      若程式中途中斷：python scripts/a06_sample_orderbook.py --rebuild 由原始快照重算所有表。
"""
from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np
import pandas as pd

import _bootstrap as B
from exp3 import paths

ENDPOINTS = {
    "MAX": ["https://max-api.maicoin.com/api/v3/depth?market=usdttwd&limit=300",
            "https://max-api.maicoin.com/api/v2/depth?market=usdttwd&limit=300"],
    "BitoPro": ["https://api.bitopro.com/v3/order-book/usdt_twd?limit=30"],
}
AMOUNTS_USD = [1000, 5000, 10000, 20000, 50000, 100000, 250000]
if __import__("os").environ.get("ZKTG_A06_ENDPOINTS"):  # 僅供離線測試覆寫端點
    ENDPOINTS = json.loads(__import__("os").environ["ZKTG_A06_ENDPOINTS"])


def parse_levels(side) -> np.ndarray:
    """接受 [[price, qty], ...] 或 [{'price':..,'amount':..}, ...]，回傳 n×2 浮點陣列。"""
    out = []
    for lv in side or []:
        if isinstance(lv, dict):
            p = lv.get("price") or lv.get("p")
            q = lv.get("amount") or lv.get("volume") or lv.get("quantity") or lv.get("q")
        else:
            p, q = lv[0], lv[1]
        out.append((float(p), float(q)))
    return np.array(out, dtype=float).reshape(-1, 2)


def slippage_sell(bids: np.ndarray, asks: np.ndarray, usd: float) -> dict:
    """賣出 usd 單位 USDT（1 USDT ≈ 1 USD）：依 bids 由高至低成交。"""
    if bids.size == 0 or asks.size == 0:
        return {"mid": np.nan, "avg_px": np.nan, "slippage": np.nan, "filled": 0.0}
    bids = bids[np.argsort(-bids[:, 0])]
    best_bid, best_ask = bids[0, 0], asks[:, 0].min()
    mid = (best_bid + best_ask) / 2
    rem, cost = usd, 0.0
    for px, qty in bids:
        take = min(rem, qty)
        cost += take * px
        rem -= take
        if rem <= 1e-12:
            break
    filled = usd - rem
    if rem > 1e-9:
        return {"mid": mid, "avg_px": np.nan, "slippage": np.nan, "filled": filled, "depth_exhausted": True}
    avg = cost / usd
    return {"mid": mid, "avg_px": avg, "slippage": (mid - avg) / mid, "half_spread_book": (best_ask - best_bid) / 2 / mid,
            "filled": filled, "depth_exhausted": False}


def fetch(exchange: str):
    import requests
    last = None
    for url in ENDPOINTS[exchange]:
        try:
            r = requests.get(url, timeout=15, headers={"User-Agent": "zk-tradeguard exp3"})
            if r.status_code == 200:
                j = r.json()
                j = j.get("data", j) if isinstance(j, dict) else j
                return url, j
            last = f"HTTP {r.status_code}"
        except Exception as ex:  # noqa: BLE001
            last = repr(ex)
    raise RuntimeError(f"{exchange} 取樣失敗：{last}")


def selftest():
    bids = np.array([[32.80, 3000], [32.79, 10000], [32.75, 50000], [32.70, 500000]])
    asks = np.array([[32.82, 5000], [32.85, 20000]])
    r = slippage_sell(bids, asks, 20000)
    exp_avg = (3000 * 32.80 + 10000 * 32.79 + 7000 * 32.75) / 20000
    assert abs(r["avg_px"] - exp_avg) < 1e-12 and abs(r["mid"] - 32.81) < 1e-12
    assert slippage_sell(bids[:1], asks, 5000).get("depth_exhausted")
    d = parse_levels([{"price": "32.8", "amount": "10"}])
    assert d.shape == (1, 2) and d[0, 0] == 32.8
    B.log("PASS", f"a06 自我測試通過（2 萬美元滑價 {r['slippage']:.5%}）")


def rows_from_snapshot(ts: str, ex: str, url: str, j) -> list[dict]:
    bids, asks = parse_levels(j.get("bids")), parse_levels(j.get("asks"))
    return [{"timestamp": ts, "exchange": ex, "url": url, "usd": usd, "n_bid_levels": len(bids),
             **slippage_sell(bids, asks, usd)} for usd in AMOUNTS_USD]


def save_tables(df: pd.DataFrame) -> None:
    """寫出完整樣本與金額別摘要（每次快照後都重寫，中途中斷也保有已取得的部分）。"""
    proc = B.processed_dir()
    df = df.copy()
    if "depth_exhausted" not in df:
        df["depth_exhausted"] = False
    df = df.drop_duplicates(["timestamp", "exchange", "usd"], keep="last").sort_values(["timestamp", "exchange", "usd"])
    paths.write_csv(proc / "slippage_samples.csv", df)
    if df["slippage"].notna().any():
        s = df.groupby(["exchange", "usd"])["slippage"].describe(percentiles=[0.05, 0.5, 0.95]).reset_index()
        ex_share = df.groupby(["exchange", "usd"])["depth_exhausted"].apply(lambda x: float(pd.Series(x).fillna(False).astype(bool).mean()))
        s["share_depth_exhausted"] = ex_share.to_numpy()
        s["n_timestamps"] = df["timestamp"].nunique()
        s["first"], s["last"] = df["timestamp"].min(), df["timestamp"].max()
        paths.write_csv(proc / "slippage_by_amount.csv", s)


def load_samples() -> pd.DataFrame:
    f = B.processed_dir() / "slippage_samples.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def rebuild(rawdir) -> None:
    """由 data/raw/orderbook/*.json 重算所有樣本（程式中斷後的補救，或修改金額級距後重算）。"""
    rows = []
    for f in sorted(rawdir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "snapshot" in obj:
                ts, ex, url, j = obj["timestamp"], obj["exchange"], obj["url"], obj["snapshot"]
            else:  # 舊格式：只有交易所回傳內容，時間與交易所由檔名推得
                ex, raw_ts = f.stem.split("_", 1)
                ts, url, j = raw_ts, "", obj
            rows += rows_from_snapshot(ts, ex, url, j)
        except Exception as err:  # noqa: BLE001
            B.log("WARN", f"略過無法解析的快照 {f.name}：{err!r}")
    if not rows:
        B.log("FAIL", f"{rawdir} 沒有可用的快照")
        raise SystemExit(2)
    df = pd.DataFrame(rows)
    save_tables(df)
    B.log("PASS", f"已由原始快照重建：{df['timestamp'].nunique()} 個時點、{df['exchange'].nunique()} 家交易所")


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="由已存的原始快照重算 slippage 表（中斷後補救）")
    args = ap.parse_args()
    B.init(args)
    if args.selftest:
        selftest()
        return
    rawdir = B.raw_dir("orderbook")
    if args.rebuild:
        rebuild(rawdir)
        return
    status_f = rawdir / "_status.json"
    n_ok = n_fail = 0
    t0 = time.time()
    for i in range(args.n):
        ts = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        new_rows, errs = [], []
        for ex in ENDPOINTS:
            try:
                url, j = fetch(ex)
                paths.write_text(rawdir / f"{ex}_{ts.replace(':', '')}.json",
                                 json.dumps({"timestamp": ts, "exchange": ex, "url": url, "snapshot": j},
                                            ensure_ascii=False))
                new_rows += rows_from_snapshot(ts, ex, url, j)
                n_ok += 1
            except Exception as err:  # noqa: BLE001  單一交易所、單一時點失敗不中斷整個取樣
                n_fail += 1
                errs.append(f"{ex}: {err!r}"[:300])
                B.log("WARN", f"{ex} 第 {i + 1} 次取樣失敗：{err!r}"[:300])
        try:
            if new_rows:
                old = load_samples()
                save_tables(pd.concat([old, pd.DataFrame(new_rows)], ignore_index=True) if len(old) else pd.DataFrame(new_rows))
        except Exception as err:  # noqa: BLE001
            errs.append(f"save: {err!r}"[:300])
            B.log("WARN", f"寫出摘要失敗（原始快照已存，可用 --rebuild 補救）：{err!r}")
        paths.write_text(status_f, json.dumps({
            "snapshot": i + 1, "of": args.n, "last_timestamp": ts, "ok_fetches": n_ok, "failed_fetches": n_fail,
            "last_errors": errs, "started_unix": t0, "pid": __import__("os").getpid(),
            "expected_end": (dt.datetime.now().astimezone() + dt.timedelta(seconds=args.interval * (args.n - i - 1)))
            .isoformat(timespec="minutes")}, ensure_ascii=False, indent=2))
        B.log("INFO", f"快照 {i + 1}/{args.n} 完成（{ts}；成功 {n_ok}、失敗 {n_fail}）")
        if i + 1 < args.n:
            time.sleep(args.interval)
    if n_ok == 0:
        B.log("FAIL", "沒有取得任何掛單簿")
        raise SystemExit(2)
    try:
        sm = pd.read_csv(B.processed_dir() / "slippage_by_amount.csv")
        for ex, g in sm.groupby("exchange"):
            txt = "、".join(f"US${int(u):,}: {m:.3%}" if pd.notna(m) else f"US${int(u):,}: 深度不足"
                           for u, m in zip(g["usd"], g["50%"]))
            B.log("INFO", f"{ex} 賣出滑價中位數（相對中價）：{txt}")
    except Exception:  # noqa: BLE001
        pass
    B.log("PASS", f"取樣結束：成功 {n_ok} 次、失敗 {n_fail} 次；摘要 {B.processed_dir() / 'slippage_by_amount.csv'}")


if __name__ == "__main__":
    main()

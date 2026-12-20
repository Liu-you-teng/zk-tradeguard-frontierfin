#!/usr/bin/env python3
"""A01 下載央行出進口外匯收支統計開放資料，並產生探索報告供人工核對。

用法：
  python scripts/a01_fetch_cbc.py               # 線上下載（config 已知檔名 + 自動探索其餘）
  python scripts/a01_fetch_cbc.py --offline     # 不連網，只整理 data/raw/cbc/ 下已手動放入的 CSV
探索順序（未知檔名者）：data.gov.tw API v2 → 資料集頁面 → 探測 FTDOpenData001–040 並以欄名辨識。
輸出：data/raw/cbc/*.csv、discovery_report.csv、resolved_resources.json
"""
from __future__ import annotations

import pandas as pd

import _bootstrap as B
from exp3 import cbc, paths
from exp3.manifest import Manifest, sha256


def describe(path, signatures):
    df, enc = cbc.read_cbc_csv(path)
    long, bad = cbc.tidy(df)
    scope = cbc.identify_scope(df.columns.tolist(), signatures)
    s = cbc.summarize(long)
    return {"encoding": enc, "header": "|".join(df.columns), "scope_by_header": scope,
            "n_rows_raw": len(df), "bad_periods": bad[:10], **{k: v for k, v in s.items() if k != "series"}}


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    B.init(args)
    cfg = paths.load_json(paths.CONFIG / "cbc_resources.json")
    sig = cfg["header_signatures"]
    rawdir = B.raw_dir("cbc")
    man = Manifest("a01_fetch_cbc")
    report, resolved = [], []

    def record(csv_name, scope, flow, method, inferred, dataset_id=None):
        path = rawdir / csv_name
        info = {"csv": csv_name, "dataset_id": dataset_id, "scope": scope, "flow": flow,
                "method": method, "inferred_flow": inferred}
        try:
            info.update(describe(path, sig))
            info["sha256"] = sha256(path)
            man.add_input(path, csv_name)
            if info["scope_by_header"] and scope and info["scope_by_header"] != scope:
                info["warning"] = f"欄名判斷為 {info['scope_by_header']}，與設定 {scope} 不符"
        except Exception as ex:  # noqa: BLE001
            info["error"] = repr(ex)
        report.append(info)
        if "error" not in info:
            resolved.append({k: info[k] for k in ("csv", "dataset_id", "scope", "flow", "method", "inferred_flow")})

    if args.offline or paths.is_smoke():
        files = sorted(p.name for p in rawdir.glob("*.csv") if p.name.startswith("FTDOpenData"))
        known = {d["csv"]: d for d in cfg["datasets"] if d["csv"]}
        by_scope = {}
        for f in files:
            if f in known:
                d = known[f]
                record(f, d["scope"], d["flow"], "offline_config", False, d["dataset_id"])
            else:
                df, _ = cbc.read_cbc_csv(rawdir / f)
                sc = cbc.identify_scope(df.columns.tolist(), sig)
                by_scope.setdefault(sc, []).append(f)
        for sc, fl in by_scope.items():
            for i, f in enumerate(sorted(fl)):
                record(f, sc, ["export", "import"][i] if i < 2 else "unknown", "offline_header", True)
    else:
        # 1) 已知檔名
        for d in [d for d in cfg["datasets"] if d["csv"]]:
            url = cbc.csv_url(cfg["base_url"], d["csv"])
            try:
                cbc.download(url, rawdir / d["csv"])
                B.log("INFO", f"下載 {d['csv']}（{d['scope']}/{d['flow']}）")
                record(d["csv"], d["scope"], d["flow"], "config", False, d["dataset_id"])
            except Exception as ex:  # noqa: BLE001
                B.log("WARN", f"{d['csv']} 下載失敗：{ex}")
                report.append({"csv": d["csv"], "scope": d["scope"], "flow": d["flow"], "error": repr(ex)})
        # 2) 未知檔名：data.gov.tw 探索
        unknown = {}
        for d in [d for d in cfg["datasets"] if not d["csv"]]:
            unknown.setdefault(d["dataset_id"], []).append(d)
        unresolved = []
        for ds, items in unknown.items():
            urls = cbc.discover_csv_urls(ds)
            if not urls:
                unresolved.extend(items)
                B.log("WARN", f"data.gov.tw 資料集 {ds} 未探得 CSV 連結，改用編號探測")
                continue
            for i, u in enumerate(urls):
                name = u.split("/")[-1]
                try:
                    cbc.download(u if "%" in u else cbc.csv_url(cfg["base_url"], name), rawdir / name)
                except Exception as ex:  # noqa: BLE001
                    B.log("WARN", f"{name} 下載失敗：{ex}")
                    continue
                item = items[i] if i < len(items) else {"scope": None, "flow": "unknown"}
                record(name, item["scope"], item["flow"], "datagov", True, ds)
                B.log("INFO", f"探索 {ds} → {name}（假設順序：{item['flow']}，需人工核對）")
        # 3) 編號探測
        if unresolved:
            have = {r["csv"] for r in report}
            lo, hi = cfg["probe_range"]
            found = {}
            for n in range(lo, hi + 1):
                name = f"FTDOpenData{n:03d}.csv"
                if name in have:
                    continue
                try:
                    cbc.download(cbc.csv_url(cfg["base_url"], name), rawdir / name)
                except Exception:  # noqa: BLE001
                    continue
                df, _ = cbc.read_cbc_csv(rawdir / name)
                sc = cbc.identify_scope(df.columns.tolist(), sig)
                found.setdefault(sc, []).append(name)
            for sc, fl in found.items():
                for i, f in enumerate(sorted(fl)):
                    record(f, sc, ["export", "import"][i] if i < 2 else "unknown", "probe", True)
                    B.log("INFO", f"探測 {f} → {sc}（假設：{['export', 'import'][i] if i < 2 else 'unknown'}）")

    rep = pd.DataFrame(report)
    p1 = paths.write_csv(rawdir / "discovery_report.csv", rep)
    p2 = paths.write_json(rawdir / "resolved_resources.json", resolved)
    man.add_output(p1)
    man.add_output(p2)
    man.save()
    B.log("INFO", f"探索報告：{p1}")
    # 摘要
    ok = rep[rep["error"].isna()] if "error" in rep.columns else rep
    for _, r in ok.iterrows():
        rng = r.get("first_month"), r.get("last_month")
        B.log("INFO", f"{r['csv']}: scope={r.get('scope')} flow={r.get('flow')} "
                      f"月資料 {rng[0]}→{rng[1]}（{r.get('n_distinct_months')} 個月）"
                      f" 年資料 {r.get('first_year')}→{r.get('last_year')}")
    inferred = [r for r in resolved if r["inferred_flow"]]
    if inferred:
        B.log("WARN", f"{len(inferred)} 個檔案的出口／進口方向為推定，請開啟 discovery_report.csv 核對，"
                      "必要時直接編輯 resolved_resources.json 的 flow 欄")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Z00 產生合成測試資料（只寫入 data/_smoke/，結果輸出至 outputs/exp3/_smoke/）。

  --variant monthly         ：歷年皆有月累計（模擬最佳情況）；植入已知效果 τ = −0.10（動態爬升 6 個月）
  --variant annual_history  ：歷年只有年資料＋當年累月（模擬開放資料可能的最差結構，應觸發 G1 未過→年資料）
  --variant dec_ytd         ：每年只有 12 月累計＋最新月累計（2026-12-18 實際下載到的結構；應觸發 G1 未過→年資料）
"""
import sys
from pathlib import Path

import _bootstrap as B

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from fixtures import simulate, write_cbc, write_customs  # noqa: E402

from exp3 import paths  # noqa: E402


def main():
    ap = B.parser(__doc__)
    ap.add_argument("--variant", choices=["monthly", "annual_history", "dec_ytd"], default="monthly")
    ap.add_argument("--tau", type=float, default=-0.10)
    args = ap.parse_args()
    args.smoke = True
    B.init(args)
    import shutil
    if paths.data_root().exists():
        shutil.rmtree(paths.data_root())
    truth = simulate(tau=args.tau)
    write_cbc(truth, B.raw_dir("cbc"), annual_history_only=(args.variant == "annual_history"),
              dec_ytd_only=(args.variant == "dec_ytd"))
    write_customs(truth, B.raw_dir("customs"))
    t = truth.copy()
    t["period"] = t["period"].astype(str)
    paths.write_csv(paths.data_root() / "SYNTHETIC_truth.csv", t)
    B.log("INFO", f"合成資料（{args.variant}，τ={args.tau}）已寫入 {paths.data_root()}")


if __name__ == "__main__":
    main()

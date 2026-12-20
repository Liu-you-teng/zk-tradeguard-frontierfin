#!/usr/bin/env bash
# exp3_econometrics 一鍵執行
#   bash run_exp3.sh smoke     合成資料全流程＋單元測試（不連網；輸出在 outputs/exp3/_smoke）
#   bash run_exp3.sh fetch     下載央行開放資料（a01）
#   bash run_exp3.sh moduleA   關務署匯入→建面板→Go/No-Go→DID（需先 fetch，且 data/raw/customs/ 已放檔）
#   bash run_exp3.sh gonogo    只跑到 Go/No-Go（12/16 晚決策用，較快）
#   bash run_exp3.sh moduleB   exp4 重現驗證→部分識別→蒙地卡羅（不需外部資料）
#   bash run_exp3.sh all       fetch + moduleA + moduleB
# 環境變數：PYTHON（預設 python3）、CUSTOMS_UNIT（USD / USD_thousand / USD_million；範本有 unit 欄可省略）
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
MODE="${1:-all}"
UNIT_ARG=()
[ -n "${CUSTOMS_UNIT:-}" ] && UNIT_ARG=(--unit "$CUSTOMS_UNIT")
run(){ echo "[INFO] >>> $*"; "$PY" "$@"; }

fetch(){ run scripts/a01_fetch_cbc.py; }
moduleA_prep(){ run scripts/a02_ingest_customs.py "${UNIT_ARG[@]}"; run scripts/a03_build_panel.py; }
gonogo(){ moduleA_prep; run scripts/a04_gonogo.py; }
moduleA(){ gonogo; run scripts/a05_did.py; }
moduleB(){ run scripts/b01_validate_exp4.py; run scripts/b02_partial_id.py; run scripts/b03_montecarlo.py; }

case "$MODE" in
  smoke)
    run scripts/z00_make_smoke_fixtures.py --variant monthly
    run scripts/a01_fetch_cbc.py --smoke --offline
    run scripts/a02_ingest_customs.py --smoke
    run scripts/a03_build_panel.py --smoke
    run scripts/a04_gonogo.py --smoke --B 999 --n-ri 99
    run scripts/a05_did.py --smoke --fast
    run scripts/a06_sample_orderbook.py --selftest
    run scripts/b01_validate_exp4.py --smoke
    run scripts/b02_partial_id.py --smoke
    run scripts/b03_montecarlo.py --smoke --n 50000
    run -m pytest -q tests/test_core.py
    echo "[PASS] smoke 完成。結果只在 outputs/exp3/_smoke，不得寫入論文。" ;;
  fetch) fetch ;;
  gonogo) gonogo ;;
  moduleA) moduleA ;;
  moduleB) moduleB ;;
  all) fetch; moduleA; moduleB ;;
  *) echo "未知模式 $MODE"; exit 2 ;;
esac

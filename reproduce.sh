#!/usr/bin/env bash
# 一鍵重現書面報告第 4、5 章的數字、表與圖，並與報告逐項比對。
#
#   ./reproduce.sh           full（預設）：與報告相同的重抽次數（WCR 主規格 9,999 次），比對全部 363 項；一般筆電約 2–5 分鐘
#   ./reproduce.sh --quick   quick：自助法與隨機化推論次數縮小，p 值、RI 與 MDE 標為 SKIP，其餘照比
#   ./reproduce.sh --tests   另跑單元測試（pytest，27 項）
#   ./reproduce.sh --verbose 各步驟完整輸出直接顯示在終端機
#
# 主控台只輸出 [INFO]／[PASS]／[WARN]／[FAIL]；各步驟完整紀錄在 logs/。
# 結果：outputs/exp3/**；比對明細：outputs/exp3/verify/verify_report.md
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"
PROFILE=full
TESTS=0
VERBOSE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) PROFILE=full ;;
    --quick) PROFILE=quick ;;
    --tests) TESTS=1 ;;
    --verbose|-v) VERBOSE=1 ;;
    -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[FAIL] 未知選項：$1"; exit 2 ;;
  esac
  shift
done

export ZKTG_ROOT="$ROOT" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
S="$ROOT/exp3_econometrics/scripts"
LOGS="$ROOT/logs"; mkdir -p "$LOGS"

# ---------- 環境 ----------
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "[FAIL] 需要 Python 3.10 以上（目前：$("$PY" --version 2>&1)）。可用 PYTHON=/path/to/python3.10 ./reproduce.sh 指定"; exit 1
fi
if ! "$PY" -c 'import numpy, pandas, scipy, matplotlib' 2>/dev/null; then
  echo "[FAIL] 缺少套件。請先執行：$PY -m pip install -r env/requirements.txt"; exit 1
fi
echo "[INFO] 模式：$PROFILE；$("$PY" -c 'import sys,numpy,pandas,scipy;print(f"Python {sys.version.split()[0]}、numpy {numpy.__version__}、pandas {pandas.__version__}、scipy {scipy.__version__}")')"

step() {   # step <名稱> <python 參數...>
  local name="$1"; shift
  local log="$LOGS/$name.log" t0=$SECONDS rc=0
  if [[ $VERBOSE -eq 1 ]]; then
    "$PY" "$@" < /dev/null 2>&1 | tee "$log" || rc=${PIPESTATUS[0]}
  else
    "$PY" "$@" < /dev/null > "$log" 2>&1 || rc=$?
  fi
  local dt=$((SECONDS - t0))
  grep -h '^\[WARN\]' "$log" | head -3 | sed 's/^/       /' || true
  if [[ $rc -eq 0 ]]; then
    echo "[PASS] $name（${dt} 秒）"
  else
    echo "[FAIL] $name：結束碼 $rc；logs/$name.log 最後幾行："
    tail -n 15 "$log" | sed 's/^/       /'
    exit 1
  fi
}

if [[ $PROFILE == quick ]]; then GNG=(--B 999 --n-ri 99); DID=(--fast); else GNG=(); DID=(); fi

step 00_核對原始資料          "$S/v00_check_data.py" --stage inputs
step 01_匯入財政部出口資料     "$S/a02_ingest_customs.py"
step 02_建立國別面板          "$S/a03_build_panel.py"
step 03_核對中間檔            "$S/v00_check_data.py" --stage processed
step 04_資料門檻GoNoGo        "$S/a04_gonogo.py" "${GNG[@]}"
step 05_錯開式DID             "$S/a05_did.py" "${DID[@]}"
step 05b_事後補充穩健性        "$S/a08_posthoc_robustness.py" "${DID[@]}"
step 06_敘述統計              "$S/a07_descriptives.py"
step 07_成本模型重現檢查       "$S/b01_validate_exp4.py"
step 08_部分識別              "$S/b02_partial_id.py"
step 09_蒙地卡羅              "$S/b03_montecarlo.py"
step 10_中文圖表              "$S/c01_figures_zh.py"
if [[ $TESTS -eq 1 ]]; then
  ( cd "$ROOT/exp3_econometrics" && step 11_單元測試 -m pytest -q tests/test_core.py )
fi
step 12_報告數字比對          "$S/v01_verify_paper.py" --profile "$PROFILE"
grep -h '報告數字比對' "$LOGS/12_報告數字比對.log" | tail -1
echo "[INFO] 比對明細：outputs/exp3/verify/verify_report.md；圖：outputs/exp3/figures_zh/"

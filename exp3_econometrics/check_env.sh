#!/usr/bin/env bash
# 步驟 0：環境與目錄核對（唯讀；不寫入、不修改任何既有檔案）
# 用法：cd ~/zk-tradeguard-2026/exp3_econometrics && bash check_env.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ZKTG_ROOT:-$(dirname "$HERE")}"
PY="${PYTHON:-python3}"
ok(){ printf "[PASS] %s\n" "$*"; }; warn(){ printf "[WARN] %s\n" "$*"; }; info(){ printf "[INFO] %s\n" "$*"; }

info "主機：$(hostname)　時間：$(date '+%F %T %Z')"
info "專案根目錄：$ROOT"
info "CPU：$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | xargs)　核心：$(nproc 2>/dev/null)　記憶體：$(free -g 2>/dev/null | awk '/Mem:/{print $2" GB"}')"
info "OS：$(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}")　$(uname -r)"

echo "---- 目錄結構 ----"
for d in docs exp1_ai_aml exp2_groth16_circuit exp3_econometrics exp4_robustness exp5_integration exp6_replication outputs; do
  if [ -d "$ROOT/$d" ]; then ok "$d/"; else warn "缺少 $d/"; fi
done
[ -f "$ROOT/exp4_robustness/run_exp4_cost_model.py" ] && ok "exp4 全成本模型腳本存在（exp3 只讀取、不修改）" || warn "找不到 exp4_robustness/run_exp4_cost_model.py"
J=$(find "$ROOT" -name exp4_cost_model.json -not -path "*/node_modules/*" 2>/dev/null | head -1)
[ -n "$J" ] && ok "exp4 輸出：$J（b01 會唯讀比對）" || info "未找到 exp4_cost_model.json（b01 改用文件參考值，不影響）"
[ -f "$ROOT/exp6_replication/run_all.sh" ] && ok "exp6 run_all.sh 存在（整合方式見 docs/EXP6_INTEGRATION.md，不自動修改）" || warn "找不到 exp6_replication/run_all.sh"
if [ -d "$ROOT/outputs/exp3" ]; then
  warn "outputs/exp3 已存在（為先前 exp3 執行結果；exp3 只會寫入此資料夾）：$(ls "$ROOT/outputs/exp3" | tr '\n' ' ')"
else
  ok "outputs/exp3 尚不存在：exp3 的所有輸出都會新建於此，不會碰到 outputs/ 下其他實驗的檔案"
fi
info "outputs/ 現有項目：$(ls "$ROOT/outputs" 2>/dev/null | tr '\n' ' ')"

echo "---- Python 與套件 ----"
command -v "$PY" >/dev/null || { warn "找不到 $PY"; exit 1; }
"$PY" - <<'EOF'
import importlib, sys
print(f"[INFO] Python {sys.version.split()[0]}  ({sys.executable})")
need = {"numpy": "1.26", "pandas": "2.1", "scipy": "1.11", "matplotlib": "3.7", "requests": "2.31",
        "openpyxl": "3.1", "xlrd": "2.0"}
opt = {"pytest": "7.0", "statsmodels": "0.14"}
def v(m):
    try:
        return importlib.import_module(m).__version__
    except Exception:
        return None
from itertools import zip_longest
def ge(a, b):
    pa = [int(x) for x in a.split(".")[:2] if x.isdigit()]; pb = [int(x) for x in b.split(".")[:2]]
    return pa >= pb
miss = []
for m, mn in need.items():
    ver = v(m)
    if ver is None:
        print(f"[FAIL] 缺少 {m}（需要 >= {mn}）"); miss.append(m)
    elif not ge(ver, mn):
        print(f"[WARN] {m} {ver} < {mn}")
    else:
        print(f"[PASS] {m} {ver}")
for m, mn in opt.items():
    ver = v(m)
    print(f"[INFO] （選用）{m} {ver or '未安裝'}")
if miss:
    print("[INFO] 安裝：pip install -r requirements-exp3.txt")
EOF

echo "---- 網路（資料下載需要）----"
for u in https://www.cbc.gov.tw https://data.gov.tw https://portal.sw.nat.gov.tw https://max-api.maicoin.com https://api.bitopro.com; do
  c=$(curl -s -o /dev/null -m 10 -w "%{http_code}" -I "$u" 2>/dev/null || echo 000)
  case "$c" in
    2*|3*) ok "$u → HTTP $c" ;;
    000) warn "$u 無法連線" ;;
    *) warn "$u → HTTP $c（伺服器拒絕或被擋；下載可能失敗）" ;;
  esac
done
echo "---- 字型 ----"
if command -v fc-list >/dev/null && [ -n "$(fc-list :lang=zh 2>/dev/null | head -1)" ]; then ok "系統有中文字型"; else info "無中文字型：exp3 圖表一律用英文標籤，不影響"; fi
info "核對完成（本腳本未寫入任何檔案）"

# exp3_econometrics：計量與成本模組

書面報告第 4、5 章的全部計算。一般使用請回到上層，執行 `./reproduce.sh`（說明見上層 README）。

## 腳本

| 腳本 | 作用 | 報告對應 |
|---|---|---|
| `a01_fetch_cbc.py` | 下載央行出進口外匯收支統計（儲存庫已附 2026-12-18 快照，重現時不需執行） | 表 4-1 |
| `a02_ingest_customs.py` | 讀入財政部國別出進口，轉為長表 | 表 4-1 |
| `a03_build_panel.py` | 建立國別年面板與付款方式、結售比例；收支方向檢查 | 第 4 章 |
| `a04_gonogo.py` | 依事前登錄的六項門檻判定資料可用性 | 3.4、5.5 |
| `a05_did.py` | TWFE、Sun–Abraham 事件研究、wild cluster bootstrap、隨機化推論、穩健性與安慰劑 | 表 5-4、圖 2 |
| `a06_sample_orderbook.py` | 交易所掛單簿取樣與滑價計算（已附結果） | 表 4-4 |
| `a07_descriptives.py` | 敘述統計、捕捉率分解、大洋洲方向核對、費率等值金額、顯性費用交叉點、由逐筆樣本重算滑價摘要 | 第 1、4 章，3.1、5.1 |
| `a08_posthoc_robustness.py` | 事後補充規格：剔除美國、只用完整年度、剔除新加坡 | 表 5-4 |
| `b01_validate_exp4.py` | 確認成本模型在 φ=1、κ0=0 時與先前模型一致（62 項） | 3.1 |
| `b02_partial_id.py` | 頂點窮舉部分識別（F0–F3）與崩潰點 κ* | 表 5-1、5.3 |
| `b03_montecarlo.py` | 蒙地卡羅、銀行損益兩平筆數、零利潤通道費 | 表 5-2、表 5-3 |
| `c01_figures_zh.py` | 報告用中文圖（不改數值） | 圖 1、圖 2 |
| `v00_check_data.py` | 以 SHA-256 核對輸入檔與中間檔 | — |
| `v01_verify_paper.py` | 逐項比對報告數字（363 項） | 全部 |

## 其他

- `exp3/`：估計量與成本模型；`config/`：成本參數、處理時點、Go/No-Go 門檻、國家對照；`tests/`：單元測試。
- `bash run_exp3.sh smoke`：以合成資料跑完整流程與單元測試，結果寫在 `outputs/exp3/_smoke/`，只用於檢查程式，不是研究結果。
- 寫入範圍限於 `exp3_econometrics/data/**` 與 `outputs/exp3/**`（`exp3/paths.py` 的 `guard()`）。
- 資料來源與重新下載方式見 `docs/DATA_DOWNLOAD.md`。

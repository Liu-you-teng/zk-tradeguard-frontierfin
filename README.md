# 前瞻金融研究競賽｜書面研究報告重現資料包

- **研究題目**：銀行端 AI 風控與零知識證明合規通道承接穩定幣跨境收款：全成本部分識別與臺灣出口收匯實證
- **研究主題**：數位金融、穩定幣與跨境支付（兆豐銀行）
- **團隊**：Who is LCS?（國立臺東大學資訊工程學系）

本儲存庫重現書面報告第 4 章（資料說明）與第 5 章（實證結果）引用的數字、表與圖，並以程式把每一個數字與報告印出的值逐項比對，共 363 項。原始資料快照已附在儲存庫內，不需網路、不需 GPU。

## 1. 一鍵重現

```bash
git clone https://github.com/Liu-you-teng/zk-tradeguard-frontierfin.git
cd zk-tradeguard-frontierfin
python3 -m pip install -r env/requirements.txt    # Python 3.10 以上
./reproduce.sh                                     # 一般筆電約 2–5 分鐘
```

執行成功時，最後幾行為：

```
[PASS] 12_報告數字比對（… 秒）
[PASS] 報告數字比對：PASS 363、FAIL 0、SKIP 0（共 363 項；明細 …/outputs/exp3/verify/verify_report.md）
```

| 選項 | 作用 |
|---|---|
| （無） | full：與報告相同的重抽次數（wild cluster bootstrap 主規格 9,999 次、其餘 1,999 次），比對全部 363 項 |
| `--quick` | 重抽次數縮小；p 值、隨機化推論與 MDE 共 43 項標為 SKIP，其餘 320 項照比 |
| `--tests` | 另跑單元測試（pytest，27 項；以合成資料驗證估計量與流程） |
| `--verbose` | 各步驟完整輸出直接顯示在終端機（預設寫入 `logs/`） |

Windows 使用者請在 WSL2（Ubuntu）中執行。下列環境的執行結果與報告數字相同：

| 環境 | Python | numpy | pandas | scipy |
|---|---|---|---|---|
| 團隊工作站 lab-509（WSL2 Ubuntu 22.04） | 3.10.12 | 2.2.6 | 2.3.3 | 1.15.3 |
| Linux 容器（Ubuntu） | 3.10.20 | 2.2.6 | 2.2.3 | 1.15.3 |

## 2. 報告內容與程式對照

| 報告位置 | 內容 | 程式（`exp3_econometrics/scripts/`） | 主要輸出（`outputs/exp3/`） | 比對項數 |
|---|---|---|---|---|
| 第 1、4 章，表 4-1、表 4-3 | 背景數字、敘述統計、各國與加總捕捉率、付款方式與結售比例、進口側與大洋洲方向核對 | `a02_ingest_customs.py`、`a03_build_panel.py`、`a07_descriptives.py` | `descriptives/descriptives.json`、`table_4_3.csv` | 53 |
| 表 4-4 | 兩家交易所賣出 USDT 的實測滑價 | `a06_sample_orderbook.py`（取樣）、`a07_descriptives.py`（由逐筆樣本重算） | `data/processed/slippage_by_amount.csv` | 47 |
| 3.1、5.1 | 成本模型與先前模型一致（62 項）、固定通道費與比例費率等值金額、兆豐顯性費用交叉點 | `b01_validate_exp4.py`、`a07_descriptives.py` | `moduleB/validation_exp4.csv` | 11 |
| 3.2、5.2，表 5-1、圖 1 | 全成本排序的部分識別（F0–F3） | `b02_partial_id.py`、`c01_figures_zh.py` | `moduleB/pid_summary.json`、`pid_rankings.csv`、`figures_zh/fig1_cost_bands_F1.png` | 28 |
| 5.3，表 5-2 | 出口商時間成本崩潰點、蒙地卡羅 | `b02_partial_id.py`、`b03_montecarlo.py` | `moduleB/breakdown_kappa.csv`、`mc_cheapest_share*.csv`、`mc_crossover_quantiles.csv` | 50 |
| 5.4，表 5-3 | 銀行損益兩平筆數、零利潤通道費、AI 反事實（壓力測試） | `b03_montecarlo.py` | `moduleB/mc_bank.csv`、`mc_zero_profit.csv`、`bank_bounds.csv` | 41 |
| 5.5，表 5-4、圖 2 | 錯開式 DID、事件研究、穩健性與安慰劑；事後補充規格（剔除美國、只用完整年度、剔除新加坡） | `a04_gonogo.py`、`a05_did.py`、`a08_posthoc_robustness.py`、`c01_figures_zh.py` | `gonogo/gonogo.json`、`moduleA/robustness_table.csv`、`posthoc_robustness.csv`、`iw_all.csv`、`figures_zh/fig2_event_study.png` | 132 |
| 6.2 | 建議中引用的滑價數字 | `a07_descriptives.py` | 同上 | 1 |

每一項的報告位置、報告數字與重跑值列在 `outputs/exp3/verify/verify_report.md`；報告數字清單另存於 `reference/paper_values.json`。

## 3. 研究設計

**模組一：全成本部分識別。** 比較電匯（W）、出口商自行經交易所換匯（S）與銀行合規通道（G）三條路徑的端到端成本。無法點識別的參數以公開錨點或情境假設設定上下界；成本差對各參數為多重線性，窮舉參數盒頂點即得精確上下界，排序以識別集合呈現。參數族 F0–F3 由寬到窄，F3 以實測滑價取代假設區間。另計算出口商時間成本崩潰點 κ\*；蒙地卡羅只描述先驗下的分布，不作統計推論。

**模組二：收匯捕捉率的錯開式 DID。** 結果變數為 ln（央行國別出口外匯收入／財政部國別出口），33 國 × 2018–2026 年。以 Sun and Abraham（2021）交互加權事件研究為主，從未處理國為對照；主要推論為施加虛無假設的 wild cluster bootstrap（Webb 權重），隨機化推論與最小可偵測效果（MDE）為補充；前期趨勢以聯合 WCR 檢定判斷，並報告相對幅度崩潰點 M̄\*。

**資料門檻（Go/No-Go）。** 六項門檻與兩項修訂記錄於 `exp3_econometrics/config/gonogo_criteria.json`（`_preregistered_on`、`amendments_before_data`）；執行結果見 `outputs/exp3/gonogo/gonogo_report.md`。國別收匯只有年資料，依事前規則，DID 結論限於「與……一致」。

## 4. 資料

| 資料 | 提供者 | 檔案（`exp3_econometrics/data/`） | 期間與取得 | 授權 |
|---|---|---|---|---|
| 出進口外匯收支統計（國別、地區別、付款方式、結售；政府資料開放平臺 80792–80799 等） | 中央銀行 | `raw/cbc/FTDOpenData001–023.csv`、`resolved_resources.json`、`discovery_report.csv` | 2012-01 至 2026-10；2026-12-18 以 `a01_fetch_cbc.py` 下載 | 政府資料開放授權條款-第1版 |
| 進出口貿易值_按洲別∕國別分（CY2001~，資料集 15392） | 財政部統計處 | `raw/customs/u2010ex.csv`、`u2010im.csv` | 2001-01 至 2026-11；2026-12-18 下載 | 政府資料開放授權條款-第1版 |
| USDT/TWD 掛單簿衍生之逐筆滑價 | MAX、BitoPro 公開 API；本隊計算 | `processed/slippage_samples.csv`、`slippage_by_amount.csv` | 2026-12-18 17:24 至 12-19 16:06（UTC+8），145 個時點 | 只附本隊計算之滑價，不再散布原始掛單簿快照 |
| 成本參數（25 項另加匯率） | 公開牌告、費率表、主計總處；部分為情境假設 | `../config/cost_params.json` | 逐項標示來源與證據等級 | — |
| 穩定幣法制生效日 | 各國主管機關 | `../config/treatment_events.csv` | 附官方連結 | — |

所有輸入檔的 SHA-256 記錄於 `reference/data_sha256.json`，`reproduce.sh` 第一步即逐檔核對；不符者表示不是報告所用的版本。央行與財政部資料會按月更新，若要改用最新資料，可執行 `bash exp3_econometrics/run_exp3.sh fetch`，但結果將與報告不同。

## 5. 引用之先前實測（A 級輸入）

報告中下列數字來自本隊先前完成的系統實作與實驗，程式與一鍵驗證在 [`Liu-you-teng/zk-tradeguard-replication`](https://github.com/Liu-you-teng/zk-tradeguard-replication)（commit `475e3c4`）。本儲存庫只把它們當作輸入參數（`config/cost_params.json`）。Elliptic 資料集未取得再散布授權，因此不在此重跑。

| 參數 | 數值 | 報告位置 | 該儲存庫的驗證項目 |
|---|---|---|---|
| AI 人工複查降幅 δ（召回率 0.9，隨機森林對規則式） | 53.4%（時間步整塊 bootstrap 95% CI 40.0%–72.8%） | 3.3、5.4、附錄 A1 | `exp1.elliptic.review_reduction_at_recall_0_9`、`exp4.elliptic.red90_rf` |
| PR-AUC 差（隨機森林－規則式） | 0.128（95% CI 0.105–0.151） | 6.2 | `exp4.elliptic.prauc_diff` |
| Groth16 約束數、證明大小 | 37,796；256 bytes | 5.4 | `exp2.n_constraints`、`exp2.proof_bytes` |
| 證明、鏈下驗證時間（中位數） | 434 ms、18.9 ms | 5.4 | `exp2.prove_ms_median`、`exp2.verify_ms_median`（與硬體有關，不評分） |
| 清算交易 gas（本機中位數；公式值） | 325,930；313,080（+4.1%） | 第 4 章 | `exp5.gas.settle_median`、`exp2.settle_tx_gas_est` |
| Base Sepolia 上鏈確認時間（中位數） | 1,821 ms | 5.4 | `reference/testnet_deployment.json` |

## 6. 比對規則與隨機性

- 把重跑值四捨五入到報告印出的位數，與報告數字完全相同才算 PASS；文字敘述的界限（例如「不超過 0.04%」）以真假判定。
- 原始輸入檔 SHA-256 不符為 FAIL；由腳本重建的中間檔（`data/processed/` 的面板等）與 lab-509 原始執行比對，不符只列 WARN，因不同套件版本的浮點輸出格式可能不同，最終以報告數字比對為準。
- 固定亂數種子：wild cluster bootstrap 與隨機化推論 20261215；蒙地卡羅 20261216；實測滑價蒙地卡羅 20261219。部分識別為頂點窮舉，沒有隨機性。

## 7. 目錄

```
reproduce.sh                       一鍵重現與比對
env/requirements.txt               套件版本下限
reference/
  data_sha256.json                 輸入檔與中間檔 SHA-256
  paper_values.json                報告數字清單（363 項）
exp3_econometrics/
  config/                          成本參數、處理時點、Go/No-Go 門檻、國家對照
  data/raw/                        央行與財政部原始資料快照
  data/processed/slippage_*.csv    實測滑價（其餘中間檔由腳本重建）
  exp3/                            估計量與成本模型（DID、事件研究、wild bootstrap、部分識別）
  scripts/                         a01–a08 資料與 DID、b01–b03 成本模組、c01 圖、v00–v01 核對
  tests/                           單元測試
outputs/、logs/                    執行後產生（不進版控）
```

## 8. 限制

1. 國別收匯只有年資料，處理國 11 個，MDE 為 0.382 個對數點；DID 結果為相關證據，不作因果推論。剔除美國、只用完整年度與剔除新加坡為結果產出後補做的規格（`a08`），非事前分析計畫所列。
2. 銀行固定成本、存款利差、停留天數與出口商時間成本為情境假設（附錄 A1 之 C 級），結果以識別集合呈現。
3. 掛單簿只取樣一個週五夜間與週六共約 22.7 小時、兩家交易所；BitoPro 公開 API 只回傳前 30 檔買盤。
4. 零知識合規通道為概念驗證（單機模擬信任設定、測試網部署）；本研究只使用其實測時效與 gas 作為參數。
5. 門檻與修訂日期記錄於設定檔內；本儲存庫建立於 2026 年 12 月 20 日，較早的修改紀錄保存在團隊工作站。

## 9. 授權與 AI 使用

授權見 [`NOTICE.md`](NOTICE.md)。本研究使用生成式 AI 工具 Claude（Anthropic）協助程式撰寫、文件整理與文字修訂；所有程式由團隊在 lab-509 執行並審視輸出，報告數字皆取自程式輸出並由本儲存庫重算。詳見書面報告第 8 章 AI 工具使用聲明書。

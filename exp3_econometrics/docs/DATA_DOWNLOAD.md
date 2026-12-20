# 資料下載說明

## 1. 央行出進口外匯收支統計（自動）

`bash run_exp3.sh fetch` 會下載已核實檔名的檔案：
- FTDOpenData003/004：東協以外亞洲（中國大陸、香港、日本、韓國）
- FTDOpenData005/006：東協 10 國
- FTDOpenData022/023：付款方式

其餘資料集（美洲 80794、歐洲 80795、中東 80797、主要地區 81030、概況 7233、幣別 80798）會依序以 data.gov.tw API、資料集頁面、編號探測找出檔名。

**一定要人工核對** `data/raw/cbc/discovery_report.csv`：
1. `scope_by_header` 與 `scope` 一致。
2. 出口／進口方向（`flow`）正確。推定者 `inferred_flow=True`；若錯，直接改 `resolved_resources.json` 的 `flow`。
3. `first_month`／`last_month`、`first_year`／`last_year`：確認央行國別檔有沒有多年月資料。這決定 G1，也就是月面板還是年面板。

若 lab-509 也連不到央行網站，可在瀏覽器下載同名 CSV 放進 `data/raw/cbc/`，再跑 `python scripts/a01_fetch_cbc.py --offline`。
下載頁：https://data.gov.tw/dataset/80793 、/80792 、/80794 、/80795 、/80797 、/80799 、/81030 、/7233

## 2. 國別出口（建議：財政部統計處開放資料，兩個 CSV 直接下載）

資料集「進出口貿易值_按洲別／國別分（CY2001~）」：https://data.gov.tw/dataset/15392
- 出口：`u2010ex.csv`；進口：`u2010im.csv`。在資料集頁面的「資料資源下載網址」點 CSV 即可。
- 單位千美元，出口 FOB、依最終運銷地分國別；政府資料開放授權條款第 1 版，可附出處放進重現包。
- 直接放進 `data/raw/customs/`，不需改檔名或格式。單位由第一欄標題 `(Unit: US$ Thousand)` 自動讀取；若另設 `CUSTOMS_UNIT` 且與標題不一致，a02 會停下來報錯。
- a02 會自動辨識「中國大陸(千元)」這類欄名、表頭上方的標題列，並略過年合計列、「2026年累計至11月」這類累計列與註腳。檔名結尾 `im.csv` 會視為進口。
- 2026-12-18 實檔核對（12/18 下載版）：Big5 編碼、204 欄、338 列；36 國全數對到、無重複欄；2001-01 至 2026-11 共 311 個月；2018 年起 36 國無缺值、無負值，汶萊進口有 1 個月為 0（取對數時自動當缺值）；2014 年起年合計列等於 12 個月加總，累計列等於 1–11 月加總。
- `outputs/exp3/manifests/manifest_a02_ingest_customs.json` 會自動記下兩檔的 SHA-256；論文另寫「資料下載日」。

此來源沒有國別×HS 章別，因此 ICT 占比控制（選用）仍需用下面的關務署資料庫另查；時間不夠可以略過。

## 2b. 關務署資料庫（只有需要 HS 84/85 國別資料時才用）

資料庫：財政部關務署「進出口貿易統計」（https://portal.sw.nat.gov.tw/APGA/GA35 ；統計背景說明見主計總處預告統計資料發布時間表）。注意：關務署網站「資訊匯流 > 資料下載 > 檔案下載」放的是稅則與 HS 對照表，不是貿易統計。

需要的查詢（皆為**美元**、**按月**、**2018 年 1 月至最新月**）：

| 檔案 | 貿易別 | 國家 | 貨品 | 必要性 |
|---|---|---|---|---|
| `customs_exports.csv` | 出口（含復出口與否請記錄） | config/country_map.csv 的 36 國 | 全部貨品合計 | 必要 |
| `customs_exports_hs8485.csv` | 出口 | 同上 | HS 第 84、85 章（各一列） | 選用：ICT 占比控制 |
| `customs_imports.csv` | 進口 | 同上 | 全部貨品合計 | 選用：進口端對照 |

國家口徑：出口按「最終目的地國」，央行收匯按「資金來源國」。這是已知口徑差異，見 README 限制 1。

### 範本長表（建議格式）

若匯出檔格式不同，最簡單的做法是在試算表整理成以下長表後另存 UTF-8 CSV：

```csv
period,country,value,unit,flow,hs
2026-10,美國,12345678,USD_thousand,export,TOTAL
2026-10,美國,9876543,USD_thousand,export,85
2026-10,越南,345678,USD_thousand,export,TOTAL
```

- `period`：2026-10 或 115年10月 都可以。
- `country`：中文國名，別名表見 `config/country_map.csv`；未對應的國名會列在 WARN。
- `unit`：USD、USD_thousand 或 USD_million。
- `flow`：export 或 import（可省略，依檔名判斷）。
- `hs`：TOTAL、84 或 85（可省略，預設 TOTAL）。

寬表（第一欄期間、其餘欄為國名）也可以，執行時加 `CUSTOMS_UNIT=USD_thousand`。

### 授權

央行與 data.gov.tw 資料適用政府資料開放授權條款第 1 版，可附出處再散布。關務署資料放入公開重現包前，請先確認其授權條款；若不確定，重現包只附查詢條件與本說明。

## 3. 交易所掛單簿

本研究以 `scripts/a06_sample_orderbook.py` 於 2026-12-18 17:24 至 12-19 16:06（UTC+8）取樣 MAX 與 BitoPro 的 USDT/TWD 掛單簿（設定每 10 分鐘一次、144 次；另含正式取樣前 1 分鐘的測試 1 次，共 145 個時點），計算賣出 1,000 至 250,000 美元 USDT 時依買盤逐檔成交的均價相對於中價的偏離。儲存庫附逐筆結果 `data/processed/slippage_samples.csv` 與摘要 `slippage_by_amount.csv`；原始掛單簿快照不再散布。

重新取樣的指令如下；市場狀況不同，結果會與報告不同：

```bash
python scripts/a06_sample_orderbook.py --n 144 --interval 600
bash run_exp3.sh moduleB
```

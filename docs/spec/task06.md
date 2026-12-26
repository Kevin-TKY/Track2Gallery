# Task 06　加速 YOLOv5 與 Person Re-ID 推論

## 1. 任務與成功標準

在 Track2Gallery 正式推論流程中支援 Apple Silicon 的 PyTorch MPS。目標機器為 MacBook M5 Max、32 核心 GPU、36 GB 統一記憶體。讓 YOLOv5 與 Layumi Re-ID 可獨立使用 CPU、MPS 或 CUDA，以同一段影片的實測選出最快且結果可信的配置。

只讀取 `AGENTS.md`、本規格、現有程式與相關測試。沿用 Git 歷史，不重新初始化、不重跑歷史任務。先找出 CLI 與 Python API 共用的模型載入、推論、NMS、裁切、特徵提取、快取及計時路徑。記錄現行 CPU 基準再更動。若 Task 05 尚未落地，不必先完成 Task 05，請在現有推論流程完成裝置支援和無快取基準測試，列出待接的快取欄位。

本次允許修改 Track2Gallery 內的推論程式，包括已整合的第三方模型定義。上游 test.py 僅供查考。若正式流程沒有呼叫它，勿修改無關檔案。優先在專案內的模型介面解決問題，必要時對相容版本製作最小可追溯修補，保留來源、版本、版權及授權聲明。勿直接編輯舊專案、site-packages 或既有權重。無須重新訓練或再做 pickle 轉換。

**驗收分三層。** 確認模型實際在指定裝置執行，確認同一批輸入的數值及最終結果，再比較耗時。僅通過裝置檢查不能宣稱已加速。

## 2. 裝置選擇與設定

沿用現有設定格式和 CLI。以下 YAML 示意等價欄位，若既有名稱不同則沿用並記錄對照，不建立兩套設定來源。

```yaml
runtime:
  device: auto
  precision: float32
detection:
  device: mps
reid:
  device: mps
  batch_size: 32
```

- 支援 `auto`、`cpu`、`mps`、`cuda`。未指定模組裝置時繼承全域值。明確的模組設定覆寫全域設定。若提供 CLI 參數，優先順序為模組 CLI、全域 CLI、模組設定、全域設定、預設 auto。保留舊版 CPU 設定的行為。
- auto 依序檢查 CUDA、MPS、CPU。使用 `torch.cuda.is_available()` 與 `torch.backends.mps.is_available()`，處理沒有 MPS 屬性的環境。明確指定不可用的裝置時清楚失敗，不能偷偷改用 CPU。錯誤須指出模組、要求的裝置與修正方法。
- 使用既有可用的 PyTorch 環境。記錄 Python、系統架構、macOS、torch、torchvision 版本及 MPS built、available。若 Mac 上的 Python 以 x86_64 執行，先核對實際架構與安裝環境。只在必要時調整專案依賴，使用 uv 同步 lockfile。
- 維持 FP32。第一輪不開啟 FP16、autocast、量化、torch.compile 或其他會混淆比較的最佳化。不要強制設定全域預設裝置。不得改動現有門檻、輸入解析度或配對規則來取得加速。
- 不在程式或 shell 設定中全域開啟 `PYTORCH_ENABLE_MPS_FALLBACK=1`。基準測試使用未開啟隱式 fallback 的新程序。若某運算不支援 MPS，先嘗試等價的 PyTorch 運算，否則將必要步驟明確留在 CPU 並記錄邊界與原因。非預期例外不得一律吞掉後重跑 CPU。

## 3. 實作要求

### 3.1 共用裝置處理

建立共用的裝置解析函式。每個模型只需在初始化時完成權重載入、裝置配置與 `eval()`，推論使用 `torch.inference_mode()`。保留既有安全載入及校驗流程。允許先在 CPU 讀取 state_dict，再一次移動完整模型。不要因為看到 `map_location="cpu"` 就判定推論仍在 CPU。

檢查真正會執行的路徑。下表列出常見修改位置。

| 現有寫法或情況 | 修改原則 |
| --- | --- |
| `model.cuda()`、`model.cpu()` 寫死 | 初始化時以 `model.to(device).eval()` 選擇裝置。 |
| `img.cuda()`、`Variable(img.cuda())` | 將整批影像一次搬到目標裝置，使用標準 Tensor。 |
| `torch.FloatTensor(n, d).zero_().cuda()` | 在輸入同一裝置配置，例如 `x.new_zeros((n, d))`，確認所需 dtype。 |
| forward 裡的 `arange`、`zeros`、索引、mask | 明確沿用參照 Tensor 的 device，索引保留整數、mask 保留布林型別。 |
| 常數、anchors、grid、未註冊的 Tensor 容器 | 優先使用既有 buffer 機制。必要時安全重建暫存，避免改變 checkpoint keys。 |
| 每張圖呼叫 `.cpu()`、`.numpy()`、`.item()` | 能批次處理就批次搬回，避免在 forward 迴圈中反覆同步。 |

模型第一次實際 forward 時，在除錯紀錄核對代表性參數、輸入、模型內必要的暫存及輸出張量裝置。不能只列印設定字串。任何預期的 CPU 輸出轉換都應在這項檢查之後。

### 3.2 YOLOv5

1. 保持既有色彩轉換、letterbox、正規化和輸出解碼。檢查 Detect 層不同尺寸下的 grid、anchor_grid、stride 及相關 buffer，避免殘留 CPU Tensor。
2. 在選定裝置做一次神經網路前向計算。每個未命中快取的影格只推論一次。保留 NMS 前完整候選、影格順序及原始索引。
3. 基準方案把解碼後的候選按批搬回 CPU 一次，交給既有雙 NMS、加權合併、遮擋清單、位置匹配與追蹤。兩個分支共用同一份來源，禁止因切換裝置重跑模型。不要為了使用 GPU 而逐框搬移資料。
4. 保留現有偵測批次設定。若量測顯示資料搬移或模型利用率為瓶頸，可另測小批次，需維持影格映射、限制記憶體並獨立回報，不與相同批次的裝置比較混在一起。

### 3.3 Layumi Re-ID

1. 找出實際特徵提取程式。保留既有 backbone、特徵層、裁切方式、resize、色彩順序、正規化、翻轉或多尺度流程和特徵分數定義。若原本未開啟某項增強，不要新增。
2. 將必要端點或快取未命中的輸入依原順序分批。模型、輸入、累加器和正規化運算放在同一裝置。保留最後不足一批的樣本，正確處理空輸入、同圖重複請求及單張批次。輸出維度依現有模型取得。
3. 以整批為單位將最終 embedding 搬回 CPU，依原請求順序回填，沿用原相似度及 Greedy 關聯流程。禁止逐張重新載入模型或每批清空 MPS 快取。
4. 第一輪比較時 CPU 與 MPS 使用相同 batch size。另在固定輸入上測試 8、16、32、64 中至少兩個可行批次。若資料不足，重用固定裁切做獨立吞吐量測試，標明為模型微基準。遇記憶體不足，記下失敗組合並降低批次，避免無界預載。

## 4. 快取與實驗紀錄

若已有 Task 05，整合至現有 config、metadata 與 metrics。記錄每個模型的 requested device、resolved device、實際 forward device、dtype、batch size、推論數、CPU 後處理及 fallback。全數快取命中時標為未執行 forward，分開記錄快取產生時的裝置。

- 以實際解析的後端、精度、權重與會改變結果的推論設定分別識別 detector cache 與 Re-ID cache。只有 `auto` 字串不足以辨別後端。舊快取缺必要識別時視為不相容。
- 只改 Re-ID 裝置時仍可共用 YOLO 結果。改 YOLO 裝置時重新產生該後端的原始候選。若裁切內容與 Re-ID 鍵不變，已有 Re-ID 特徵仍可沿用。
- 不將裝置資訊混入 identity、tracklet 或原始框 ID。保持 `off`、`auto`、`readonly` 的既有語義。效能量測一律使用 `off`，並用實際 forward 計數確認。

## 5. CPU 與 MPS 驗證

### 5.1 正確性

先在 CPU 上跑現有回歸測試。再建立相同輸入的對照，將模型差異與下游決策分開檢查。

| 層級 | 比較內容 |
| --- | --- |
| YOLO | 固定影格與前處理，比較 NMS 前的形狀、原始索引、有限值、框座標與分數誤差。 |
| Re-ID | 固定同一批裁切圖，逐張比對 embedding 維度、有限值、最大絕對差和 cosine similarity。零向量獨立回報。 |
| 整體 | 比較兩組 NMS 結果、剔除原因、保留框、軌跡成員、身份分組、輸出圖片數量與最終配對。 |

在跑對照前定義浮點容差，分別處理像素座標、機率及特徵，回報實際最大值與分位數。不可為了讓測試通過而事後放寬門檻。若結果不同，用幀號和原始索引定位第一處差異，列出是否跨過信心、IoU、遮擋或關聯門檻。身份 ID 若只是重新編號，另比較成員集合。未釐清的差異不可標記為完全等效。

### 5.2 效能量測

使用同一段獲授權的影片、相同權重、相同幀區間、FP32、批次、設定和匯出選項。選有多位人物與多條軌跡、確實觸發 Re-ID 的片段。保留原始 CPU 結果，另用改版後的 CPU 路徑作為裝置比較基準。

| 組合 | YOLOv5 | Re-ID | 用途 |
| --- | --- | --- | --- |
| A | CPU | CPU | 相同版本基準 |
| B | MPS | CPU | 量測偵測加速 |
| C | CPU | MPS | 量測特徵提取加速 |
| D | MPS | MPS | 量測完整 GPU 推論 |

- 每組先預熱模型至少 3 次，再以相同短片正式量測至少 3 輪，交錯各組順序。預熱不寫入快取或本次輸出。使用全新輸出目錄避免覆寫。報告各組中位數和範圍。
- 使用 `time.perf_counter()`。MPS 計時區間的起點與終點都呼叫 `torch.mps.synchronize()`，CUDA 使用對應的同步 API。只在量測邊界同步。分階段剖析可以獨立跑，避免逐幀同步扭曲端到端成績。
- 分開記錄模型載入及首次推論、YOLO 前向、Re-ID 前向、資料轉移、NMS 與篩選、解碼與匯出。端到端主指標採模型預熱後，從開啟影片到完成輸出並關閉檔案的實際時間，另報冷啟動成本。
- 至少回報實際影格數、Re-ID 圖片數、兩模型 forward 次數、端到端秒數、FPS、Re-ID 圖片每秒及相對 A 的加速倍數。FPS 為影格數除以端到端秒數，加速倍數為 A 的中位秒數除以該組中位秒數。若沒有 Re-ID 請求，不可宣稱該模組已加速。
- 用已通過結果核對的組合選擇推薦設定。若混合配置更快，推薦混合配置。若 MPS 沒有改善，回報量測瓶頸與結果，不假設 GPU 必然較快。

## 6. 測試、交付與提交

- 預設 CI 可在 CPU 測試各裝置解析、指定不可用裝置、混合設定、舊設定相容性、batch 尾端、原始索引、資料順序及兩層快取失效。模擬可用性只測選擇邏輯，不可當作 MPS 實測。
- 加入有硬體才執行的 MPS 測試。實機和權重可用時，務必執行四組比較。若執行環境看不到 GPU 或缺少真實模型，仍完成其他可驗證工作，提供同一條可重跑基準的本機命令，清楚標示未驗證項目。
- 讓使用者可用既有 CLI 或小型基準腳本重跑比較。只共用正式 pipeline，不另寫模型實作。將每輪結果與彙總 CSV 或 JSON 放在被忽略的 outputs/ 下，勿提交原始輸出。
- 更新現有 README、裝置設定範例與 roadmap 的 Task 06 紀錄。提供 CPU、全 MPS、混合配置的可用指令，以及如何確認實際裝置。保留本機既有 CPU 設定，另提供推薦設定，除非使用者明確要求覆寫。
- 按 AGENTS.md 跑完整測試、Ruff 及 Git diff 檢查。審查後只提交本次變更至本地，建議標題為 `feat: support independent MPS inference for YOLOv5 and Re-ID`。不得提交個人設定、模型、影像、快取或私人路徑，不 push、不發布。
- 最後回報修改位置、實際裝置、四組效能表、數值與身份差異、推薦裝置與 batch size、可直接使用的啟動命令、測試結果與 commit。

## 參考文件

- [PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)
- [PyTorch MPS synchronize](https://docs.pytorch.org/docs/stable/generated/torch.mps.synchronize.html)
- [Layumi 推論程式](https://github.com/layumi/Person_reID_baseline_pytorch/blob/master/test.py) 與 [MIT 授權](https://github.com/layumi/Person_reID_baseline_pytorch/blob/master/LICENSE)
- [YOLOv5 後處理](https://github.com/ultralytics/yolov5/blob/master/utils/general.py)

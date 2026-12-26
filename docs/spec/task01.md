# Task 01　盤點舊版、匯入權重與建立短期軌跡

## A. 先盤點舊版並匯入本機資料

依 START_HERE.md 選擇舊版位置。只讀舊碼，不執行。若找不到舊版，記錄缺件並繼續 B 部分。若日後補齊，只重做未驗證的部分。

- 開始前執行 `git status --short`、`git check-ignore -v -- data/legacy/ weights/ outputs/` 和 `git ls-files -- data/legacy weights outputs`。確認本機資料位置受忽略且沒有已追蹤的私人檔案。若有衝突，停止受影響的複製操作，繼續可行的唯讀分析。不要自行移除已追蹤檔案。
- 不要執行舊專案腳本、安裝舊環境、使用不受限的 pickle 載入、將原始影像寫入版本庫、連網上傳、push 或發布 release。此任務的本地 commit 依 AGENTS.md 執行。使用相對路徑，任何可提交的文件都要移除本機使用者名稱、私人連結和訪客資訊。

### A1. 沿實際推論路徑找模型

1. 從 `_2_0_person_detect.py` 找出入口人物偵測使用的模型、最終參數與權重。注意人物偵測和時間辨識可能使用不同模型。
2. 從 `_2_3_login.py` 的 `reid.generate_result_test.step3()` 向下追蹤，檢查參數覆寫、模型目錄、設定檔、實際 checkpoint 選擇、模型建構、輸入尺寸、色彩順序、正規化、特徵層、評分公式及方向。與 `_3_0_identity_recognition.py` 的跨攝影機路徑分開。依找到的實際目錄調整大小寫和路徑。
3. 查找對應訓練設定、執行指令或日誌。列出資料來源、上游版本及修改。沒有證據就填 unknown，不能從檔名推斷訓練資料或授權。門檻 0.58 僅作為舊版參考。
4. 對每一項結論附來源相對路徑和行號或設定鍵。若多個權重無法辨別，列為候選並指出需要哪些證據。不可依檔案大小、時間、best 或 last 猜選。

### A2. 匯入與驗證

- 只把有載入證據的權重逐一複製到 `weights/detector/` 和 `weights/reid/`，保留原始檔名。必要的模型設定可以一併放在本機對應資料夾。不要複製整個第三方 repo、原始資料集或整批訓練快照。不要使用指向舊專案的符號連結。
- 分塊計算來源與目標的 SHA-256，核對檔案大小及雜湊。已有相同內容就跳過，遇到同名不同內容則保留原檔並回報，不覆寫。雜湊一致只證明複製正確。
- 模型載入驗證安排在 Task 03。若目前環境已具備安全且相容的載入方式，可提早用 CPU 和合成資料檢查權重與網路架構是否相符，記錄輸出形狀、有限性與特徵維度。若缺環境或需執行未審查的程式才可載入，記錄 unverified 及原因。分開報告檔案驗證、模型載入、實際影片比對三個層級。
- 在 `configs/models.local.example.json` 記錄角色、相對目標路徑、位元組數、SHA-256、架構、必要前處理、驗證狀態和發布條件。未知值用 null。只放可分享的設定。可識別原始資料的路徑或日誌只留在被忽略的 `outputs/legacy-audit/`。
- 產出 `docs/legacy_import_report.md`，摘要模型選擇證據、相容性、缺件與重現步驟。文件不得宣稱已取得權重再發布權限，除非有明確證據。新程式日後須能脫離舊專案執行。

將實際設定及原始位置保存在本地 outputs/legacy-audit/，可分享的設定才進 configs/。必要檔案若為指向外部的符號連結，先確認解析後仍在已指定的舊資料範圍內。舊版只有中心點或流水號的圖片不可拿來虛構完整框。完整欄位對照見 [Task 03](task03.md)。

## B. 從人物偵測框建立短期軌跡

### 1. 交付目標

實作一個可單獨測試的 Python 函式 `build_tracklets`。給定單支影片的已偵測人物框，回傳通過品質篩選的短期軌跡，以及每個被排除的框和原因。即使兩段軌跡可能屬於同一人，此階段仍保留各自的軌跡 ID，交給 Task 02 判斷。

先讀根目錄的 `AGENTS.md`。本節只需要 Python 標準函式庫與既有的開發工具。輸入直接使用記憶體中的資料，無須影片、模型、GPU、存取舊 repo 或下載權重。不要實作 YOLO、Re-ID、圖像裁切、跨軌跡合併、YAML 載入或 CLI 新選項。

## 2. 對外介面

建立下列可匯入的名稱。可使用 dataclass，內部輔助函式由實作者決定。

| 位置 | 內容 |
| --- | --- |
| `src/track2gallery/structures.py` | `BoundingBox`、`Detection`、`Tracklet`、`TrackingResult` |
| `src/track2gallery/config.py` | `TrackingConfig`，集中管理本頁預設值 |
| `src/track2gallery/filtering/` | 尺寸、重複框、遮擋篩選 |
| `src/track2gallery/tracking/centroid.py` | `build_tracklets` 與中心距離匹配 |
| `tests/unit/` | 針對各條規則的單元測試 |
| `tests/integration/test_tracklets.py` | 讀取既有 JSON 測資，驗證完整輸出 |

Python 呼叫範例

```python
from track2gallery.config import TrackingConfig
from track2gallery.structures import BoundingBox, Detection
from track2gallery.tracking.centroid import build_tracklets

detections = [
    Detection(1, 0, BoundingBox(100, 20, 200, 260), 0.95),
    Detection(2, 1, BoundingBox(110, 20, 210, 260), 0.91),
]
result = build_tracklets(detections, TrackingConfig())
assert [d.detection_id for d in result.tracklets[0].detections] == [1, 2]
assert result.rejected == {}
```

| 型別 | 欄位與約定 |
| --- | --- |
| `BoundingBox(x1, y1, x2, y2)` | 有限像素座標，左上含、右下不含。寬為 x2 − x1，高為 y2 − y1，中心取兩端平均，保留小數。 |
| `Detection(detection_id, frame_index, bbox, confidence)` | ID 為此影片內唯一的非負整數。影格從 0 起算，允許跳號。信心分數為 0 到 1 的有限數值。 |
| `Tracklet(tracklet_id, detections)` | ID 從 1 起算，保留按影格嚴格遞增的完整 Detection。提供 `start_frame` 和 `end_frame` 屬性。 |
| `TrackingResult(tracklets, rejected)` | 軌跡依建立順序排列。`rejected` 為 `dict[int, str]`，鍵是偵測 ID。每個框只能出現在一條保留軌跡中，或有一筆排除原因。 |

接受任意順序的 Detection 序列。不得修改呼叫端資料。重複 ID、負影格、非有限數字、超界信心分數、負座標、零或負寬高均拋出 `ValueError`，訊息須可判斷出錯欄位。空輸入回傳空結果。

## 3. 預設設定與處理順序

| TrackingConfig 欄位 | 預設值 | 行為 |
| --- | ---: | --- |
| `min_area` | 24000 | 面積等於門檻時保留 |
| `min_aspect_ratio`、`max_aspect_ratio` | 1.3、3.5 | 高除以寬，包含兩端 |
| `duplicate_threshold` | 0.85 | 嚴格大於時視為重複框 |
| `overlap_threshold` | 0.25 | 嚴格大於時排除互相遮擋的兩框 |
| `max_distance` | 60.0 | 中心距離須嚴格小於此像素值 |
| `max_frame_gap` | 3 | 當前幀號減最後一次匹配幀號，上限含 3 |
| `min_tracklet_length` | 2 | 至少包含兩個有效框 |

這些是登錄模組的可調基準值。舊版偵測階段另有 35,000 像素面積限制和場館專屬規則，本任務不套用。設定需拒絕不合理的值，例如負面積、非正距離、反向比例範圍、非正整數的長度或幀差。兩個重疊門檻須滿足 `0 <= overlap_threshold < duplicate_threshold <= 1`。

### A. 逐幀篩選

1. 依幀號遞增處理。先排除面積或高寬比不合格的框，原因為 `quality`。信心分數只用來選擇重複框的保留者。
2. 對同幀兩框，取交集面積分別除以各自面積，得 `r_a`、`r_b`。無交集或僅邊界接觸時分數為 0。若較大比例 > 0.4 且較小比例 < 0.2，沿用原方法指定分數 0.7，否則取兩比例的算術平均。此分數不同於 IoU。
3. 依信心分數高到低、同分按偵測 ID 小到大處理。若當前框與任一已保留框的分數超過重複門檻，排除當前框並記為 `duplicate`。
4. 對去重後的同幀框逐對計分。分數超過遮擋門檻就標記雙方為 `overlap`。完成所有比較後一次排除，避免迭代中刪除造成漏判。禁止枚舉全部子集合。

### B. 追蹤與收尾

1. 在每個有效幀，依軌跡建立順序逐條處理。只考慮幀差在 1 到 `max_frame_gap` 之間的既有軌跡。逾期軌跡保留歷史，永久停止匹配。
2. 以軌跡最後一框的中心，尋找本幀尚未使用、距離符合限制的最近框。距離相同時選較小的偵測 ID。每條軌跡每幀最多加入一框，每個框最多使用一次。
3. 剩餘框依偵測 ID 遞增建立新軌跡。新 ID 單調遞增，不回收。跳過的幀不補框。必須處理最後一個有效幀。
4. 所有幀結束後，移除長度不足的軌跡，將其中每個框記為 `too_short`。其餘軌跡沿用原 ID，允許跳號。

去重順序、平手規則及完整處理最後一幀是新版明確訂定的行為。請勿為追求舊版逐檔一致而重現漏幀或依賴資料夾順序的行為。

## 4. 驗收測試

使用 [固定測資](../../tests/fixtures/task01.json) 的 `columns` 讀取各列，建立 Detection。測試程式負責轉換 JSON，核心函式不應讀檔。比較輸出時注意 JSON 物件的鍵是字串，需將預期的排除 ID 轉成整數。

| 軌跡 ID | 預期偵測 ID | 起訖影格 |
| --- | --- | --- |
| 1 | 1、3、8 | 0–4 |
| 2 | 2、5、9 | 0–4 |
| 3 | 11、13 | 8–9 |

總計 13 框，保留 8 框。排除 4（重複）、6 和 7（遮擋）、10（尺寸）、12（過短）。第 1 幀到第 4 幀可接續，第 4 幀到第 8 幀必須新開軌跡。若漏掉最後一幀，軌跡 3 會消失。

除固定測資外，請新增小型案例，至少涵蓋以下情況。

- 空輸入、全部遭排除、單幀、最後一幀新增或接續，以及前述無效輸入。
- 重疊分數等於 0.25 時保留，等於 0.85 時按遮擋處理。另測完全重疊、邊界接觸、不對稱遮擋與三框連鎖遮擋。
- 距離恰好 60 時不連接。測試兩條軌跡競爭一框、同距離、同信心分數、覆寫設定後結果改變。
- 將固定資料反序及固定種子打亂，應得到相同結果。驗證每個輸入 ID 恰好出現一次，沒有重用或遺失。

## 5. 完成條件

在 repo 根目錄執行下列指令並確認全部通過。新增測試必須驗證實際演算法，不得把固定答案寫入產品程式。保留既有 CLI 測試。

```bash
uv sync --locked
uv run --locked ruff format --check src tests scripts
uv run --locked ruff check src tests scripts
uv run --locked pytest -q tests
```

交付時列出修改檔案、測試結果、固定案例的軌跡與排除數量，以及偏離規格之處。依 AGENTS.md 完成本地提交後繼續 Task 02。請分開報告本機匯入狀態與合成演算法驗收。

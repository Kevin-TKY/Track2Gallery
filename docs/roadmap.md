# Track2Gallery 開發計畫

目標是將單支影片轉成每人一個資料夾的 JPG 圖庫，並保留逐幀時間、位置與每次配對的依據。身份編號限單次影片，不涵蓋博物館地圖、停留分析或跨攝影機搜尋。

## 本地提交順序

先照 [AGENTS.md](../AGENTS.md) 驗證起始套件，建立第一個 commit，接著連續完成各 Task。每次提交前更新此表的狀態與證據。用「合成驗收通過，待實測」標明外部依賴缺口。

| 階段 | 本地 commit 建議標題 | 驗收基準 | 狀態 |
| --- | --- | --- | --- |
| 起始 | chore: initialize Track2Gallery and define implementation tasks | 套件安裝、CLI 版本與說明、Ruff、pytest | 完成：`86a94fa` |
| [01](spec/task01.md) | feat: document legacy assets and build filtered tracklets | 盤點來源與權重、13 框形成 3 條軌跡 | 合成驗收通過：42 tests；固定案例 3 軌跡 / 8 保留 / 5 排除。權重 SHA-256 已核對。模型載入與真實影片待 Task 03 |
| [02](spec/task02.md) | feat: associate tracklets using temporal and appearance constraints | 6 條軌跡形成 4 個身份，時間衝突不配對 | 合成驗收通過：固定案例 4 身份；Task 01 串接為 2 身份、5+3 框。舊版分數為 L2 特徵點積，門檻 0.58 且須嚴格大於 |
| [03](spec/task03.md) | feat: integrate video inference and export traceable galleries | 合成短片 2 人、8 張圖，另列真實權重與影片實測 | 合成驗收通過。本機實測：3743 偵測 / 48 軌跡 / 6 身份 / 1997 張圖。舊版同片決策對照仍缺參考輸出 |
| [04](spec/task04.md) | feat: filter Re-ID candidates with dual NMS and occlusion matching | 固定案例只保留未遮擋 Primary 框；舊流程測試維持原答案 | 合成驗收通過：固定案例只保留框 4，推論一次。本機同一 60 秒片段：雙 NMS Primary 64 / too_small 0 / border 14 / overlap 0 / 送入追蹤 50 / 圖庫 50 / Re-ID 端點 2；舊流程偵測 87 / 圖庫 63 / Re-ID 端點 8。抽查顯示舊流程保留了貼底截斷框，雙 NMS 以 border 排除。不可只憑張數下降判定品質提升 |

## 舊版資料怎麼用

1. Task 01 追蹤實際模型載入路徑、複製必要權重至本機，將證據整理至 docs/legacy_import_report.md。
2. Task 02 核對 Re-ID 前處理、分數方向與門檻，測試合併決策。
3. Task 03 實際載入模型並檢查 JPG、時間與座標。確認不再依賴舊版資料夾。

先交付可重現的 Greedy 基準。多張代表圖、其他追蹤法和全域最佳化留待後續比較。

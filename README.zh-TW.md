# Track2Gallery

[English](README.md) | **繁體中文** | [日本語](README.ja.md)

[![Checks](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Kevin-TKY/Track2Gallery/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-AGPL--3.0--only-176858)](LICENSE)

Track2Gallery 從單一影片中擷取人物影像，依辨識結果為**每個人建立一個資料夾**。即使有人離開畫面後再度出現，系統仍能將前後的影像歸入同一個圖庫。每個圖庫的 ID 只在該次影片處理中有效。

YOLOv5 負責逐幀偵測人物。追蹤器根據**位置**的連續性，將偵測結果串成短軌跡。要重新連接中斷的軌跡時，系統先排除**時間**上重疊的候選對象，再利用針對人物重識別（Re-ID）訓練的 Swin Transformer 提取**外觀**特徵，比對其餘候選對象。

## 重新連接中斷的人物軌跡

### 建立短軌跡

**短軌跡**（tracklet）由一連串位置相近的偵測結果組成。追蹤器會比較相近幀之間的偵測框中心，在距離限制內，將尚未分配且距離最近的偵測框接到軌跡末端。

下圖中，追蹤器一開始以 T1 和 T2 分別追蹤兩人。兩人交錯時，第 2、3 幀的裁圖都混入了另一人的部分影像，因此系統將這些裁圖剔除。第 4 幀重新開始追蹤，形成 T3 和 T4。穿綠衣的人隨後離開畫面，在第 7 幀重新出現，形成 T5。

![五條短軌跡分成兩個圖庫。紅叉標示第 2、3 幀被剔除的裁圖。箭頭將 T1、T3、T5 串成一組，T2、T4 串成另一組。第 7 幀中兩人同時出現。](docs/assets/reconnection.svg)

*為了讓每次中斷都清楚可見，圖中採用 `max_frame_gap=1` 和 `min_tracklet_length=1`。[追蹤器的預設設定](docs/architecture.md#link-motion-then-appearance)允許相連的兩次偵測相差最多 3 幀，且每條短軌跡至少需要 2 次偵測。*

### 短軌跡的身分配對

短軌跡建立後，**系統在配對時不再使用位置資訊**。即使一個人從畫面的一側離開，再從另一側出現，前後兩段軌跡仍有可能歸入同一個圖庫。

**為什麼 T5 會歸入圖庫 0001？**

1. **依時間排除不可能的配對。** T4 和 T5 在第 7 幀同時出現，因此系統直接排除 T4 所屬的圖庫 0002，無須比對外觀。圖庫 0001 的最後一條軌跡 T3 已在第 4 幀結束，因此仍是候選對象。
2. **比對外觀特徵。** Re-ID 模型比對 T5 的第一張裁圖與 T3 的最後一張裁圖。圖中的餘弦相似度為 **0.90**，高於預設門檻 **0.50**，因此 T5 與 T1、T3 一同歸入圖庫 0001。

每當有新的短軌跡，系統會將其第一張裁圖與各候選圖庫的最後一張裁圖逐一比對。若最高分超過門檻，就將這條軌跡加入得分最高的圖庫。若沒有候選圖庫，或最高分未超過門檻，系統就會建立新圖庫。

## 用雙路 NMS 過濾人物重疊的裁圖

即使偵測器有很高的信心判斷框內有人，裁圖中仍可能包含另一個人。為了避免這類影像影響 Re-ID，Track2Gallery 會在追蹤前，分別套用兩組非極大值抑制（NMS）設定。**每幀只需執行一次 YOLOv5 推論**，兩個分支共用同一批預測框。

![主要分支保留信心值為 0.90 和 0.95 的框。輔助分支額外保留 0.85 的框，因此能發現兩人重疊。最後只有未受遮擋的 0.95 裁圖通過篩選。](docs/assets/dual-nms.svg)

- **主要分支（Primary NMS）** 選出候選裁圖。圖中，信心值為 0.90 的框抑制了 0.85 的框，單看這個分支就難以察覺框內還有另一人。
- **輔助分支（Auxiliary NMS）** 保留更多偵測框，先合併近乎重複的框，再計算每個框被另一個框覆蓋的比例，標記符合重疊條件的兩個框。
- **裁圖篩選（Crop selection）** 根據原始預測框的 ID 或位置，找出主要分支中與重疊標記相符的框並剔除。圖中只有信心值為 0.95 的框原樣保留。

### 實際影片中的篩選過程

請留意**第 12 至 15 幀**中位於後方的訪客。左側的主要分支已看不到這名訪客的偵測框，中間的輔助分支卻仍保留這個框。斜線標示兩個偵測框的重疊區域，右側只顯示通過篩選的框。

![兩名訪客交錯而過的三個同步畫面。左側顯示候選框，中間標記重疊區域，右側只顯示保留的框。](docs/assets/dual-nms-demo.gif)

這段示範將主要分支的信心門檻從 **0.75 提高到 0.90**，輔助分支則維持 **0.25**。第 14 幀中，只有前方人物的信心值（**0.916**）超過主要分支的門檻。輔助分支也偵測到後方的人（**0.867**）。兩個框的平均覆蓋率為 **58.6%**，超過 **25%** 的重疊門檻，因此前方人物的裁圖也被剔除。到了第 16 幀，兩人的裁圖都再次通過篩選。

示範使用 YOLOv5x v7.0（ONNX），並在兩人交錯時放慢播放速度。預設 NMS 參數、重複框合併方式及重疊判定條件，詳見[篩選規則](docs/architecture.md#filter-crops-before-tracking)。

## 不用模型權重也能試跑

在專案根目錄中，使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/) 執行另一個[合成範例](scripts/demo.py)。這個範例使用預先設定的偵測結果與特徵向量。

```bash
uv sync --locked
uv run --locked python -m scripts.demo
```

開啟終端機顯示的輸出目錄，即可查看由彩色矩形組成的測試影片，以及下列兩個圖庫。

```text
gallery/0001/  5 crops from frames [0, 1, 4, 8, 9]
gallery/0002/  3 crops from frames [0, 1, 4]
```

## 處理自己的影片

安裝模型所需的套件。如果尚未建立本機設定檔，請從範例複製一份。

```bash
uv sync --locked --group models
cp -n configs/models.local.example.json configs/models.local.json
```

請依照[模型設定指南](docs/models.md)，在本機設定檔中指定相容的 YOLOv5x 和 Swin Re-ID 權重路徑，並核對檔案的雜湊值。專案未附模型權重。請使用你有權處理的影片。

```bash
uv run --locked --group models track2gallery run \
  --source data/sample.mp4 --config configs/models.local.json \
  --output-root outputs
```

每次執行時，系統會將實際使用的設定、執行指標和圖庫寫入 `outputs/<run_id>/`。各人物的 JPEG 裁圖存放在 `gallery/0001/`、`gallery/0002/` 等資料夾。透過 `gallery/metadata/` 下的 `detections.csv`，可以查到每張裁圖對應的原始幀、時間戳記和偵測框座標。`identities.json` 則記錄了哪些軌跡歸到同一個圖庫，以及配對的原因。

YOLOv5 和 Re-ID 可以分別指定在 CPU、Apple MPS 或 CUDA 上執行。[實驗指南](docs/experiments.md)說明如何重用偵測結果，比較不同的篩選設定。

## 方法限制

- **錯誤累積。** 每次配對成功後，系統都會將新加入軌跡的最後一張裁圖作為圖庫的比對依據。一旦誤接了其他人的軌跡，後續比對就會以那個人的外觀為準，可能接連造成錯誤配對。
- **穿著相似或更換衣物。** 穿著相似的人可能被歸入同一個圖庫。同一個人換裝後，也可能被分到不同圖庫。
- **首尾影像品質。** 即使軌跡中大部分影像都很清楚，第一張或最後一張裁圖品質不佳，仍可能影響配對結果。
- **嚴重遮擋。** 篩選過程可能剔除有用的裁圖，也可能把幾乎完全重疊的兩個人誤判為同一人的重複偵測。

## 授權與致謝

Track2Gallery 採用 [AGPL-3.0-only](LICENSE) 授權。專案以 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) 和 [Zhedong Zheng 的 Person Re-ID baseline](https://github.com/layumi/Person_reID_baseline_pytorch) 為基礎。來源與授權詳情請參閱[第三方授權聲明](THIRD_PARTY_NOTICES.md)。

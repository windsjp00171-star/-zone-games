# BDD 規格說明

## 規格檔案

| 檔案 | 涵蓋範圍 |
|------|----------|
| `story_engine.feature` | 場景推進、觸發條件、音效、攝影機串流、伺服器穩定性 |
| `hand_cursor.feature`  | 手游標偵測、index.html 導航、story.html 圓圈互動 |

## 規格狀態標記

| 標記 | 意義 |
|------|------|
| ✅ 已實作並驗證 | 對應程式碼存在且通過手動測試 |
| 🔶 已實作未驗證 | 程式碼存在但缺乏測試覆蓋 |
| ❌ 未實作 | 規格已定義，等待實作 |

## 目前狀態

### story_engine.feature
- ✅ 伺服器啟動從第一幕開始
- ✅ count_gte 觸發推進
- ✅ count_gte 5 秒冷卻
- ✅ auto 觸發
- ✅ trigger: none 不自動推進
- ✅ 最後一幕循環回第一幕
- ✅ 手游標 dwell 觸發推進
- ✅ 移動重置停留計時
- ✅ 同一次只觸發一次
- ✅ auto 可被 dwell 提前觸發
- ✅ people_pos 廣播
- ✅ 肩膀 fallback 到鼻子
- ✅ 無人時 people_pos 為 []
- ✅ 首次點擊解鎖音效
- ✅ 音效按鈕解鎖
- ✅ 音效按鈕切換靜音
- 🔶 場景切換更換音效
- ✅ 攝影機串流（port 8770）
- ✅ demo 模式不串流
- ✅ 重啟不出現 port 錯誤（SO_REUSEADDR）
- 🔶 瀏覽器斷線重連

### hand_cursor.feature
- ✅ 手指尖端映射座標
- 🔶 鏡頭翻轉後座標正確
- ✅ 多手追蹤
- ✅ 手離開游標消失
- ✅ index.html 懸停顯示光暈
- ✅ 離開卡片重置進度
- ✅ 停留 2 秒觸發點擊
- ✅ .muted 卡片無法觸發
- ✅ story.html target 進度弧
- 🔶 多 target 各自獨立計時

## 開發流程

1. **新功能** → 先在對應 `.feature` 加 Scenario
2. **實作** → 對照 Scenario 開發
3. **手動驗證** → 更新 README 狀態標記
4. **/code-review** → PR 前執行
5. **合併** → Scenario 狀態標記為 ✅

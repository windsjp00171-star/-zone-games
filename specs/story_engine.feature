# language: zh-TW
Feature: 故事引擎核心流程
  作為活動現場的參與者
  我希望故事能根據我的存在與動作自動推進
  以便獲得沉浸式的敘事體驗

  # ────────────────────────────────────────────
  # 場景推進
  # ────────────────────────────────────────────

  Scenario: 伺服器啟動時從第一幕開始
    Given story_server 啟動
    When 任何瀏覽器連接 WebSocket port 8767
    Then 收到的快照中 scene_idx 為 0
    And  scene.id 為 "gather"

  Scenario: 身體進入畫面觸發 count_gte 推進
    Given 當前場景的 trigger 為 count_gte: 1
    When MediaPipe PoseLandmarker 在畫面中偵測到至少 1 人
    Then story_server 在 5 秒內廣播新快照
    And  新快照的 scene_idx 增加 1

  Scenario: count_gte 觸發有 5 秒冷卻
    Given 故事剛從 count_gte 觸發推進
    When 2 秒後偵測值仍然滿足條件
    Then 故事不會再次推進（等待冷卻結束）

  Scenario: auto 觸發在指定秒數後自動推進
    Given 當前場景的 trigger 為 auto: 10
    When 場景載入後經過 10 秒
    Then 故事自動推進到下一幕

  Scenario: trigger 為 none 的場景不會自動推進
    Given 當前場景的 trigger 為 none
    When 經過 30 秒
    Then 故事停留在同一幕

  Scenario: 最後一幕結束後循環回第一幕
    Given 故事位於最後一幕（close）
    And  該幕的 trigger 為 auto: 15
    When 15 秒計時到
    Then 故事推進到 scene_idx 0（gather）
    And  廣播的快照 scene.id 為 "gather"

  # ────────────────────────────────────────────
  # 手游標停留觸發（Dwell Trigger）
  # ────────────────────────────────────────────

  Scenario: 手游標在 target 圓圈內靜止 2 秒觸發推進
    Given 當前場景有一個 target 圓圈位於 (0.5, 0.62)
    And   手游標進入圓圈範圍（距圓心 < r）
    When  手游標在圓圈內靜止超過 2000ms
    Then  前端送出 cmd: next 到 WebSocket
    And   故事推進到下一幕

  Scenario: 手游標移動後重置停留計時
    Given 手游標在 target 圓圈內已靜止 1500ms
    When  手游標移動超過 18px
    Then  停留計時重置為 0

  Scenario: 同一次進入只觸發一次
    Given 手游標剛觸發了一次 dwell
    When  游標持續停在同一位置
    Then  不重複送出 cmd: next

  Scenario: auto 計時到達前用手游標可提前觸發
    Given 當前場景有 target 且 trigger 為 auto: 14
    When  手游標在 target 上靜止 2 秒（第 5 秒時）
    Then  故事在第 5 秒推進（不等到第 14 秒）

  # ────────────────────────────────────────────
  # 人體偵測與存在感
  # ────────────────────────────────────────────

  Scenario: 偵測到身體後廣播 people_pos
    Given 相機畫面中有人
    When  PoseLandmarker 偵測到肩膀（landmarks 11, 12）可見度 > 0.3
    Then  快照中 people_pos 包含該人的肩膀中點座標 {x, y}

  Scenario: 肩膀不可見時 fallback 到鼻子
    Given 相機畫面中人的肩膀 visibility < 0.3（太靠近鏡頭）
    When  PoseLandmarker 仍偵測到鼻子 landmark 0
    Then  people_pos 使用鼻子座標

  Scenario: 無人時 people_pos 為空陣列
    Given 相機畫面中無人
    When  偵測完成
    Then  快照中 people_pos 為 []

  # ────────────────────────────────────────────
  # 音效
  # ────────────────────────────────────────────

  Scenario: 首次點擊畫面解鎖音效
    Given 頁面剛載入，音效處於靜音狀態
    When  使用者點擊畫面任意位置（非按鈕）
    Then  AudioContext 建立並 resume
    And   Ambient.play 播放當前場景對應的和弦音效
    And   「點擊畫面以開啟音效」提示消失

  Scenario: 音效按鈕第一次點擊等同解鎖
    Given 頁面剛載入，音效處於靜音狀態
    When  使用者點擊右上角音效按鈕（🔇）
    Then  音效解鎖並開始播放
    And   按鈕顯示 🔊

  Scenario: 音效按鈕再次點擊切換靜音
    Given 音效已解鎖（🔊）
    When  使用者再次點擊音效按鈕
    Then  音效靜音，按鈕顯示 🔇

  Scenario: 場景切換時更換對應音效
    Given 音效已解鎖
    When  故事推進到新場景（effect: "golden_ray"）
    Then  Ambient 播放 golden_ray 和弦，淡出舊音效

  # ────────────────────────────────────────────
  # 攝影機串流預覽
  # ────────────────────────────────────────────

  Scenario: story.html 右下角顯示攝影機預覽
    Given story_server 已開啟相機（非 demo 模式）
    When  瀏覽器連接 WebSocket port 8770
    Then  每 100ms 收到一幀 JPEG base64 資料
    And   story.html 右下角 canvas 更新畫面

  Scenario: demo 模式不串流攝影機畫面
    Given story_server 以 --demo 模式啟動
    When  瀏覽器連接 port 8770
    Then  不發送任何串流資料

  # ────────────────────────────────────────────
  # 伺服器穩定性
  # ────────────────────────────────────────────

  Scenario: 重新啟動後不出現 port 已占用錯誤
    Given story_server 剛關閉
    When  立即再次執行 python story_server.py
    Then  ports 8767 / 8768 / 8769 / 8770 成功綁定
    And   不拋出 OSError WinError 10048

  Scenario: 瀏覽器斷線重連後繼續接收快照
    Given 瀏覽器已連接 WebSocket
    When  瀏覽器重新整理（斷線後重連）
    Then  重連後立即收到目前場景快照
    And   故事從斷線前的場景繼續

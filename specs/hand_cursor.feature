# language: zh-TW
Feature: 手游標系統
  作為互動體驗的參與者
  我希望用手勢取代滑鼠操作
  以便不需要任何實體裝置就能完成互動

  # ────────────────────────────────────────────
  # 偵測與座標
  # ────────────────────────────────────────────

  Scenario: 手指尖端映射到畫面座標
    Given HandLandmarker 偵測到右手
    When  index finger tip（landmark 8）的正規化座標為 (0.4, 0.3)
    Then  游標廣播的 {x: 0.4, y: 0.3}

  Scenario: 鏡頭水平翻轉後座標仍正確
    Given 相機畫面已 flip（左右鏡像）
    When  使用者右手在畫面左側
    Then  廣播的 hand 欄位為 "Right"
    And   x 座標對應畫面左側（< 0.5）

  Scenario: 多隻手同時追蹤
    Given 畫面中有 2 隻手
    When  HandLandmarker 偵測完成
    Then  廣播的 cursors 陣列包含 2 個元素，各有獨立 id

  Scenario: 手離開畫面後游標消失
    Given 游標 id=0 正在追蹤中
    When  手離開攝影機視野
    Then  下一次廣播的 cursors 陣列不含 id=0

  # ────────────────────────────────────────────
  # index.html 導航
  # ────────────────────────────────────────────

  Scenario: 手游標懸停在卡片上顯示金色光暈
    Given index.html 已連接 cursor WebSocket（port 8769）
    When  游標座標落在某張 .card 元素的 bounding box 內
    Then  該 .card 加上 "hand-hover" CSS class
    And   顯示進度弧（2 秒停留弧線）

  Scenario: 手游標離開卡片重置進度
    Given 游標在某 .card 上已停留 1200ms
    When  游標移出卡片範圍
    Then  進度弧消失，停留計時重置
    And   "hand-hover" class 移除

  Scenario: 手游標停留 2 秒觸發卡片點擊
    Given 游標在某 .card 上靜止
    When  停留時間達到 2000ms
    Then  等同呼叫 card.click()
    And   導航到該卡片的 href（或執行 onclick）

  Scenario: .muted 卡片無法被手游標觸發
    Given 某張卡片有 "muted" class（功能未完成）
    When  游標在其上停留超過 2 秒
    Then  不觸發任何動作

  # ────────────────────────────────────────────
  # story.html 互動
  # ────────────────────────────────────────────

  Scenario: 游標進入 target 圓圈顯示停留進度
    Given story.html 當前場景有 target 圓圈
    When  游標進入圓圈範圍
    Then  在圓圈周圍顯示進度弧線（金色）
    And   游標點變為金色

  Scenario: 同一場景多個 target 各自獨立計時
    Given 場景有 2 個 target（"領受" ×2）
    When  游標在左側 target 靜止 1 秒，移到右側 target
    Then  右側 target 計時從 0 開始
    And   左側 target 進度重置

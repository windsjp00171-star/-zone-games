"""
hand_touch.py — 手指觸碰虛擬物件

功能：
  - 追蹤雙手 21 個關節（含每根手指細節）
  - 螢幕上顯示可拖曳的虛擬球
  - 食指尖（index finger tip）靠近球 → 球發光
  - 食指尖碰到球並持續 0.5 秒 → 觸發事件（印出訊息）
  - 左右手各自獨立偵測

用法：
  python hand_touch.py
"""

import sys
import os
import time
import math
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
import mediapipe.tasks as mp_tasks
from PIL import Image, ImageDraw, ImageFont

# ── 模型 ──────────────────────────────────────────────────────────────────────

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print(f"下載 Hand Landmarker 模型（約 9MB）...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("下載完成")
    except Exception as e:
        print(f"下載失敗：{e}")
        sys.exit(1)


# ── 字型（支援中文） ──────────────────────────────────────────────────────────

def load_font(size=28):
    candidates = [
        "C:/Windows/Fonts/msjh.ttc",        # Windows 微軟正黑體
        "C:/Windows/Fonts/mingliu.ttc",
        "/System/Library/Fonts/PingFang.ttc",  # macOS
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",  # Linux
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


FONT_LARGE  = load_font(32)
FONT_MEDIUM = load_font(24)
FONT_SMALL  = load_font(18)


def put_cjk(frame, text, pos, font=None, color=(255, 255, 255)):
    """在 OpenCV frame 上繪製支援中文的文字。"""
    if font is None:
        font = FONT_MEDIUM
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(img_pil)
    # PIL color is RGB
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# ── 手部骨架 ──────────────────────────────────────────────────────────────────

INDEX_TIP  = 8
THUMB_TIP  = 4
MIDDLE_TIP = 12

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),          # 食指
    (0, 9), (9, 10), (10, 11), (11, 12),     # 中指
    (0, 13), (13, 14), (14, 15), (15, 16),   # 無名指
    (0, 17), (17, 18), (18, 19), (19, 20),   # 小指
    (5, 9), (9, 13), (13, 17),               # 掌心
]

HAND_COLORS = {
    'Left':  (100, 220, 100),   # 綠
    'Right': (100, 150, 255),   # 藍
}


def draw_hand(frame, lms, handedness: str):
    h, w = frame.shape[:2]
    color = HAND_COLORS.get(handedness, (200, 200, 200))
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)

    for i, pt in enumerate(pts):
        r = 8 if i in (INDEX_TIP, THUMB_TIP, MIDDLE_TIP, 16, 20) else 5
        cv2.circle(frame, pt, r, color, -1)

    # 食指尖特別標示
    cv2.circle(frame, pts[INDEX_TIP], 10, (0, 255, 255), 2)


# ── 虛擬物件 ──────────────────────────────────────────────────────────────────

class VirtualBall:
    """可被食指碰觸、持續 0.5 秒後觸發的虛擬球。"""

    TOUCH_FRAMES    = 15   # 持續碰觸幾 frame 算觸發（約 0.5s @30fps）
    HOVER_DIST      = 0.10 # 靠近範圍（normalized）
    TOUCH_DIST      = 0.06 # 碰觸範圍（normalized）

    def __init__(self, x: float, y: float, label: str = "觸碰我"):
        self.x      = x      # normalized 0-1
        self.y      = y
        self.label  = label
        self.hover  = False
        self.touch  = False
        self.frames = 0      # 持續碰觸 frame 數
        self.fired  = False  # 已觸發過（冷卻用）
        self.cd     = 0      # 冷卻 frame 數

    def update(self, finger_positions: list[tuple[float, float]]) -> bool:
        """回傳 True 表示本幀剛觸發。"""
        if self.cd > 0:
            self.cd -= 1
            self.hover = self.touch = False
            self.frames = 0
            return False

        dists = [math.hypot(fx - self.x, fy - self.y) for fx, fy in finger_positions]
        min_d = min(dists) if dists else 1.0

        self.hover = min_d < self.HOVER_DIST
        self.touch = min_d < self.TOUCH_DIST

        if self.touch:
            self.frames += 1
        else:
            self.frames = max(self.frames - 1, 0)

        if self.frames >= self.TOUCH_FRAMES and not self.fired:
            self.fired = True
            self.cd    = 45
            self.frames = 0
            return True

        if not self.touch:
            self.fired = False
        return False

    def draw(self, frame):
        h, w = frame.shape[:2]
        cx, cy = int(self.x * w), int(self.y * h)
        r = 40

        progress = min(self.frames / self.TOUCH_FRAMES, 1.0)

        if self.cd > 0:
            # 觸發後閃爍
            cv2.circle(frame, (cx, cy), r, (0, 255, 100), -1)
            cv2.circle(frame, (cx, cy), r + 15, (0, 255, 100), 3)
        elif self.touch:
            # 碰觸中：顯示進度環
            cv2.circle(frame, (cx, cy), r, (60, 60, 180), -1)
            cv2.ellipse(frame, (cx, cy), (r + 8, r + 8),
                        -90, 0, int(360 * progress), (0, 220, 255), 5)
        elif self.hover:
            # 靠近：發光
            cv2.circle(frame, (cx, cy), r + 6, (100, 200, 255), 2)
            cv2.circle(frame, (cx, cy), r, (50, 100, 200), -1)
        else:
            # 一般
            cv2.circle(frame, (cx, cy), r, (30, 60, 150), -1)
            cv2.circle(frame, (cx, cy), r, (80, 130, 220), 2)

        return frame


# ── 相機 ──────────────────────────────────────────────────────────────────────

def open_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"相機 index={idx} 開啟成功")
                return cap
            cap.release()
    return None


# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    ensure_model()

    vision  = mp_tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = open_camera()
    if cap is None:
        print("找不到相機。")
        sys.exit(1)

    # 建立虛擬球（可自行增減）
    balls = [
        VirtualBall(0.3, 0.4, "A"),
        VirtualBall(0.7, 0.4, "B"),
        VirtualBall(0.3, 0.7, "C"),
        VirtualBall(0.7, 0.7, "D"),
    ]

    prev_time = time.time()
    frame_ts  = 0
    event_log: list[tuple[float, str]] = []   # (timestamp, message)

    print("操作說明：食指尖靠近球 → 發光，持續碰觸 → 觸發  |  Q 離開")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_ts += 33
            result   = detector.detect_for_video(mp_image, frame_ts)

            # 收集所有食指尖座標（normalized）
            index_tips: list[tuple[float, float]] = []
            for hand_lms, handedness_list in zip(result.hand_landmarks, result.handedness):
                handedness = handedness_list[0].category_name if handedness_list else "Right"
                draw_hand(frame, hand_lms, handedness)
                tip = hand_lms[INDEX_TIP]
                index_tips.append((tip.x, tip.y))

            # 更新虛擬球並繪製
            for ball in balls:
                fired = ball.update(index_tips)
                if fired:
                    msg = f"[觸發] 球 {ball.label}！"
                    print(msg)
                    event_log.append((time.time(), msg))
                ball.draw(frame)
                # 球的標籤（中文）
                bx, by = int(ball.x * w), int(ball.y * h)
                frame = put_cjk(frame, ball.label, (bx - 14, by - 14),
                                 font=FONT_LARGE, color=(255, 255, 255))

            # 事件記錄（顯示最近 3 筆，5 秒後消失）
            now = time.time()
            event_log = [(t, m) for t, m in event_log if now - t < 5]
            for i, (_, msg) in enumerate(event_log[-3:]):
                frame = put_cjk(frame, msg, (10, h - 90 + i * 30),
                                 font=FONT_SMALL, color=(0, 255, 150))

            # 狀態列
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            status = f"手指數：{len(index_tips)}  FPS：{fps:.1f}  Q=quit"
            frame = put_cjk(frame, status, (10, 8), font=FONT_SMALL, color=(255, 255, 255))

            cv2.imshow('Hand Touch', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            if cv2.getWindowProperty('Hand Touch', cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

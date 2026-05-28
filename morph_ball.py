"""
morph_ball.py — 手指形變球體

功能：
  - 追蹤雙手所有 21 個關節
  - 畫面中央有一顆軟體球，手指靠近時球面被「吸引」變形
  - 拇指+食指捏合 (pinch) → 抓起球並拖曳
  - 雙手從兩側擠壓 → 球橫向壓扁
  - 球體有發光邊緣、顏色隨變形量改變

用法：
  python morph_ball.py           # 一般
  python morph_ball.py --wide    # 數位縮小畫面（鏡頭拉遠效果，0.7x）
"""

import sys
import os
import math
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
import mediapipe.tasks as mp_tasks

# ── 模型 ──────────────────────────────────────────────────────────────────────

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("下載 Hand Landmarker 模型（約 9MB）...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("下載完成")
    except Exception as e:
        print(f"下載失敗：{e}")
        sys.exit(1)


# ── 手部常數 ──────────────────────────────────────────────────────────────────

INDEX_TIP  = 8
THUMB_TIP  = 4
WRIST      = 0

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

FINGERTIP_IDS = [4, 8, 12, 16, 20]


def draw_hand(frame, lms, color):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for i, pt in enumerate(pts):
        r = 7 if i in FINGERTIP_IDS else 4
        cv2.circle(frame, pt, r, color, -1)
    # 食指尖強調
    cv2.circle(frame, pts[INDEX_TIP], 10, (0, 255, 255), 2)


def pinch_distance(lms) -> float:
    """拇指尖與食指尖的距離（normalized）。"""
    tx, ty = lms[THUMB_TIP].x, lms[THUMB_TIP].y
    ix, iy = lms[INDEX_TIP].x, lms[INDEX_TIP].y
    return math.hypot(tx - ix, ty - iy)


# ── 軟體球 ────────────────────────────────────────────────────────────────────

N_VERTS = 80   # 圓形多邊形的頂點數


class MorphBall:
    """
    用多邊形模擬的軟體球。
    手指靠近 → 頂點被拉向手指。
    捏合抓取 → 整顆球跟著移動。
    """

    FINGER_PULL_RANGE = 0.20   # normalized，超過這個距離不影響
    FINGER_PULL_FORCE = 0.60   # 最大拉伸量（相對於半徑）
    GRAB_PINCH_DIST   = 0.07   # 捏合判定距離（normalized）

    def __init__(self, x=0.5, y=0.5, radius=0.12):
        self.cx     = x        # 球心 normalized
        self.cy     = y
        self.radius = radius
        self.vx     = 0.0      # 速度（用於拋出效果）
        self.vy     = 0.0
        self.grabbed_by: str | None = None  # 'Left' or 'Right' or None

        # 每個頂點相對球心的角度
        self.angles = [2 * math.pi * i / N_VERTS for i in range(N_VERTS)]
        # 當前每個頂點的半徑（normalized，相對 self.radius）
        self.radii  = [1.0] * N_VERTS

    def update(self, hands: dict):
        """
        hands: {'Left': lms_list, 'Right': lms_list}
        """
        # 收集所有手指尖座標 (normalized)
        all_tips = []
        for hand_lms in hands.values():
            for tip_id in FINGERTIP_IDS:
                all_tips.append((hand_lms[tip_id].x, hand_lms[tip_id].y))

        # ── 捏合抓取 ──
        self.grabbed_by = None
        for label, hand_lms in hands.items():
            if pinch_distance(hand_lms) < self.GRAB_PINCH_DIST:
                # 捏合且食指在球附近
                ix, iy = hand_lms[INDEX_TIP].x, hand_lms[INDEX_TIP].y
                if math.hypot(ix - self.cx, iy - self.cy) < self.radius * 2.5:
                    self.cx = ix
                    self.cy = iy
                    self.grabbed_by = label
                    break

        # 邊界限制
        self.cx = max(self.radius, min(1 - self.radius, self.cx))
        self.cy = max(self.radius, min(1 - self.radius, self.cy))

        # ── 頂點形變 ──
        target_radii = [1.0] * N_VERTS

        for i, angle in enumerate(self.angles):
            # 頂點的世界座標
            vx = self.cx + math.cos(angle) * self.radius
            vy = self.cy + math.sin(angle) * self.radius

            pull = 0.0
            for tx, ty in all_tips:
                d = math.hypot(tx - vx, ty - vy)
                if d < self.FINGER_PULL_RANGE:
                    # 越近吸引力越大
                    strength = (1 - d / self.FINGER_PULL_RANGE) ** 2
                    pull = max(pull, strength * self.FINGER_PULL_FORCE)

            target_radii[i] = 1.0 + pull

        # 平滑插值
        alpha = 0.25
        for i in range(N_VERTS):
            self.radii[i] += (target_radii[i] - self.radii[i]) * alpha

    def draw(self, frame):
        h, w = frame.shape[:2]
        cx_px = int(self.cx * w)
        cy_px = int(self.cy * h)

        # 計算頂點像素座標
        pts = []
        for i, angle in enumerate(self.angles):
            r_px = int(self.radii[i] * self.radius * min(w, h))
            px = cx_px + int(math.cos(angle) * r_px)
            py = cy_px + int(math.sin(angle) * r_px)
            pts.append([px, py])
        poly = np.array(pts, dtype=np.int32)

        # 形變量（用於顏色）
        max_deform = max(self.radii) - 1.0
        blue  = int(255 * (1 - min(max_deform * 3, 1)))
        green = int(100 + 155 * min(max_deform * 3, 1))
        red   = 40

        # 半透明填充
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (blue, green, red))
        frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

        # 發光輪廓（兩層）
        glow_color = (min(blue + 60, 255), min(green + 40, 255), min(red + 80, 255))
        cv2.polylines(frame, [poly], True, glow_color, 3)

        # 外發光（膨脹版）
        glow_poly = []
        for i, angle in enumerate(self.angles):
            r_px = int((self.radii[i] + 0.015) * self.radius * min(w, h))
            px = cx_px + int(math.cos(angle) * r_px)
            py = cy_px + int(math.sin(angle) * r_px)
            glow_poly.append([px, py])
        cv2.polylines(frame, [np.array(glow_poly, np.int32)], True,
                      (glow_color[0] // 2, glow_color[1] // 2, 200), 1)

        # 抓取提示
        if self.grabbed_by:
            cv2.circle(frame, (cx_px, cy_px), 6, (0, 255, 255), -1)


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
    wide_mode = '--wide' in sys.argv   # 數位縮小（鏡頭拉遠感）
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

    ball      = MorphBall(x=0.5, y=0.45, radius=0.13)
    prev_time = time.time()
    frame_ts  = 0

    HAND_COLORS = {'Left': (80, 210, 80), 'Right': (80, 140, 255)}

    print("操作：手指靠近球 → 球面被吸引變形  |  拇指+食指捏合並靠近球 → 抓起拖曳  |  Q 離開")
    if wide_mode:
        print("Wide 模式：畫面縮小至 0.7x（有黑邊）")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            # Wide 模式：縮小畫面，產生鏡頭拉遠感
            if wide_mode:
                fh, fw = frame.shape[:2]
                small = cv2.resize(frame, (int(fw * 0.7), int(fh * 0.7)))
                canvas = np.zeros_like(frame)
                ox = (fw - small.shape[1]) // 2
                oy = (fh - small.shape[0]) // 2
                canvas[oy:oy+small.shape[0], ox:ox+small.shape[1]] = small
                frame = canvas

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_ts += 33
            result   = detector.detect_for_video(mp_image, frame_ts)

            # 整理雙手
            hands: dict = {}
            for hand_lms, handedness_list in zip(result.hand_landmarks, result.handedness):
                label = handedness_list[0].category_name if handedness_list else "Right"
                hands[label] = hand_lms
                draw_hand(frame, hand_lms, HAND_COLORS.get(label, (200, 200, 200)))

            # 更新並繪製球
            ball.update(hands)
            ball.draw(frame)

            # FPS 與提示
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            mode_tag = "[WIDE]" if wide_mode else ""
            hand_n   = len(hands)
            cv2.putText(frame,
                        f"Morph Ball {mode_tag}  Hands:{hand_n}  FPS:{fps:.1f}  Q=quit",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow('Morph Ball', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

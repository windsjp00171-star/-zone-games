"""
morph_ball.py — 手指形變球體（含物理力學）

物理力學：
  - 重力：球持續向下加速
  - 彈跳：碰到邊界反彈（保留 75% 動能）
  - 拋出：捏合抓球後放開，球繼承手部速度
  - 推力：手指高速靠近球，像撞球一樣推出去
  - 空氣阻力：速度隨時間衰減

軟體變形：
  - 手指靠近 → 球面向外鼓起
  - 高速移動中球體被拉長（運動形變）
  - 撞牆時球面被壓扁後彈回

操作：
  - 靠近球 → 球面變形
  - 拇指+食指捏合靠近球 → 抓起
  - 捏合放開 → 拋出（繼承手速）
  - --wide → 0.7x 縮放（鏡頭拉遠感）
"""

import sys
import os
import math
import time
import collections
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

INDEX_TIP   = 8
THUMB_TIP   = 4
FINGERTIP_IDS = [4, 8, 12, 16, 20]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def draw_hand(frame, lms, color):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 7 if i in FINGERTIP_IDS else 4, color, -1)
    cv2.circle(frame, pts[INDEX_TIP], 11, (0, 255, 255), 2)


def pinch_dist(lms) -> float:
    return math.hypot(lms[THUMB_TIP].x - lms[INDEX_TIP].x,
                      lms[THUMB_TIP].y - lms[INDEX_TIP].y)


# ── 手部速度追蹤器 ────────────────────────────────────────────────────────────

class HandVelocity:
    """追蹤食指尖速度；拋出時取短視窗峰值，反應更敏銳。"""
    def __init__(self, window=4):
        self.buf = collections.deque(maxlen=window)

    def update(self, x, y):
        self.buf.append((x, y))

    def velocity(self) -> tuple[float, float]:
        if len(self.buf) < 2:
            return 0.0, 0.0
        # 最近一幀到前一幀的瞬時速度（更敏感）
        dx = self.buf[-1][0] - self.buf[-2][0]
        dy = self.buf[-1][1] - self.buf[-2][1]
        return dx, dy


# ── 物理 + 軟體球 ─────────────────────────────────────────────────────────────

N_VERTS = 80

GRAVITY      = 0.0006   # normalized/frame²
RESTITUTION  = 0.72     # 彈跳保留動能係數
DRAG         = 0.992    # 空氣阻力（每 frame 速度乘以此值）
PUSH_THRESH  = 0.008    # 手指速度超過此值才算推力
PUSH_FORCE   = 3.5      # 推力放大倍率


class MorphBall:

    INDENT_FORCE    = 1.8    # 手指戳進球時的凹陷力道
    PULL_FORCE      = 1.4    # 手指從外側拉的鼓出力道
    GRAB_PINCH_DIST = 0.07
    GRAB_BALL_RANGE = 0.22

    def __init__(self, x=0.5, y=0.35, radius=0.13):
        self.cx     = x
        self.cy     = y
        self.radius = radius
        self.vx     = 0.0
        self.vy     = 0.0

        self.grabbed_by: str | None = None
        self.grab_offset = (0.0, 0.0)     # 抓取時食指相對球心偏移

        self.angles  = [2 * math.pi * i / N_VERTS for i in range(N_VERTS)]
        self.radii   = [1.0] * N_VERTS    # 相對半徑
        self.bounce_squeeze = 0.0          # 撞牆壓扁量

    # ── 物理步驟 ──────────────────────────────────────────────────────────────

    def _physics_step(self):
        # 重力
        self.vy += GRAVITY
        # 空氣阻力
        self.vx *= DRAG
        self.vy *= DRAG
        # 移動
        self.cx += self.vx
        self.cy += self.vy

        wall_hit = False
        # 左右牆
        if self.cx - self.radius < 0:
            self.cx = self.radius
            self.vx = abs(self.vx) * RESTITUTION
            wall_hit = True
        elif self.cx + self.radius > 1:
            self.cx = 1 - self.radius
            self.vx = -abs(self.vx) * RESTITUTION
            wall_hit = True
        # 上下牆
        if self.cy - self.radius < 0:
            self.cy = self.radius
            self.vy = abs(self.vy) * RESTITUTION
            wall_hit = True
        elif self.cy + self.radius > 1:
            self.cy = 1 - self.radius
            self.vy = -abs(self.vy) * RESTITUTION
            wall_hit = True

        if wall_hit:
            speed = math.hypot(self.vx, self.vy)
            self.bounce_squeeze = min(speed * 8, 0.5)

    # ── 主更新 ────────────────────────────────────────────────────────────────

    def update(self, hands: dict, hand_vels: dict):
        all_tips = []
        for lms in hands.values():
            for tip_id in FINGERTIP_IDS:
                all_tips.append((lms[tip_id].x, lms[tip_id].y))

        # ── 抓取判定 ──
        was_grabbed = self.grabbed_by is not None
        self.grabbed_by = None

        for label, lms in hands.items():
            if pinch_dist(lms) < self.GRAB_PINCH_DIST:
                ix, iy = lms[INDEX_TIP].x, lms[INDEX_TIP].y
                if math.hypot(ix - self.cx, iy - self.cy) < self.GRAB_BALL_RANGE:
                    self.grabbed_by = label
                    self.cx = ix - self.grab_offset[0]
                    self.cy = iy - self.grab_offset[1]
                    self.vx = self.vy = 0.0
                    break

        if self.grabbed_by:
            # 記錄抓取偏移（避免球心跳到食指位置）
            lms = hands[self.grabbed_by]
            ix, iy = lms[INDEX_TIP].x, lms[INDEX_TIP].y
            self.grab_offset = (ix - self.cx, iy - self.cy)
        else:
            self.grab_offset = (0.0, 0.0)

        # 放開：繼承手部速度（取最大峰值速度，有拋出加速感）
        if was_grabbed and self.grabbed_by is None:
            for label, vel in hand_vels.items():
                self.vx += vel[0] * 2.5
                self.vy += vel[1] * 2.5

        # ── 手指推力（未抓取時） ──
        if not self.grabbed_by:
            for label, vel in hand_vels.items():
                if label not in hands:
                    continue
                lms = hands[label]
                ix, iy = lms[INDEX_TIP].x, lms[INDEX_TIP].y
                d = math.hypot(ix - self.cx, iy - self.cy)
                speed = math.hypot(vel[0], vel[1])
                if d < self.radius * 1.8 and speed > PUSH_THRESH:
                    # 沿速度方向推
                    nx = vel[0] / speed
                    ny = vel[1] / speed
                    self.vx += nx * speed * PUSH_FORCE
                    self.vy += ny * speed * PUSH_FORCE

        # ── 物理 ──
        if not self.grabbed_by:
            self._physics_step()

        # ── 頂點形變（角度投影法） ──
        speed_total = math.hypot(self.vx, self.vy)
        move_angle  = math.atan2(self.vy, self.vx) if speed_total > 1e-4 else 0

        target_radii = [0.0] * N_VERTS   # 形變量，最終加上基礎 1.0

        for tx, ty in all_tips:
            dx = tx - self.cx
            dy = ty - self.cy
            d_center = math.hypot(dx, dy)
            if d_center < 1e-6:
                continue
            tip_angle = math.atan2(dy, dx)

            for i, angle in enumerate(self.angles):
                delta = angle - tip_angle
                # 正面對齊（0→1）：只有朝向手指的那半球受影響
                front = max(0.0, math.cos(delta))
                # 垂直對齊（0→1）：90° 方向最大，用於體積補償
                perp  = math.sin(delta) ** 2

                if d_center < self.radius * 0.90:
                    # 手指在球內：同側凹進去，垂直方向鼓出（正確體積補償）
                    penetration = (1.0 - d_center / self.radius) ** 1.2
                    target_radii[i] -= front * penetration * self.INDENT_FORCE
                    target_radii[i] += perp  * penetration * 0.55
                elif d_center < self.radius * 2.5:
                    # 手指在球外附近：拉出鼓包
                    proximity = max(0.0, 1.0 - (d_center - self.radius) / (self.radius * 1.5))
                    target_radii[i] += front * proximity * proximity * self.PULL_FORCE

        # 運動拉長
        if speed_total > 0.002:
            for i, angle in enumerate(self.angles):
                align = math.cos(angle - move_angle)
                stretch = speed_total * 5.0
                target_radii[i] += align * stretch * 0.55
                target_radii[i] -= (1.0 - abs(align)) * stretch * 0.25

        # 撞牆壓扁
        if self.bounce_squeeze > 0.01:
            for i, angle in enumerate(self.angles):
                target_radii[i] -= abs(math.cos(angle - move_angle)) * self.bounce_squeeze * 0.45

        # 加上基礎半徑 1.0，並平滑插值
        alpha = 0.45
        for i in range(N_VERTS):
            goal = max(1.0 + target_radii[i], 0.15)  # 不能完全塌陷
            self.radii[i] += (goal - self.radii[i]) * alpha

        self.bounce_squeeze *= 0.82

    # ── 繪製 ──────────────────────────────────────────────────────────────────

    def draw(self, frame):
        h, w = frame.shape[:2]
        cx_px = int(self.cx * w)
        cy_px = int(self.cy * h)

        pts = []
        for i, angle in enumerate(self.angles):
            r_px = int(max(self.radii[i], 0.2) * self.radius * min(w, h))
            pts.append([cx_px + int(math.cos(angle) * r_px),
                        cy_px + int(math.sin(angle) * r_px)])
        poly = np.array(pts, np.int32)

        # 速度決定顏色（靜止=藍冷，快速=紅熱）
        speed = math.hypot(self.vx, self.vy)
        heat  = min(speed / 0.025, 1.0)
        b = int(200 * (1 - heat))
        g = int(80 + 80 * (1 - heat))
        r = int(40 + 180 * heat)

        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (b, g, r))
        frame[:] = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

        # 輪廓發光
        glow = (min(b+70,255), min(g+50,255), min(r+60,255))
        cv2.polylines(frame, [poly], True, glow, 3)

        # 速度向量（除錯用）
        if speed > 0.003:
            ex = cx_px + int(self.vx / 0.03 * 40)
            ey = cy_px + int(self.vy / 0.03 * 40)
            cv2.arrowedLine(frame, (cx_px, cy_px), (ex, ey), (0, 200, 255), 2, tipLength=0.4)

        if self.grabbed_by:
            cv2.circle(frame, (cx_px, cy_px), 7, (0, 255, 255), -1)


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
    wide_mode = '--wide' in sys.argv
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

    ball      = MorphBall(x=0.5, y=0.35, radius=0.11)
    hand_vels = {'Left': HandVelocity(), 'Right': HandVelocity()}
    prev_time = time.time()
    frame_ts  = 0

    HAND_COLORS = {'Left': (80, 210, 80), 'Right': (80, 140, 255)}

    print("操作：")
    print("  手指靠近    → 球面形變")
    print("  捏合+靠近球 → 抓起並拖曳")
    print("  捏合放開    → 拋出（繼承手速）")
    print("  手指快速靠近 → 推力撞球")
    print("  --wide 參數 → 畫面縮小（鏡頭拉遠感）")
    print("  Q 離開")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            if wide_mode:
                fh, fw = frame.shape[:2]
                small  = cv2.resize(frame, (int(fw * 0.7), int(fh * 0.7)))
                canvas = np.zeros_like(frame)
                ox = (fw - small.shape[1]) // 2
                oy = (fh - small.shape[0]) // 2
                canvas[oy:oy+small.shape[0], ox:ox+small.shape[1]] = small
                frame  = canvas

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_ts += 33
            result   = detector.detect_for_video(mp_image, frame_ts)

            hands: dict = {}
            for hand_lms, handedness_list in zip(result.hand_landmarks, result.handedness):
                label = handedness_list[0].category_name if handedness_list else "Right"
                hands[label] = hand_lms
                draw_hand(frame, hand_lms, HAND_COLORS.get(label, (200, 200, 200)))
                # 更新手速
                if label in hand_vels:
                    hand_vels[label].update(hand_lms[INDEX_TIP].x, hand_lms[INDEX_TIP].y)

            # 當前幀速度
            cur_vels = {label: hv.velocity() for label, hv in hand_vels.items()}

            ball.update(hands, cur_vels)
            ball.draw(frame)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            tag = "[WIDE] " if wide_mode else ""
            spd = math.hypot(ball.vx, ball.vy)
            cv2.putText(frame,
                        f"Morph Ball {tag} Hands:{len(hands)}  Speed:{spd:.3f}  FPS:{fps:.1f}  Q=quit",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow('Morph Ball', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # Q 或 ESC
                break
            if cv2.getWindowProperty('Morph Ball', cv2.WND_PROP_VISIBLE) < 1:
                break  # 使用者按右上角 X 關閉

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

"""
morph_ball.py — 雙模式互動球體

模式：
  B = 球體模式（重力 + 彈跳 + 拋出）
  C = 黏土模式（無重力，形狀記憶，可揉捏）
  SPACE = 切換模式

參數調整（即時）：
  [ / ]     ← 選擇上/下一個參數
  ↑ / ↓     ← 增加/減少目前參數值
  R         ← 重設所有參數為預設值
  S         ← 儲存目前參數到 params.json

其他：
  Q / ESC   ← 離開
  --wide    ← 0.7x 縮放（鏡頭拉遠感）
"""

import sys, os, math, time, json, collections, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont
from tutorial import TutorialOverlay, MORPH_BALL_CARDS
import mediapipe.tasks as mp_tasks

# ── 模型 ──────────────────────────────────────────────────────────────────────

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_model():
    if os.path.exists(MODEL_PATH): return
    print("下載 Hand Landmarker 模型（約 9MB）...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("下載完成")
    except Exception as e:
        print(f"下載失敗：{e}"); sys.exit(1)

# ── 參數系統 ──────────────────────────────────────────────────────────────────

# ── 物理常數（直接寫死，不需要 UI 調整）────────────────────────────────────────
GRAVITY      = 0.0018   # 夠重才有拋物線弧度
RESTITUTION  = 0.28     # 彈性（低 = 落地幾下就停）
DRAG         = 0.991    # 空氣阻力
THROW_MULT   = 4.5      # 拋出倍率（手放開瞬間速度乘數）
PUSH_FORCE   = 4.0      # 推力
INDENT_FORCE = 2.8      # 凹陷力
PULL_FORCE   = 1.6      # 拉伸力
CLAY_RESTORE = 0.0002   # 極低 → 黏土基本保形，不會自動彈回
CLAY_DRAG    = 0.60     # 黏土阻力

# ── 手部常數 ──────────────────────────────────────────────────────────────────

INDEX_TIP     = 8
THUMB_TIP     = 4
FINGERTIP_IDS = [4, 8, 12, 16, 20]
_PALM_LMS     = [0, 5, 9, 13, 17]   # 掌心五點

def palm_center(lms):
    return (sum(lms[i].x for i in _PALM_LMS) / len(_PALM_LMS),
            sum(lms[i].y for i in _PALM_LMS) / len(_PALM_LMS))

def is_fist(lms):
    """四指指尖都比關節低（靠近手腕）= 握拳"""
    tips = [8,12,16,20]; pips = [6,10,14,18]
    return sum(1 for t,p in zip(tips,pips) if lms[t].y > lms[p].y) >= 3

def _is_switch_gesture(lms):
    """食指 + 中指伸直，無名指 + 小指收起 = 剪刀/V手勢 → 切換模式"""
    ext_idx = lms[8].y < lms[6].y   # 食指
    ext_mid = lms[12].y < lms[10].y # 中指
    fld_rng = lms[16].y > lms[14].y # 無名指收起
    fld_pnk = lms[20].y > lms[18].y # 小指收起
    return ext_idx and ext_mid and fld_rng and fld_pnk

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def draw_hand(frame, lms, color):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 7 if i in FINGERTIP_IDS else 4, color, -1)
    cv2.circle(frame, pts[INDEX_TIP], 11, (0, 255, 255), 2)

def pinch_dist(lms):
    return math.hypot(lms[THUMB_TIP].x - lms[INDEX_TIP].x,
                      lms[THUMB_TIP].y - lms[INDEX_TIP].y)

class HandVelocity:
    def __init__(self):
        self.buf = collections.deque(maxlen=4)
    def update(self, x, y):
        self.buf.append((x, y))
    def velocity(self):
        if len(self.buf) < 2: return 0.0, 0.0
        return (self.buf[-1][0]-self.buf[-2][0],
                self.buf[-1][1]-self.buf[-2][1])

# ── 軟體物件 ──────────────────────────────────────────────────────────────────

N_VERTS = 80
GRAB_PINCH_DIST = 0.07
GRAB_BALL_RANGE = 0.22
PUSH_THRESH     = 0.008

class MorphObject:
    """
    球/黏土雙模式的軟體物件。
    mode='ball' : 重力 + 彈跳 + 拋出
    mode='clay' : 無重力，形狀記憶，揉捏後保持形狀
    """

    def __init__(self, x=0.5, y=0.38, radius=0.13):
        self.cx = x; self.cy = y; self.radius = radius
        self.vx = 0.0; self.vy = 0.0
        self.grabbed_by = None
        self.grab_offset = (0.0, 0.0)
        self.angles = [2*math.pi*i/N_VERTS for i in range(N_VERTS)]
        self.radii  = [1.0] * N_VERTS
        self.clay_memory = [1.0] * N_VERTS
        self.bounce_squeeze = 0.0
        self.mode  = 'ball'
        self.trail = collections.deque(maxlen=30)  # 速度光尾

    def set_mode(self, mode):
        if mode == self.mode: return
        self.mode = mode
        # 切到球模式：重置速度
        if mode == 'ball':
            self.vx = self.vy = 0.0
        # 切到黏土：把記憶重設為當前形狀
        if mode == 'clay':
            self.clay_memory = list(self.radii)
            self.vx = self.vy = 0.0

    def _physics_step(self):
        if self.mode == 'clay':
            self.vx *= CLAY_DRAG
            self.vy *= CLAY_DRAG
        else:
            self.vy += GRAVITY
            self.vx *= DRAG
            self.vy *= DRAG

        self.cx += self.vx
        self.cy += self.vy

        wall_hit = False
        rest = RESTITUTION if self.mode == 'ball' else 0.1
        if self.cx - self.radius < 0:
            self.cx = self.radius
            self.vx = abs(self.vx) * rest
            wall_hit = True
        elif self.cx + self.radius > 1:
            self.cx = 1 - self.radius
            self.vx = -abs(self.vx) * rest
            wall_hit = True
        if self.cy - self.radius < 0:
            self.cy = self.radius
            self.vy = abs(self.vy) * rest
            wall_hit = True
        elif self.cy + self.radius > 1:
            self.cy = 1 - self.radius
            self.vy = -abs(self.vy) * rest
            wall_hit = True

        if wall_hit and self.mode == 'ball':
            speed = math.hypot(self.vx, self.vy)
            self.bounce_squeeze = min(speed * 8, 0.5)

    def update(self, hands, hand_vels):
        # 記錄軌跡（速度光尾用）
        spd = math.hypot(self.vx, self.vy)
        if spd > 0.004:
            self.trail.append((self.cx, self.cy, spd))

        all_tips = [(lms[tid].x, lms[tid].y)
                    for lms in hands.values()
                    for tid in FINGERTIP_IDS]
        all_tips += [palm_center(lms) for lms in hands.values()]

        # ── 磁力吸引（球模式，食指指向球）─────────────────────────────��────
        if self.mode == 'ball' and not self.grabbed_by:
            for lms in hands.values():
                # 偵測食指是否「指向」球：食指尖比中指尖更靠近球
                tip8  = (lms[8].x,  lms[8].y)
                tip12 = (lms[12].x, lms[12].y)
                d8  = math.hypot(tip8[0]-self.cx,  tip8[1]-self.cy)
                d12 = math.hypot(tip12[0]-self.cx, tip12[1]-self.cy)
                if d8 < d12 * 0.85 and d8 < self.radius * 3.5:
                    # 食指指向球：施加磁力吸引
                    mag = max(0.0, 1.0 - d8/(self.radius*3.5)) ** 2
                    dx = tip8[0] - self.cx; dy = tip8[1] - self.cy
                    dist = math.hypot(dx, dy) + 1e-6
                    self.vx += (dx/dist) * mag * 0.0018
                    self.vy += (dy/dist) * mag * 0.0018

        if self.mode == 'clay':
            # ── 黏土：多手同時推動，無重力 ──────────────────────────────────
            self.grabbed_by = None
            self.grab_offset = (0.0, 0.0)
            # 所有靠近的掌心共同推動黏土位置（加權平均）
            cx_s = cy_s = w_s = 0.0
            for lms in hands.values():
                px, py = palm_center(lms)
                d = math.hypot(px-self.cx, py-self.cy)
                if d < self.radius * 2.2:
                    w = max(0.0, 1.0 - d/(self.radius*2.2))
                    cx_s += px*w; cy_s += py*w; w_s += w
            if w_s > 0:
                self.cx += (cx_s/w_s - self.cx) * 0.18
                self.cy += (cy_s/w_s - self.cy) * 0.18
            # 黏土邊界防止出框
            self.cx = max(self.radius, min(1-self.radius, self.cx))
            self.cy = max(self.radius, min(1-self.radius, self.cy))
        else:
            # ── 球體：握拳抓取 ─────────────────────────────────────────────
            prev_grabbed = self.grabbed_by
            self.grabbed_by = None
            for label, lms in hands.items():
                px, py = palm_center(lms)
                if is_fist(lms) and math.hypot(px-self.cx, py-self.cy) < GRAB_BALL_RANGE:
                    self.grabbed_by = label
                    self.cx = px - self.grab_offset[0]
                    self.cy = py - self.grab_offset[1]
                    self.vx = self.vy = 0.0
                    break

            if self.grabbed_by:
                px, py = palm_center(hands[self.grabbed_by])
                self.grab_offset = (px-self.cx, py-self.cy)
            else:
                self.grab_offset = (0.0, 0.0)

            # 放開拋出
            if prev_grabbed and self.grabbed_by is None:
                vel = hand_vels.get(prev_grabbed, (0.0, 0.0))
                self.vx += vel[0] * THROW_MULT
                self.vy += vel[1] * THROW_MULT

            # 掌心推力
            if not self.grabbed_by:
                for label, vel in hand_vels.items():
                    if label not in hands: continue
                    px, py = palm_center(hands[label])
                    d     = math.hypot(px-self.cx, py-self.cy)
                    speed = math.hypot(vel[0], vel[1])
                    if d < self.radius*2.0 and speed > PUSH_THRESH:
                        nx, ny = vel[0]/speed, vel[1]/speed
                        self.vx += nx * speed * PUSH_FORCE
                        self.vy += ny * speed * PUSH_FORCE

            if not self.grabbed_by:
                self._physics_step()

        # ── 形變 ──────────────────────────────────────────────────────────
        speed_total = math.hypot(self.vx, self.vy)
        move_angle  = math.atan2(self.vy, self.vx) if speed_total > 1e-4 else 0

        # 球體被抓住時：恢復球狀，不做形變
        if self.grabbed_by and self.mode == 'ball':
            for i in range(N_VERTS):
                self.radii[i] += (1.0 - self.radii[i]) * 0.25
            self.bounce_squeeze *= 0.82
            return

        target_deform = [0.0] * N_VERTS
        for tx, ty in all_tips:
            dx = tx-self.cx; dy = ty-self.cy
            d_center = math.hypot(dx, dy)
            if d_center < 1e-6: continue
            tip_angle = math.atan2(dy, dx)
            for i, angle in enumerate(self.angles):
                delta = angle - tip_angle
                front = max(0.0, math.cos(delta))
                perp  = math.sin(delta) ** 2
                if d_center < self.radius * 0.90:
                    pen = (1.0 - d_center/self.radius) ** 1.2
                    target_deform[i] -= front * pen * INDENT_FORCE
                    target_deform[i] += perp  * pen * 0.55
                elif d_center < self.radius * 2.5:
                    prox = max(0.0, 1.0-(d_center-self.radius)/(self.radius*1.5))
                    target_deform[i] += front * prox * prox * PULL_FORCE

        if self.mode == 'ball':
            if speed_total > 0.002:
                for i, angle in enumerate(self.angles):
                    align = math.cos(angle - move_angle)
                    s = speed_total * 5.0
                    target_deform[i] += align * s * 0.55
                    target_deform[i] -= (1.0-abs(align)) * s * 0.25
            if self.bounce_squeeze > 0.01:
                for i, angle in enumerate(self.angles):
                    target_deform[i] -= abs(math.cos(angle-move_angle)) * self.bounce_squeeze * 0.45

        if self.mode == 'clay':
            for i in range(N_VERTS):
                goal = max(self.clay_memory[i] + target_deform[i], 0.15)
                self.radii[i] += (goal - self.radii[i]) * 0.40
                self.clay_memory[i] += (self.radii[i] - self.clay_memory[i]) * 0.04
                self.clay_memory[i] += (1.0 - self.clay_memory[i]) * CLAY_RESTORE
        else:
            for i in range(N_VERTS):
                goal = max(1.0 + target_deform[i], 0.15)
                self.radii[i] += (goal - self.radii[i]) * 0.45

        self.bounce_squeeze *= 0.82

    def draw(self, frame):
        h, w = frame.shape[:2]
        cx_px = int(self.cx * w)
        cy_px = int(self.cy * h)
        scale = min(w, h)

        # ── 速度光尾 ─────────────────────────────────────────────────────────
        if self.mode == 'ball' and len(self.trail) >= 2:
            tl = list(self.trail)
            trail_layer = np.zeros_like(frame)
            for i in range(1, len(tl)):
                t   = i / len(tl)
                spd = tl[i][2]
                px1 = int(tl[i-1][0]*w); py1 = int(tl[i-1][1]*h)
                px2 = int(tl[i][0]*w);   py2 = int(tl[i][1]*h)
                # 顏色：低速藍→中速青→高速橙
                heat = min(spd / 0.03, 1.0)
                r = int(255 * heat)
                g = int(180 * (1-abs(heat-0.5)*2))
                b = int(255 * (1-heat))
                r_px = max(1, int(self.radius * scale * 0.5 * t))
                cv2.line(trail_layer, (px1,py1), (px2,py2), (b,g,r), r_px)
            frame[:] = cv2.add(frame,
                cv2.GaussianBlur(trail_layer,(11,11),0))

        pts = []
        for i, angle in enumerate(self.angles):
            r_px = int(max(self.radii[i], 0.15) * self.radius * scale)
            pts.append([cx_px + int(math.cos(angle)*r_px),
                        cy_px + int(math.sin(angle)*r_px)])
        poly = np.array(pts, np.int32)

        avg_r = int(max(sum(self.radii)/N_VERTS, 0.15) * self.radius * scale)
        deform_amt = sum(abs(r-1.0) for r in self.radii) / N_VERTS

        if self.mode == 'clay':
            self._draw_clay(frame, poly, cx_px, cy_px, avg_r, deform_amt)
        else:
            self._draw_ball(frame, poly, cx_px, cy_px, avg_r, deform_amt)

        if self.grabbed_by:
            cv2.circle(frame, (cx_px, cy_px), 6, (0,255,255), -1)

    def _draw_ball(self, frame, poly, cx, cy, avg_r, deform_amt):
        """液態金屬材質：暗底 + 漸層 + 鏡面高光"""
        speed = math.hypot(self.vx, self.vy)
        heat  = min(speed / 0.025, 1.0)

        # 底色：深藍銀（靜止）→ 深紅橙（快速）
        base_b = int(20  + 60  * (1-heat))
        base_g = int(30  + 40  * (1-heat))
        base_r = int(20  + 100 * heat)

        # 1. 半透明填充
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (base_b, base_g, base_r))
        frame[:] = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

        # 2. 形變裂縫光效：形變越大，邊緣越亮
        crack_intensity = min(int(deform_amt * 800), 255)
        if crack_intensity > 20:
            crack_col = (min(base_b+crack_intensity, 255),
                         min(base_g+crack_intensity//2, 255),
                         min(base_r+crack_intensity, 255))
            cv2.polylines(frame, [poly], True, crack_col, 2)

        # 3. 外發光暈圈（多層）
        glow_b = min(base_b + 120, 255)
        glow_g = min(base_g + 80,  255)
        glow_r = min(base_r + 160, 255)
        for thickness, alpha_val in [(8, 0.08), (4, 0.15), (2, 0.4)]:
            glow_frame = frame.copy()
            cv2.polylines(glow_frame, [poly], True, (glow_b, glow_g, glow_r), thickness)
            frame[:] = cv2.addWeighted(glow_frame, alpha_val, frame, 1-alpha_val, 0)

        # 4. 鏡面高光（左上方白色橢圓，模擬光源）
        hx = cx - avg_r // 3
        hy = cy - avg_r // 3
        hr = max(avg_r // 4, 8)
        # 只在球範圍內繪高光
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        highlight = frame.copy()
        cv2.ellipse(highlight, (hx, hy), (hr, hr//2), -30, 0, 360, (240,240,255), -1)
        # 用 mask 限制高光在球內
        frame[:] = np.where(mask[:,:,np.newaxis] > 0,
                            cv2.addWeighted(highlight, 0.35, frame, 0.65, 0),
                            frame)

        # 5. 速度方向箭頭（快速時顯示）
        if speed > 0.004:
            ex = cx + int(self.vx/0.03*50)
            ey = cy + int(self.vy/0.03*50)
            cv2.arrowedLine(frame, (cx,cy), (ex,ey), (0,200,255), 2, tipLength=0.35)

    def _draw_clay(self, frame, poly, cx, cy, avg_r, deform_amt):
        """黏土材質：暖橘色 + 啞光質感 + 指印紋路"""
        heat = min(deform_amt * 2.5, 1.0)

        # 底色：橘棕（靜止）→ 深橘紅（大幅形變）
        base_b = int(20  + 15  * (1-heat))
        base_g = int(90  + 30  * (1-heat))
        base_r = int(180 + 60  * heat)

        # 1. 主體填充
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], (base_b, base_g, base_r))
        frame[:] = cv2.addWeighted(overlay, 0.80, frame, 0.20, 0)

        # 2. 啞光邊緣（比底色稍淺，不發光）
        edge_col = (min(base_b+40,255), min(base_g+30,255), min(base_r+20,255))
        cv2.polylines(frame, [poly], True, edge_col, 2)

        # 3. 指印凹陷：形變越大越有紋路感（輸出多個小暗點）
        if deform_amt > 0.05:
            for i in range(0, N_VERTS, N_VERTS//12):
                if self.radii[i] < 0.85:   # 凹陷的頂點才畫
                    angle = self.angles[i]
                    rx = cx + int(math.cos(angle) * self.radii[i] * avg_r)
                    ry = cy + int(math.sin(angle) * self.radii[i] * avg_r)
                    depth = int((1.0-self.radii[i]) * 60)
                    cv2.circle(frame, (rx, ry), 4,
                               (max(base_b-depth,0), max(base_g-depth,0), max(base_r-depth//2,0)), -1)

        # 4. 頂部柔光（模擬陶土光源）
        hx, hy = cx - avg_r//4, cy - avg_r//3
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        highlight = frame.copy()
        cv2.ellipse(highlight, (hx,hy), (avg_r//3, avg_r//5), -20, 0, 360,
                    (80, 160, 220), -1)
        frame[:] = np.where(mask[:,:,np.newaxis] > 0,
                            cv2.addWeighted(highlight, 0.18, frame, 0.82, 0),
                            frame)

# ── UI 面板 ────────────────────────────────────────────────────────────────────

PANEL_H = 80   # 底部面板高度（在 display 座標系）

# ── 中文字型 ──────────────────────────────────────────────────────────────────

def _load_cjk_font(size):
    candidates = [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msjh.ttc",
        "C:/Windows/Fonts/mingliu.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()

_FONT_BTN  = _load_cjk_font(26)
_FONT_HUD  = _load_cjk_font(17)
_FONT_LBL  = _load_cjk_font(14)


def put_cjk(frame, text, pos, font, color=(255, 255, 255)):
    """在 OpenCV frame 上用 PIL 繪製中文字，回傳修改後的 frame。"""
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def rounded_rect(img, x1, y1, x2, y2, r, color, thick=-1):
    """Filled (thick=-1) or outlined rounded rectangle."""
    r = min(r, (x2 - x1) // 2, (y2 - y1) // 2)
    if r < 1:
        r = 1
    if thick == -1:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thick, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thick, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thick, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thick, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 0, 180, 270, color, thick, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 0, 270, 360, color, thick, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 0,  90, 180, color, thick, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0,   0,  90, color, thick, cv2.LINE_AA)


class UIPanel:
    """底部簡易控制列：球體 / 黏土 兩個大按鈕。"""

    def __init__(self):
        self._btn_rects: list[tuple] = []

    def _layout(self, dw, dh):
        panel_y = dh - PANEL_H
        pad, gap = 16, 12
        bw  = (dw - pad * 2 - gap) // 2
        bh  = PANEL_H - pad * 2
        by  = panel_y + pad
        self._btn_rects = [
            (pad,              by, bw, bh, 'ball'),
            (pad + bw + gap,   by, bw, bh, 'clay'),
        ]
        return panel_y

    def draw(self, display, mode):
        dh, dw = display.shape[:2]
        panel_y = self._layout(dw, dh)

        ov = display.copy()
        cv2.rectangle(ov, (0, panel_y), (dw, dh), (10, 12, 22), -1)
        display[:] = cv2.addWeighted(ov, 0.88, display, 0.12, 0)
        cv2.line(display, (0, panel_y),     (dw, panel_y),     (0, 100, 200), 3)
        cv2.line(display, (0, panel_y + 1), (dw, panel_y + 1), (0, 180, 255), 1)

        LABELS = {'ball': '球體', 'clay': '黏土'}
        for (bx, by, bw, bh, act) in self._btn_rects:
            active = (act == mode)
            r = 10
            if active:
                ov2 = display.copy()
                rounded_rect(ov2, bx-5, by-5, bx+bw+5, by+bh+5, r+5, (0, 80, 180), -1)
                display[:] = cv2.addWeighted(ov2, 0.30, display, 0.70, 0)
                rounded_rect(display, bx, by, bx+bw, by+bh, r, (0, 140, 255), -1)
                rounded_rect(display, bx, by, bx+bw, by+bh, r, (80, 210, 255), 2)
                tc = (255, 255, 255)
            else:
                rounded_rect(display, bx, by, bx+bw, by+bh, r, (20, 25, 40), -1)
                rounded_rect(display, bx, by, bx+bw, by+bh, r, (50, 60, 95), 1)
                tc = (180, 195, 230)   # 提高對比度
            lbl  = LABELS[act]
            bbox = _FONT_BTN.getbbox(lbl)
            tw   = bbox[2] - bbox[0]
            th   = bbox[3] - bbox[1]
            tx   = bx + (bw - tw) // 2 - bbox[0]
            ty   = by + (bh - th) // 2 - bbox[1]
            display = put_cjk(display, lbl, (tx, ty), _FONT_BTN, tc)

        return display   # put_cjk 每次回傳新 array，必須往外傳

    def on_mouse(self, event, x, y, flags, obj):
        if event == cv2.EVENT_LBUTTONDOWN:
            for (bx, by, bw, bh, act) in self._btn_rects:
                if bx <= x <= bx+bw and by <= y <= by+bh:
                    obj.set_mode(act)
                    print(f'→ {"球體" if act == "ball" else "黏土"}模式')

# ── 相機 ──────────────────────────────────────────────────────────────────────

def open_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            # 優先要求 1080p，相機不支援會自動降級
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"相機 index={idx} 開啟成功  解析度: {w}x{h}")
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
        print("找不到相機。"); sys.exit(1)

    obj             = MorphObject(x=0.5, y=0.38, radius=0.13)
    hand_vels       = {'Left': HandVelocity(), 'Right': HandVelocity()}
    ui              = UIPanel()
    guide           = TutorialOverlay('球體 / 黏土 — 手勢導引', MORPH_BALL_CARDS)
    prev_time       = time.time()
    frame_ts        = 0
    zoom            = 1.0
    gesture_frames  = 0
    GESTURE_THRESH  = 20

    HAND_COLORS = {'Left': (80,210,80), 'Right': (80,140,255)}
    DISPLAY_W   = 1280
    fullscreen  = False

    cv2.namedWindow('Morph Ball', cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback('Morph Ball', ui.on_mouse, obj)
    print("操作：SPACE=切換模式  Z/X=縮放  F=全螢幕  Q=離開")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)

            # 縮放：把中央裁切區域放大回全框，讓人顯示較小
            if zoom < 0.99:
                fh, fw = frame.shape[:2]
                cx, cy = fw // 2, fh // 2
                cw, ch = int(fw * zoom), int(fh * zoom)
                x1, y1 = cx - cw//2, cy - ch//2
                frame = cv2.resize(frame[y1:y1+ch, x1:x1+cw], (fw, fh),
                                   interpolation=cv2.INTER_CUBIC)

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_ts += 33
            result   = detector.detect_for_video(mp_image, frame_ts)

            hands = {}
            for hand_lms, hl in zip(result.hand_landmarks, result.handedness):
                label = hl[0].category_name if hl else "Right"
                hands[label] = hand_lms
                draw_hand(frame, hand_lms, HAND_COLORS.get(label,(200,200,200)))
                if label in hand_vels:
                    pcx, pcy = palm_center(hand_lms)
                    hand_vels[label].update(pcx, pcy)

            # ── 手勢切換模式（比V/剪刀 = 食指+中指伸直）──
            switch_detected = any(_is_switch_gesture(lms) for lms in hands.values())
            if switch_detected:
                gesture_frames += 1
                if gesture_frames == GESTURE_THRESH:
                    obj.set_mode('clay' if obj.mode=='ball' else 'ball')
            else:
                gesture_frames = 0

            cur_vels = {lbl: hv.velocity() for lbl,hv in hand_vels.items()}
            obj.update(hands, cur_vels)
            obj.draw(frame)

            now = time.time()
            fps = 1.0/max(now-prev_time, 1e-6); prev_time = now

            # Scale with bicubic interpolation for sharper image
            fh, fw = frame.shape[:2]
            dh = int(fh * DISPLAY_W / fw)
            display = cv2.resize(frame, (DISPLAY_W, dh), interpolation=cv2.INTER_CUBIC)

            # HUD badge（中文，在 display 空間繪製）
            mode_text  = "黏土" if obj.mode == 'clay' else "球體"
            mode_color = (60, 120, 220) if obj.mode == 'clay' else (0, 160, 255)
            gesture_hint = f"  切換中 {'▓'*(gesture_frames//4)}{'░'*(5-gesture_frames//4)}" if gesture_frames > 0 else ""
            badge_txt  = f" {mode_text}  手：{len(hands)}  FPS：{fps:.0f}  縮放：{zoom:.0%}{gesture_hint} "
            bbox = _FONT_HUD.getbbox(badge_txt)
            btw  = bbox[2] - bbox[0]
            bth  = bbox[3] - bbox[1]
            badge_ov = display.copy()
            rounded_rect(badge_ov, 8, 8, btw + 24, bth + 20, 8, (10, 12, 22))
            display[:] = cv2.addWeighted(badge_ov, 0.82, display, 0.18, 0)
            rounded_rect(display, 8, 8, btw + 24, bth + 20, 8, mode_color, 1)
            display = put_cjk(display, badge_txt, (12, 10), _FONT_HUD, (230, 235, 245))

            # 底部面板
            display = ui.draw(display, obj.mode)

            # 手勢導引覆蓋層
            guide.tick()
            display = guide.draw(display)

            cv2.imshow('Morph Ball', display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27): break
            elif key == ord('h'): guide.toggle()
            elif key == ord('f'):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty('Morph Ball', cv2.WND_PROP_FULLSCREEN, prop)
            elif key == ord(' '):
                obj.set_mode('clay' if obj.mode=='ball' else 'ball')
            elif key == ord('z'):
                zoom = max(0.4, round(zoom - 0.1, 1))
                print(f'縮放：{zoom:.0%}')
            elif key == ord('x'):
                zoom = min(1.0, round(zoom + 0.1, 1))
                print(f'縮放：{zoom:.0%}')

            if cv2.getWindowProperty('Morph Ball', cv2.WND_PROP_VISIBLE) < 1: break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

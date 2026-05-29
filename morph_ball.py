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

PARAMS_FILE = "params.json"

DEFAULT_PARAMS = {
    # 球模式物理
    "gravity":      {"val": 0.0009, "step": 0.0001, "min": 0.0,  "max": 0.003,  "label": "重力"},
    "restitution":  {"val": 0.52,   "step": 0.04,   "min": 0.0,  "max": 1.0,    "label": "彈性"},
    "drag":         {"val": 0.988,  "step": 0.002,  "min": 0.90, "max": 1.0,    "label": "空氣阻力"},
    "throw_mult":   {"val": 2.5,    "step": 0.2,    "min": 0.5,  "max": 8.0,    "label": "拋出倍率"},
    "push_force":   {"val": 3.5,    "step": 0.3,    "min": 0.5,  "max": 10.0,   "label": "推力"},
    # 形變
    "indent_force": {"val": 1.8,    "step": 0.1,    "min": 0.3,  "max": 5.0,    "label": "凹陷力"},
    "pull_force":   {"val": 1.4,    "step": 0.1,    "min": 0.3,  "max": 5.0,    "label": "拉伸力"},
    # 黏土模式
    "clay_restore": {"val": 0.018,  "step": 0.005,  "min": 0.001,"max": 0.15,   "label": "黏土回彈"},
    "clay_drag":    {"val": 0.70,   "step": 0.05,   "min": 0.3,  "max": 0.95,   "label": "黏土阻力"},
}

def load_params():
    p = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
    if os.path.exists(PARAMS_FILE):
        try:
            saved = json.load(open(PARAMS_FILE))
            for k in p:
                if k in saved:
                    p[k]["val"] = float(saved[k])
            print(f"已載入 {PARAMS_FILE}")
        except Exception:
            pass
    return p

def save_params(params):
    data = {k: params[k]["val"] for k in params}
    json.dump(data, open(PARAMS_FILE, "w"), indent=2, ensure_ascii=False)
    print(f"已儲存 {PARAMS_FILE}")

def reset_params(params):
    for k in params:
        params[k]["val"] = DEFAULT_PARAMS[k]["val"]

def p(params, key):
    return params[key]["val"]

# ── 手部常數 ──────────────────────────────────────────────────────────────────

INDEX_TIP    = 8
THUMB_TIP    = 4
FINGERTIP_IDS = [4, 8, 12, 16, 20]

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
        # 黏土記憶形狀（慢慢跟著當前形狀走）
        self.clay_memory = [1.0] * N_VERTS
        self.bounce_squeeze = 0.0
        self.mode = 'ball'    # 'ball' or 'clay'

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

    def _physics_step(self, params):
        g    = p(params, "gravity")
        drag = p(params, "drag")
        rest = p(params, "restitution")

        if self.mode == 'clay':
            # 黏土：極高阻力，無重力
            self.vx *= p(params, "clay_drag")
            self.vy *= p(params, "clay_drag")
        else:
            self.vy += g
            self.vx *= drag
            self.vy *= drag

        self.cx += self.vx
        self.cy += self.vy

        wall_hit = False
        if self.cx - self.radius < 0:
            self.cx = self.radius
            self.vx = abs(self.vx) * (rest if self.mode=='ball' else 0.1)
            wall_hit = True
        elif self.cx + self.radius > 1:
            self.cx = 1 - self.radius
            self.vx = -abs(self.vx) * (rest if self.mode=='ball' else 0.1)
            wall_hit = True
        if self.cy - self.radius < 0:
            self.cy = self.radius
            self.vy = abs(self.vy) * (rest if self.mode=='ball' else 0.1)
            wall_hit = True
        elif self.cy + self.radius > 1:
            self.cy = 1 - self.radius
            self.vy = -abs(self.vy) * (rest if self.mode=='ball' else 0.1)
            wall_hit = True

        if wall_hit and self.mode == 'ball':
            speed = math.hypot(self.vx, self.vy)
            self.bounce_squeeze = min(speed * 8, 0.5)

    def update(self, hands, hand_vels, params):
        all_tips = [(lms[tid].x, lms[tid].y)
                    for lms in hands.values()
                    for tid in FINGERTIP_IDS]

        # ── 抓取 ──
        was_grabbed = self.grabbed_by is not None
        self.grabbed_by = None
        for label, lms in hands.items():
            if pinch_dist(lms) < GRAB_PINCH_DIST:
                ix, iy = lms[INDEX_TIP].x, lms[INDEX_TIP].y
                if math.hypot(ix-self.cx, iy-self.cy) < GRAB_BALL_RANGE:
                    self.grabbed_by = label
                    self.cx = ix - self.grab_offset[0]
                    self.cy = iy - self.grab_offset[1]
                    self.vx = self.vy = 0.0
                    break

        if self.grabbed_by:
            lms = hands[self.grabbed_by]
            ix, iy = lms[INDEX_TIP].x, lms[INDEX_TIP].y
            self.grab_offset = (ix-self.cx, iy-self.cy)
        else:
            self.grab_offset = (0.0, 0.0)

        # 放開：拋出
        if was_grabbed and self.grabbed_by is None and self.mode == 'ball':
            for vel in hand_vels.values():
                self.vx += vel[0] * p(params, "throw_mult")
                self.vy += vel[1] * p(params, "throw_mult")

        # 手指推力（球模式）
        if not self.grabbed_by and self.mode == 'ball':
            for label, vel in hand_vels.items():
                if label not in hands: continue
                lms = hands[label]
                ix, iy = lms[INDEX_TIP].x, lms[INDEX_TIP].y
                d     = math.hypot(ix-self.cx, iy-self.cy)
                speed = math.hypot(vel[0], vel[1])
                if d < self.radius*1.8 and speed > PUSH_THRESH:
                    nx, ny = vel[0]/speed, vel[1]/speed
                    self.vx += nx * speed * p(params, "push_force")
                    self.vy += ny * speed * p(params, "push_force")

        # 物理步驟
        if not self.grabbed_by:
            self._physics_step(params)

        # ── 形變 ──
        speed_total = math.hypot(self.vx, self.vy)
        move_angle  = math.atan2(self.vy, self.vx) if speed_total > 1e-4 else 0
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
                    target_deform[i] -= front * pen * p(params, "indent_force")
                    target_deform[i] += perp  * pen * 0.55
                elif d_center < self.radius * 2.5:
                    prox = max(0.0, 1.0-(d_center-self.radius)/(self.radius*1.5))
                    target_deform[i] += front * prox * prox * p(params, "pull_force")

        # 球模式：運動拉長 + 撞牆壓扁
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

        # 插值更新
        if self.mode == 'clay':
            restore_rate = p(params, "clay_restore")
            alpha_deform = 0.40
            for i in range(N_VERTS):
                # 有手指時：立即反應
                goal = max(self.clay_memory[i] + target_deform[i], 0.15)
                self.radii[i] += (goal - self.radii[i]) * alpha_deform
                # 記憶慢慢跟著當前形狀（壓扁後保持）
                self.clay_memory[i] += (self.radii[i] - self.clay_memory[i]) * 0.04
                # 記憶本身非常緩慢回到 1.0（黏土最終會鬆弛）
                self.clay_memory[i] += (1.0 - self.clay_memory[i]) * restore_rate
        else:
            alpha = 0.45
            for i in range(N_VERTS):
                goal = max(1.0 + target_deform[i], 0.15)
                self.radii[i] += (goal - self.radii[i]) * alpha

        self.bounce_squeeze *= 0.82

    def draw(self, frame):
        h, w = frame.shape[:2]
        cx_px = int(self.cx * w)
        cy_px = int(self.cy * h)
        scale = min(w, h)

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

# ── 參數面板繪製 ──────────────────────────────────────────────────────────────

def draw_param_panel(frame, params, param_keys, selected_idx, mode):
    h, w = frame.shape[:2]
    panel_x = w - 280
    panel_y = 50

    mode_label = "🔵 球體模式 (C=切換)" if mode == 'ball' else "🟠 黏土模式 (B=切換)"
    cv2.putText(frame, mode_label, (panel_x, panel_y - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

    for i, key in enumerate(param_keys):
        pd = params[key]
        is_sel = (i == selected_idx)
        txt = f"{'>' if is_sel else ' '} {pd['label']}: {pd['val']:.4f}"
        col = (0, 255, 100) if is_sel else (180, 180, 180)
        cv2.putText(frame, txt, (panel_x, panel_y + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1 if not is_sel else 2)

    hint_y = panel_y + len(param_keys)*22 + 10
    for line in ["[/]: 選參數", "+/-: 調整值", "R: 重設  S: 儲存"]:
        cv2.putText(frame, line, (panel_x, hint_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120,120,120), 1)
        hint_y += 18

# ── 相機 ──────────────────────────────────────────────────────────────────────

def open_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"相機 index={idx} 開啟成功"); return cap
            cap.release()
    return None

# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    wide_mode = '--wide' in sys.argv
    ensure_model()

    params     = load_params()
    param_keys = list(params.keys())
    sel_idx    = 0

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

    obj       = MorphObject(x=0.5, y=0.38, radius=0.13)
    hand_vels = {'Left': HandVelocity(), 'Right': HandVelocity()}
    prev_time = time.time()
    frame_ts  = 0

    HAND_COLORS = {'Left': (80,210,80), 'Right': (80,140,255)}

    print("B=球模式  C=黏土模式  SPACE=切換  [/]=選參數  +/-=調整  S=存  R=重設  F=全螢幕  Q=離開")

    DISPLAY_W = 1280   # 目標顯示寬度（保持原始比例縮放）
    fullscreen = False

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)

            if wide_mode:
                fh, fw = frame.shape[:2]
                small  = cv2.resize(frame, (int(fw*0.7), int(fh*0.7)))
                canvas = np.zeros_like(frame)
                ox = (fw-small.shape[1])//2; oy = (fh-small.shape[0])//2
                canvas[oy:oy+small.shape[0], ox:ox+small.shape[1]] = small
                frame = canvas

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
                    hand_vels[label].update(hand_lms[INDEX_TIP].x, hand_lms[INDEX_TIP].y)

            cur_vels = {lbl: hv.velocity() for lbl,hv in hand_vels.items()}
            obj.update(hands, cur_vels, params)
            obj.draw(frame)

            draw_param_panel(frame, params, param_keys, sel_idx, obj.mode)

            now = time.time()
            fps = 1.0/max(now-prev_time, 1e-6); prev_time = now
            mode_tag = "CLAY" if obj.mode=='clay' else "BALL"
            cv2.putText(frame,
                        f"[{mode_tag}] Hands:{len(hands)}  FPS:{fps:.1f}  Q=quit",
                        (10,26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

            # 等比例縮放到目標顯示寬度
            fh, fw = frame.shape[:2]
            dh = int(fh * DISPLAY_W / fw)
            display = cv2.resize(frame, (DISPLAY_W, dh), interpolation=cv2.INTER_LINEAR)
            cv2.imshow('Morph Ball', display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27): break
            elif key == ord('f'):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty('Morph Ball', cv2.WND_PROP_FULLSCREEN, prop)
            elif key == ord('b'): obj.set_mode('ball'); print("→ 球體模式")
            elif key == ord('c'): obj.set_mode('clay'); print("→ 黏土模式")
            elif key == ord(' '): obj.set_mode('clay' if obj.mode=='ball' else 'ball')
            elif key == ord('['): sel_idx = (sel_idx - 1) % len(param_keys)
            elif key == ord(']'): sel_idx = (sel_idx + 1) % len(param_keys)
            elif key == ord('r'): reset_params(params); print("參數已重設")
            elif key == ord('s'): save_params(params)
            elif key in (ord('+'), ord('=')):   # + 增加
                pd = params[param_keys[sel_idx]]
                pd["val"] = round(min(pd["val"] + pd["step"], pd["max"]), 6)
                print(f"  {pd['label']} = {pd['val']}")
            elif key == ord('-'):               # - 減少
                pd = params[param_keys[sel_idx]]
                pd["val"] = round(max(pd["val"] - pd["step"], pd["min"]), 6)
                print(f"  {pd['label']} = {pd['val']}")

            if cv2.getWindowProperty('Morph Ball', cv2.WND_PROP_VISIBLE) < 1: break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

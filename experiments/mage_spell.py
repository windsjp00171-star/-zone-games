"""
mage_spell.py — 法師魔法施法系統

  張開手掌 → 掌心幻化出旋轉魔法方塊
  持續展示 → 方塊旋轉、符文環繞、能量光束
  快速揮手 → 投射出去，帶光軌拖尾，碰壁爆炸
  雙手各自獨立施法

  F=全螢幕  Q=離開
"""

import sys, os, math, time, random, collections, urllib.request
import cv2
import numpy as np
import mediapipe as mp
import mediapipe.tasks as mp_tasks
from PIL import Image, ImageDraw, ImageFont
from tutorial import TutorialOverlay, MAGE_SPELL_CARDS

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

# ── 中文字型 ──────────────────────────────────────────────────────────────────

def _load_font(size):
    for path in [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msjh.ttc",
    ]:
        if os.path.exists(path):
            try: return ImageFont.truetype(path, size)
            except: pass
    return ImageFont.load_default()

_FONT_HUD  = _load_font(17)
_FONT_BIG  = _load_font(28)

def put_cjk(frame, text, pos, color=(255,255,255), font=None):
    if font is None: font = _FONT_HUD
    img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ── 3D 魔法方塊 ───────────────────────────────────────────────────────────────

_CUBE_V = np.array([
    [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
    [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1],
], dtype=np.float64)

_CUBE_FACES = [
    [0,1,2,3], [4,5,6,7], [0,1,5,4],
    [3,2,6,7], [0,3,7,4], [1,2,6,5],
]

_FACE_BGR = [
    (210, 50,160), (230, 90,190), (170, 30,130),
    (250,110,210), (190, 50,140), (220, 80,180),
]

_CUBE_EDGES = [
    (0,1),(1,2),(2,3),(3,0),
    (4,5),(5,6),(6,7),(7,4),
    (0,4),(1,5),(2,6),(3,7),
]

def _rot(ax, ay, az):
    cx,sx = math.cos(ax),math.sin(ax)
    cy,sy = math.cos(ay),math.sin(ay)
    cz,sz = math.cos(az),math.sin(az)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return Rz @ Rx @ Ry

def _proj(v3d, cx, cy, size):
    pts = []
    for v in v3d:
        z = v[2] + 4.5
        f = 4.5 / z
        pts.append((int(cx + v[0]*f*size), int(cy + v[1]*f*size)))
    return pts

# ── 粒子系統 ──────────────────────────────────────────────────────────────────

class Particle:
    __slots__ = ('x','y','vx','vy','life','max_life','color','r')
    def __init__(self, x, y, vx, vy, life, color, r=5):
        self.x=x; self.y=y; self.vx=vx; self.vy=vy
        self.life=self.max_life=life; self.color=color; self.r=r
    def update(self):
        self.x+=self.vx; self.y+=self.vy
        self.vy+=0.0003; self.vx*=0.97; self.vy*=0.97
        self.life-=1
        return self.life>0

class ParticleSystem:
    def __init__(self): self._p: list[Particle] = []

    def add(self, x, y, vx, vy, life, color, r=5):
        self._p.append(Particle(x,y,vx,vy,life,color,r))

    def burst(self, x, y, n, color, speed=0.016, life=40):
        for _ in range(n):
            a = random.uniform(0,2*math.pi)
            s = random.uniform(speed*0.3, speed)
            self.add(x,y, math.cos(a)*s, math.sin(a)*s,
                     random.randint(life//2,life), color,
                     r=random.randint(3,8))

    def update(self):
        self._p = [p for p in self._p if p.update()]

    def render_additive(self, w, h):
        layer = np.zeros((h,w,3), np.uint8)
        for p in self._p:
            t = p.life/p.max_life
            px,py = int(p.x*w), int(p.y*h)
            ro = max(1, int(p.r*t*2))
            ri = max(1, int(p.r*t))
            dim    = tuple(int(c*t*0.35) for c in p.color)
            bright = tuple(int(c*t)      for c in p.color)
            cv2.circle(layer,(px,py),ro,dim,-1)
            cv2.circle(layer,(px,py),ri,bright,-1)
        return layer

# ── 手掌工具 ──────────────────────────────────────────────────────────────────

_PALM_IDS = [0,5,9,13,17]

_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def palm_center(lms):
    return (sum(lms[i].x for i in _PALM_IDS)/5,
            sum(lms[i].y for i in _PALM_IDS)/5)

def _finger_extended(lms, tip, pip):
    wx,wy = lms[0].x, lms[0].y
    above = lms[tip].y < lms[pip].y
    far   = math.hypot(lms[tip].x-wx,lms[tip].y-wy) > \
            math.hypot(lms[pip].x-wx,lms[pip].y-wy)*0.82
    return above or far

def detect_gesture(lms):
    """回傳 'open' / 'point' / 'fist' / 'other'"""
    ext = [_finger_extended(lms, t, p)
           for t,p in zip([8,12,16,20],[6,10,14,18])]
    n = sum(ext)
    if n >= 3:            return 'open'
    if ext[0] and n == 1: return 'point'   # 只有食指伸直 = 比1
    if n == 0:            return 'fist'
    return 'other'

def is_open(lms):
    return detect_gesture(lms) == 'open'

def palm_facing_up(lms, handedness='Right'):
    """
    掌心朝上（施法姿勢）：叉積的 Y 分量
      MediaPipe y 朝下，所以 ny < 0 = 法向量朝上（天花板）
      右手掌心朝上 → ny < 0
      左手掌心朝上 → ny > 0
    """
    w   = lms[0]; i5 = lms[5]; p17 = lms[17]
    v1z, v1x = i5.z-w.z,  i5.x-w.x
    v2z, v2x = p17.z-w.z, p17.x-w.x
    ny = v1z*v2x - v1x*v2z   # cross product y 分量
    # 正規化後設門檻，避免側面誤觸
    import math
    nx = (i5.y-w.y)*(p17.z-w.z) - (i5.z-w.z)*(p17.y-w.y)
    nz = (i5.x-w.x)*(p17.y-w.y) - (i5.y-w.y)*(p17.x-w.x)
    mag = math.sqrt(nx*nx + ny*ny + nz*nz) + 1e-6
    ny_norm = ny / mag
    return (ny_norm < -0.25) if handedness == 'Right' else (ny_norm > 0.25)

def palm_facing_outward(lms):
    """掌心大致朝向鏡頭（推出/防禦姿勢）"""
    return (lms[0].z - lms[9].z) > 0.05

def draw_hand(frame, lms):
    h,w = frame.shape[:2]
    pts = [(int(l.x*w),int(l.y*h)) for l in lms]
    for a,b in _CONNECTIONS:
        cv2.line(frame,pts[a],pts[b],(70,25,110),1)
    for pt in pts:
        cv2.circle(frame,pt,2,(90,35,140),-1)

class VelTracker:
    def __init__(self): self.buf = collections.deque(maxlen=8)
    def push(self,x,y): self.buf.append((x,y))
    def speed(self):
        if len(self.buf)<3: return 0.0
        r = list(self.buf)[-4:]
        return max(math.hypot(r[i][0]-r[i-1][0],r[i][1]-r[i-1][1])
                   for i in range(1,len(r)))
    def vel(self):
        if len(self.buf)<3: return 0.0,0.0
        n = min(4,len(self.buf))
        return ((self.buf[-1][0]-self.buf[-n][0])/(n-1),
                (self.buf[-1][1]-self.buf[-n][1])/(n-1))


class MagicCircle:
    """雙手張開時，兩手之間出現奇異博士風旋轉魔法陣"""
    APPEAR_FRAMES = 45

    def __init__(self):
        self.progress = 0.0
        self.cx = self.cy = 0.5
        self.radius = 0.15
        self._angles = [0.0, 0.0, 0.0, 0.0]
        self._speeds = [0.022, -0.016, 0.011, -0.007]

    def update(self, hands):
        both_open = (
            len(hands) >= 2 and
            all(detect_gesture(lms) == 'open' for lms in hands.values())
        )
        if both_open:
            centers = [palm_center(lms) for lms in hands.values()]
            self.cx = sum(c[0] for c in centers) / 2
            self.cy = sum(c[1] for c in centers) / 2
            dx = centers[0][0] - centers[1][0]
            dy = centers[0][1] - centers[1][1]
            dist = math.hypot(dx, dy)
            self.radius = min(0.28, max(0.08, dist * 0.44))
            self.progress = min(1.0, self.progress + 1/self.APPEAR_FRAMES)
        else:
            self.progress = max(0.0, self.progress - 1.5/self.APPEAR_FRAMES)
        for i in range(4):
            self._angles[i] += self._speeds[i]

    def draw(self, frame):
        if self.progress < 0.01: return
        h, w = frame.shape[:2]
        cx = int(self.cx * w)
        cy = int(self.cy * h)
        R  = int(self.radius * min(w, h))
        p  = self.progress
        layer = np.zeros_like(frame)
        GOLD  = (0, 215, 255)
        GOLD2 = (20, 190, 240)
        WHITE = (200, 235, 255)
        # 最外圈 + 刻度
        cv2.circle(layer, (cx, cy), R, GOLD, max(1, int(3*p)))
        for i in range(24):
            a = self._angles[0] + 2*math.pi*i/24
            l = int((12 if i % 6 == 0 else 6) * p)
            cv2.line(layer,
                     (int(cx+math.cos(a)*R), int(cy+math.sin(a)*R)),
                     (int(cx+math.cos(a)*(R-l)), int(cy+math.sin(a)*(R-l))),
                     GOLD, max(1, int(2*p)))
        # 第二圈（逆轉）+ 12顆光點
        R2 = int(R*0.74)
        cv2.circle(layer, (cx, cy), R2, GOLD2, max(1, int(2*p)))
        for i in range(12):
            a = self._angles[1] + 2*math.pi*i/12
            cv2.circle(layer,
                       (int(cx+math.cos(a)*R2), int(cy+math.sin(a)*R2)),
                       max(2, int(4*p)), GOLD, -1)
        # 兩個旋轉三角形（David星）
        R3 = int(R*0.52)
        for tri in range(2):
            off = self._angles[2] + math.pi*tri
            pts = np.array([
                (int(cx+math.cos(off+2*math.pi*j/3)*R3),
                 int(cy+math.sin(off+2*math.pi*j/3)*R3))
                for j in range(3)], np.int32)
            col = tuple(int(c*p) for c in (GOLD if tri == 0 else GOLD2))
            cv2.polylines(layer, [pts], True, col, max(1, int(2*p)))
        # 最內圈 + 輻射線
        R4 = int(R*0.30)
        cv2.circle(layer, (cx, cy), R4, WHITE, max(1, int(2*p)))
        for i in range(8):
            a = self._angles[3] + math.pi*i/4
            cv2.line(layer,
                     (int(cx+math.cos(a)*R4),     int(cy+math.sin(a)*R4)),
                     (int(cx+math.cos(a)*int(R4*0.35)), int(cy+math.sin(a)*int(R4*0.35))),
                     WHITE, 1)
        # 中心點
        cv2.circle(layer, (cx, cy), max(3, int(8*p)), WHITE, -1)
        # 發光
        blr = cv2.GaussianBlur(layer, (23, 23), 0)
        frame[:] = cv2.add(frame, cv2.addWeighted(blr, 0.8*p, layer, 0.6*p, 0))


class Portal:
    """食指劃圈召喚傳送門光圈"""
    def __init__(self, label):
        self.label  = label
        self.state  = 'idle'
        self.cx = self.cy = 0.5
        self.radius = 0.1
        self.life   = 0
        self.MAX_LIFE = 90
        self._trail     = collections.deque(maxlen=60)
        self._angle_acc = 0.0
        self._last_a    = None
        self._spin      = 0.0

    def push_tip(self, tx, ty, gesture):
        if gesture != 'point':
            self._trail.clear(); self._angle_acc = 0.0; self._last_a = None
            return
        self._trail.append((tx, ty))
        if len(self._trail) < 8: return
        pts = list(self._trail)
        mcx = sum(p[0] for p in pts) / len(pts)
        mcy = sum(p[1] for p in pts) / len(pts)
        cur = math.atan2(ty-mcy, tx-mcx)
        if self._last_a is not None:
            da = cur - self._last_a
            if da >  math.pi: da -= 2*math.pi
            if da < -math.pi: da += 2*math.pi
            self._angle_acc += da
        self._last_a = cur
        if abs(self._angle_acc) > 1.6*math.pi and len(self._trail) > 25:
            rad = sum(math.hypot(p[0]-mcx, p[1]-mcy) for p in pts) / len(pts)
            if rad > 0.03 and self.state == 'idle':
                self.cx = mcx; self.cy = mcy; self.radius = rad
                self.state = 'active'; self.life = self.MAX_LIFE
            self._trail.clear(); self._angle_acc = 0.0; self._last_a = None

    def update(self, ps: ParticleSystem):
        if self.state == 'idle': return
        self.life -= 1
        self._spin += 0.04
        if self.life <= 0: self.state = 'idle'; return
        t = random.uniform(0, 2*math.pi)
        sx = self.cx + math.cos(t)*self.radius
        sy = self.cy + math.sin(t)*self.radius
        ps.add(sx, sy, random.uniform(-0.006,0.006),
               random.uniform(-0.006,0.006),
               random.randint(8, 18), (50,140,255), r=4)

    def draw(self, frame):
        if self.state == 'idle': return
        h, w = frame.shape[:2]
        cx = int(self.cx*w); cy = int(self.cy*h)
        R  = int(self.radius*min(w, h))
        t  = self.life / self.MAX_LIFE
        ORANGE = (50, 150, 255); OB = (30, 200, 255)
        layer = np.zeros_like(frame)
        cv2.circle(layer, (cx,cy), R, OB, max(2, int(4*t)))
        cv2.circle(layer, (cx,cy), R+4, ORANGE, max(1, int(2*t)))
        cv2.circle(layer, (cx,cy), int(R*0.82),
                   tuple(int(c*0.18*t) for c in ORANGE), -1)
        for i in range(16):
            a = self._spin + 2*math.pi*i/16
            rx = int(cx+math.cos(a)*R); ry = int(cy+math.sin(a)*R)
            cv2.circle(layer, (rx,ry), max(2, int(3*t)), OB, -1)
        blr = cv2.GaussianBlur(layer, (25, 25), 0)
        frame[:] = cv2.add(frame, cv2.addWeighted(blr, t, layer, 0.8, 0))


class MagicShield:
    """張手推出生成六角防護盾，可擋飛行方塊"""
    APPEAR_FRAMES = 20

    def __init__(self, label):
        self.label     = label
        self.progress  = 0.0
        self.cx = self.cy = 0.5
        self.size      = 0.085
        self.hit_flash = 0

    @property
    def active(self):
        return self.progress > 0.5

    def update(self, lms, gesture):
        if lms is not None and gesture == 'open' and palm_facing_outward(lms):
            px, py = palm_center(lms)
            self.cx = px; self.cy = py
            self.progress = min(1.0, self.progress + 1/self.APPEAR_FRAMES)
        else:
            self.progress = max(0.0, self.progress - 1/self.APPEAR_FRAMES)
        if self.hit_flash > 0: self.hit_flash -= 1

    def check_block(self, cube, ps):
        if not self.active: return False
        if math.hypot(cube.x-self.cx, cube.y-self.cy) < self.size*1.3:
            ps.burst(cube.x, cube.y, 55, cube.face_colors[0], speed=0.036, life=55)
            for col in cube.face_colors[1::2]:
                ps.burst(cube.x, cube.y, 18, col, speed=0.025, life=38)
            ps.burst(cube.x, cube.y, 28, (200,235,255), speed=0.018, life=28)
            self.hit_flash = 18; return True
        return False

    def draw(self, frame):
        if self.progress < 0.01: return
        h, w = frame.shape[:2]
        cx = int(self.cx*w); cy = int(self.cy*h)
        R = int(self.size*min(w,h)*self.progress)
        if R < 5: return
        p = self.progress
        CYAN = (255, 210, 80)
        if self.hit_flash > 0:
            ff = self.hit_flash / 18
            CYAN = tuple(min(255, int(c + 140*ff)) for c in CYAN)
        layer = np.zeros_like(frame)
        hex_pts = np.array([
            (int(cx+math.cos(math.pi/6+math.pi*i/3)*R),
             int(cy+math.sin(math.pi/6+math.pi*i/3)*R))
            for i in range(6)], np.int32)
        cv2.fillPoly(layer, [hex_pts], tuple(int(c*0.22*p) for c in CYAN))
        cv2.polylines(layer, [hex_pts], True, CYAN, max(2, int(3*p)))
        for sc in [0.65, 0.35]:
            inner = np.array([
                (int(cx+math.cos(math.pi/6+math.pi*i/3)*R*sc),
                 int(cy+math.sin(math.pi/6+math.pi*i/3)*R*sc))
                for i in range(6)], np.int32)
            cv2.polylines(layer, [inner], True,
                         tuple(int(c*0.55*p) for c in CYAN), 1)
        for pt in hex_pts.tolist():
            cv2.line(layer, (cx,cy), tuple(pt), tuple(int(c*0.35*p) for c in CYAN), 1)
        cv2.circle(layer, (cx,cy), max(3, int(8*p)), CYAN, -1)
        blr = cv2.GaussianBlur(layer, (15, 15), 0)
        frame[:] = cv2.add(frame, cv2.addWeighted(blr, p*0.9, layer, 0.7, 0))


# ── 魔法方塊物件 ──────────────────────────────────────────────────────────────

THROW_THRESH        = 0.018   # 觸發投射的速度門檻
FLY_TIMEOUT_FRAMES  = 110     # 飛行幾幀後自動消失

class SpellCube:
    CONJURE_FRAMES = 35

    def __init__(self, hand_label):
        self.label    = hand_label
        self.state    = 'idle'     # idle/conjuring/held/flying
        self.x = self.y = 0.5
        self.vx = self.vy = 0.0
        self.ax = 0.25; self.ay = 0.0; self.az = 0.0
        self.progress    = 0.0
        self.trail       = collections.deque(maxlen=28)
        self.rune_a      = 0.0
        self.pulse       = 0.0
        self.fly_frames  = 0
        self.no_hand_f   = 0
        self.face_colors = list(_FACE_BGR)
        self.spin_rate   = 0.055
        self.gesture     = 'open'
        self.charge      = 0        # 充能幀數（比1靜止時累積）
        self.charge_max  = 80       # 滿充能幀數

    def _idle(self):
        self.state = 'idle'; self.progress = 0.0
        self.trail.clear(); self.fly_frames = 0
        self.no_hand_f = 0; self.charge = 0

    def _randomize_colors(self):
        import colorsys
        h = random.random()
        self.face_colors = []
        for _ in range(6):
            hv = (h + random.uniform(-0.06, 0.06)) % 1.0
            sv = random.uniform(0.65, 1.0)
            vv = random.uniform(0.65, 1.0)
            r,g,b = colorsys.hsv_to_rgb(hv, sv, vv)
            self.face_colors.append((int(b*255), int(g*255), int(r*255)))

    def update(self, px, py, tip_x, tip_y, detected, gesture, spd, vel_xy, ps: ParticleSystem,
               handedness='Right', lms=None):
        # px,py = 掌心；tip_x,tip_y = 食指尖
        open_palm = (gesture == 'open')

        # 旋轉速率依手勢切換
        if self.state == 'held':
            if gesture == 'point':
                self.spin_rate = min(self.spin_rate + 0.012, 0.22)  # 加速到劇烈
            else:
                self.spin_rate = max(self.spin_rate - 0.008, 0.055)  # 減速回慢轉

        self.ay     += self.spin_rate
        self.ax     += math.sin(self.ay*0.28)*0.009
        self.rune_a += 0.030 + self.spin_rate * 0.5
        self.pulse   = (math.sin(time.time()*4)+1)*0.5

        if self.state == 'idle':
            facing = (lms is None or palm_facing_up(lms, handedness))
            if detected:
                if open_palm and facing:
                    # ── 掌心朝上張開 → 掌心生成 ──
                    self.state = 'conjuring'
                    self.progress = 0.0
                    self.x, self.y = px, py
                    self._spawn_mode = 'palm'
                    self._randomize_colors()
                elif gesture == 'point':
                    # ── 比1 → 指尖野生成（快速、旋轉從一開始就劇烈）──
                    self.state = 'conjuring'
                    self.progress = 0.0
                    self.x, self.y = tip_x, tip_y
                    self._spawn_mode = 'point'
                    self.spin_rate = 0.14
                    self._randomize_colors()

        elif self.state == 'conjuring':
            self.progress = min(1.0, self.progress + 1/self.CONJURE_FRAMES)
            # 跟隨生成點：掌心模式跟掌心，指尖模式跟指尖
            if getattr(self, '_spawn_mode', 'palm') == 'point':
                self.x += (tip_x-self.x)*0.35
                self.y += (tip_y-self.y)*0.35
                anchor_x, anchor_y = tip_x, tip_y
            else:
                self.x += (px-self.x)*0.22
                self.y += (py-self.y)*0.22
                anchor_x, anchor_y = px, py
            if random.random() < self.progress*0.55:
                a = random.uniform(0,2*math.pi)
                r = random.uniform(0.03,0.08)
                ox,oy = self.x+math.cos(a)*r, self.y+math.sin(a)*r
                pc = random.choice(self.face_colors)
                bright = tuple(min(255,int(c*1.3)) for c in pc)
                ps.add(ox,oy, (self.x-ox)*0.04,(self.y-oy)*0.04,
                       random.randint(12,22), bright)
            if self.progress>=1.0: self.state='held'
            facing = (lms is None or palm_facing_up(lms, handedness))
            spawn_mode = getattr(self, '_spawn_mode', 'palm')
            cancel = not detected or gesture == 'fist'
            if spawn_mode == 'palm': cancel = cancel or not facing
            if cancel: self._idle()

        elif self.state == 'held':
            if gesture == 'point':
                # ── 比1：跟隨指尖（平滑），劇烈旋轉 + 充能 ──
                self.x += (tip_x-self.x)*0.35
                self.y += (tip_y-self.y)*0.35
                # 低速時累積充能，高速觸發拋出
                if spd < THROW_THRESH:
                    self.charge = min(self.charge + 1, self.charge_max)
                charge_ratio = self.charge / self.charge_max
                # 充能粒子：越滿越多越亮
                emit_prob = 0.3 + charge_ratio * 0.5
                if random.random() < emit_prob:
                    a = random.uniform(0, 2*math.pi)
                    r_spread = 0.004 + charge_ratio * 0.010
                    pc = random.choice(self.face_colors)
                    bright = tuple(min(255, int(c * (1 + charge_ratio))) for c in pc)
                    ps.add(tip_x, tip_y,
                           math.cos(a)*r_spread, math.sin(a)*r_spread,
                           random.randint(8, 20+int(charge_ratio*20)), bright,
                           r=int(4+charge_ratio*6))
                # 充能滿時外圈光環閃爍
                if self.charge >= self.charge_max:
                    h_frame, w_frame = 1, 1   # 會在 draw() 用實際尺寸
                    # 在 draw 裡處理：用 self.charge 判斷
            elif open_palm:
                # ── 張開手掌：浮在掌心，慢速旋轉 ──
                self.x += (px-self.x)*0.28
                self.y += (py-self.y)*0.28
                if random.random()<0.28:
                    a = random.uniform(0,2*math.pi)
                    r = 0.058+self.pulse*0.01
                    bx = self.x+math.cos(a)*r
                    by = self.y+math.sin(a)*r
                    pc = random.choice(self.face_colors)
                    ps.add(bx,by, math.cos(a)*0.003+random.uniform(-0.002,0.002),
                           math.sin(a)*0.003-0.005,
                           random.randint(14,28), pc)

            self.gesture = gesture

            # 投射：任何手勢快速揮動都能拋出
            if spd > THROW_THRESH:
                vx,vy = vel_xy
                charge_ratio = self.charge / self.charge_max
                base_mult = 11 if gesture == 'point' else 14
                mult = base_mult * (1 + charge_ratio * 1.8)  # 充能最多 2.8x
                self.vx = vx*mult; self.vy = vy*mult
                self.state='flying'; self.fly_frames=0
                self.no_hand_f = 0
                # 充能越多爆炸越大
                n_burst = int(30 + charge_ratio * 50)
                spd_burst = 0.028 + charge_ratio * 0.025
                ps.burst(self.x,self.y, n_burst, self.face_colors[0],
                         speed=spd_burst, life=int(45+charge_ratio*40))
                if charge_ratio > 0.5:
                    for col in self.face_colors[1:]:
                        ps.burst(self.x,self.y, 15, col, speed=spd_burst*0.7, life=40)
                self.charge = 0
            elif not detected:
                self.no_hand_f += 1
                if self.no_hand_f > 30:
                    self._idle()
            else:
                self.no_hand_f = 0

        elif self.state == 'flying':
            self.trail.append((self.x,self.y))
            self.fly_frames += 1
            self.vy += 0.0005          # 重力減弱，飛得更遠
            self.vx *= 0.996; self.vy *= 0.996
            self.x += self.vx; self.y += self.vy
            # 飛行拖尾粒子
            if random.random()<0.65:
                trail_col = random.choice([
                    tuple(int(c*0.9) for c in self.face_colors[0]),
                    (255,185,255),(90,20,200)])
                ps.add(self.x,self.y, random.uniform(-0.004,0.004),
                       random.uniform(-0.004,0.004),
                       random.randint(8,20), trail_col, r=6)
            # 碰壁 → 爆炸消失（不反彈）
            hit = False
            if self.x<0.04:  self.x=0.04;  hit=True
            elif self.x>0.96:self.x=0.96;  hit=True
            if self.y<0.04:  self.y=0.04;  hit=True
            elif self.y>0.96:self.y=0.96;  hit=True
            if hit:
                # 大爆炸：主色 + 各面顏色四散
                ps.burst(self.x,self.y, 50, self.face_colors[0], speed=0.035, life=65)
                for col in self.face_colors[1:]:
                    ps.burst(self.x,self.y, 12, col, speed=0.022, life=45)
                self._idle()
            # 計時消失（不會無限彈）
            if self.fly_frames > FLY_TIMEOUT_FRAMES:
                ps.burst(self.x,self.y,30,self.face_colors[0],speed=0.025,life=50)
                self._idle()

    # ── 繪製 ─────────────────────────────────────────────────────────────────

    def draw(self, frame, palm_x, palm_y):
        if self.state=='idle' and self.progress==0.0: return
        h,w = frame.shape[:2]
        cx,cy = int(self.x*w), int(self.y*h)
        size  = int(min(w,h)*0.052*self.progress)
        if size<3: return

        R    = _rot(self.ax, self.ay, self.az)
        v3d  = _CUBE_V @ R.T
        v2d  = _proj(v3d, cx,cy, size*0.5)

        # 主色（BGR）
        bc = self.face_colors[0]
        bc_bright = tuple(min(255, int(c*1.4)) for c in bc)
        charge_ratio = self.charge / self.charge_max if self.charge_max else 0

        # 0. 充能光環（比1蓄力中）
        if self.state == 'held' and charge_ratio > 0:
            ring_r = int(size * (1.5 + charge_ratio * 2.5))
            # 搏動：充能越滿跳動越快
            pulse_freq = 3 + charge_ratio * 8
            ring_alpha = charge_ratio * (0.5 + 0.5*math.sin(time.time()*pulse_freq))
            ring_col = tuple(min(255, int(c * (0.7 + charge_ratio*0.5))) for c in bc_bright)
            ring_layer = np.zeros_like(frame)
            cv2.circle(ring_layer, (cx,cy), ring_r, ring_col, max(2, int(charge_ratio*5)))
            if charge_ratio >= 1.0:
                cv2.circle(ring_layer, (cx,cy), ring_r+6, bc_bright, 2)
            frame[:] = cv2.add(frame, cv2.GaussianBlur(ring_layer,(15,15),0))

        # 1. 外層暈光（跟隨方塊顏色）
        glow_r = int(size*2.8+self.pulse*8)*int(self.progress*1)
        if glow_r>2:
            g = frame.copy()
            glow_col = tuple(int(c*0.75) for c in bc)
            cv2.circle(g,(cx,cy),glow_r,glow_col,-1)
            frame[:] = cv2.addWeighted(g,0.18*self.progress,frame,1-0.18*self.progress,0)

        # 2. 能量光束（持有時從掌心射出）
        if self.state=='held' and palm_x is not None:
            px_s,py_s = int(palm_x*w), int(palm_y*h)
            beam = np.zeros_like(frame)
            for _ in range(7):
                ox,oy = random.randint(-5,5), random.randint(-5,5)
                cv2.line(beam,(px_s,py_s),(cx+ox,cy+oy),bc,2)
            frame[:] = cv2.add(frame, cv2.GaussianBlur(beam,(9,9),0))
            cv2.line(frame,(px_s,py_s),(cx,cy),bc_bright,1)

        # 3. 飛行光軌（跟隨方塊顏色）
        if self.trail:
            tl = list(self.trail)
            for i in range(1,len(tl)):
                t = i/len(tl)
                p1=(int(tl[i-1][0]*w),int(tl[i-1][1]*h))
                p2=(int(tl[i][0]*w),  int(tl[i][1]*h))
                tc = tuple(int(c*t) for c in bc_bright)
                cv2.line(frame,p1,p2,tc,max(1,int(t*4)))

        # 4. 符文環（跟隨方塊顏色）
        if self.state in('held','flying') and self.progress>0.6:
            pu = 0.7+self.pulse*0.3
            for ring_r, n_pts, spd in [(size*2.0,8,1.0),(size*3.0,14,-0.65)]:
                ring_r = int(ring_r*pu)
                for j in range(n_pts):
                    a = self.rune_a*spd + 2*math.pi*j/n_pts
                    rx,ry = cx+int(math.cos(a)*ring_r), cy+int(math.sin(a)*ring_r)
                    br_f = self.progress*pu
                    col  = tuple(int(c*br_f*0.8) for c in bc_bright)
                    cv2.circle(frame,(rx,ry),3,col,-1)
                    if j%3==0:
                        cv2.circle(frame,(rx,ry),6,tuple(c//2 for c in col),1)

        # 5. 面（painter's algorithm，半透明）
        face_order=[]
        for fi,fidx in enumerate(_CUBE_FACES):
            vz = float(np.mean([v3d[k][2] for k in fidx]))
            v0,v1,v2=[v3d[k] for k in fidx[:3]]
            n=np.cross(v1-v0,v2-v0)
            nz=n[2]/(float(np.linalg.norm(n))+1e-6)
            face_order.append((vz,fi,fidx,nz))
        face_order.sort(key=lambda x:x[0])

        face_layer=np.zeros_like(frame)
        for _,fi,fidx,nz in face_order:
            if nz<0: continue
            pts=np.array([v2d[k] for k in fidx],np.int32)
            light=max(0.25,min(1.0,nz*0.65+0.45))
            col=tuple(int(c*light*self.progress) for c in self.face_colors[fi])
            cv2.fillPoly(face_layer,[pts],col)
        # 加法混合：只疊加方塊顏色，背景不變暗
        frame[:]=cv2.add(frame,(face_layer.astype(np.float32)*0.7).astype(np.uint8))

        # 6. 霓虹邊線（跟隨方塊顏色）
        edge_layer=np.zeros_like(frame)
        pulse_f = 0.7+self.pulse*0.3
        ec = tuple(int(c*self.progress*pulse_f*0.7) for c in bc_bright)
        eb = tuple(int(c*self.progress*pulse_f)     for c in bc_bright)
        for a,b in _CUBE_EDGES:
            cv2.line(edge_layer,v2d[a],v2d[b],ec,3)
            cv2.line(edge_layer,v2d[a],v2d[b],eb,1)
        frame[:]=cv2.add(frame,cv2.GaussianBlur(edge_layer,(13,13),0))
        frame[:]=cv2.add(frame,edge_layer)

        # 頂點亮點
        for pt in v2d:
            cv2.circle(frame,pt,3,bc_bright,-1)

# ── 相機 ──────────────────────────────────────────────────────────────────────

def open_camera():
    for idx in range(4):
        cap=cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,1080)
            cap.set(cv2.CAP_PROP_FPS,30)
            ret,_=cap.read()
            if ret:
                w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"相機 index={idx}  解析度: {w}x{h}")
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

    cap=open_camera()
    if cap is None:
        print("找不到相機。"); sys.exit(1)

    active_cubes  = {'Left':SpellCube('Left'), 'Right':SpellCube('Right')}
    flying_cubes  = []
    trackers      = {'Left':VelTracker(), 'Right':VelTracker()}
    guide         = TutorialOverlay('法師魔法 — 手勢導引', MAGE_SPELL_CARDS)
    ps      = ParticleSystem()
    magic_circle = MagicCircle()
    portals      = {'Left': Portal('Left'), 'Right': Portal('Right')}
    shields      = {'Left': MagicShield('Left'), 'Right': MagicShield('Right')}
    scores        = {'Left': 0, 'Right': 0}   # 攔截積分

    DISPLAY_W  = 1280
    fullscreen = False
    zoom       = 1.0
    prev_time  = time.time()
    frame_ts   = 0
    vignette   = None

    cv2.namedWindow('Mage Spell', cv2.WINDOW_AUTOSIZE)
    print("張開手掌 → 召喚魔法方塊  快速揮手 → 投射  F=全螢幕  Q=離開")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret,frame=cap.read()
            if not ret: break
            frame=cv2.flip(frame,1)

            # 縮放：裁中央再放大回全框
            if zoom > 1.01:
                fh0,fw0=frame.shape[:2]
                zh=int(fh0/zoom); zw=int(fw0/zoom)
                y0=(fh0-zh)//2; x0=(fw0-zw)//2
                frame=cv2.resize(frame[y0:y0+zh,x0:x0+zw],(fw0,fh0),
                                 interpolation=cv2.INTER_LINEAR)

            rgb     =cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            mp_img  =mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            frame_ts+=33
            result  =detector.detect_for_video(mp_img,frame_ts)

            # 收集手部資訊
            hands={}
            for lms,hl in zip(result.hand_landmarks,result.handedness):
                label=hl[0].category_name if hl else 'Right'
                hands[label]=lms

            # 繪製手部骨架（低調紫色）
            for lms in hands.values():
                draw_hand(frame,lms)

            # 更新手部綁定的方塊
            for label in list(active_cubes.keys()):
                cube = active_cubes[label]
                if label in hands:
                    lms      = hands[label]
                    px,py    = palm_center(lms)
                    tip_x    = lms[8].x; tip_y = lms[8].y   # 食指尖
                    gesture  = detect_gesture(lms)
                    # 速度追蹤一律用掌心（指尖位移比掌心大，容易誤觸拋出）
                    trackers[label].push(px, py)
                    spd = trackers[label].speed()
                    vel = trackers[label].vel()
                    cube.update(px,py,tip_x,tip_y,True,gesture,spd,vel,ps,
                                handedness=label,lms=lms)
                    cube.draw(frame,px,py)
                    # 護盾：持方塊時不啟動，避免衝突
                    cube_busy = cube.state in ('conjuring', 'held')
                    shields[label].update(lms if not cube_busy else None, gesture)
                    # 傳送門：追蹤食指圓形軌跡
                    portals[label].push_tip(tip_x, tip_y, gesture)
                else:
                    cube.update(cube.x,cube.y,cube.x,cube.y,False,'fist',0,(0,0),ps)
                    cube.draw(frame,None,None)
                    shields[label].update(None, 'fist')
                # 方塊剛拋出 → 移交給 flying_cubes，立刻生成新的
                if cube.state=='flying':
                    flying_cubes.append(cube)
                    active_cubes[label]=SpellCube(label)

            # 更新飛行中的方塊（獨立物理，不跟手）
            still_flying=[]
            for fc in flying_cubes:
                fc.update(fc.x,fc.y,fc.x,fc.y,False,'fist',0,(0,0),ps)
                fc.draw(frame,None,None)
                if fc.state!='idle':
                    still_flying.append(fc)
            flying_cubes=still_flying

            # ── 攔截：護盾格擋 / 握拳擊碎飛行方塊 ──
            CATCH_DIST = 0.10
            surviving = []
            for fc in flying_cubes:
                intercepted = False
                scorer = None
                # 1. 護盾格擋
                for slabel, shield in shields.items():
                    if shield.check_block(fc, ps):
                        intercepted = True; scorer = slabel; break
                # 2. 握拳擊碎
                if not intercepted:
                    for hlabel, lms in hands.items():
                        hpx, hpy = palm_center(lms)
                        if (math.hypot(hpx-fc.x, hpy-fc.y) < CATCH_DIST
                                and detect_gesture(lms) == 'fist'):
                            ps.burst(fc.x,fc.y, 60, fc.face_colors[0], speed=0.04, life=55)
                            for col in fc.face_colors[1::2]:
                                ps.burst(fc.x,fc.y, 18, col, speed=0.028, life=38)
                            ps.burst(fc.x,fc.y, 25, (255,255,255), speed=0.022, life=30)
                            intercepted = True; scorer = hlabel; break
                if scorer and scorer in scores:
                    scores[scorer] += 1
                if not intercepted:
                    surviving.append(fc)
            flying_cubes = surviving

            # ── 雙手魔法陣：兩手都持有方塊時出現連線光束 ──
            held_cubes = [c for c in active_cubes.values() if c.state=='held']
            if len(held_cubes) == 2:
                fh2,fw2 = frame.shape[:2]
                c0, c1  = held_cubes
                p0 = (int(c0.x*fw2), int(c0.y*fh2))
                p1 = (int(c1.x*fw2), int(c1.y*fh2))
                beam_layer = np.zeros_like(frame)
                # 主光束
                cv2.line(beam_layer, p0, p1,
                         tuple(min(255,c+60) for c in c0.face_colors[0]), 4)
                cv2.line(beam_layer, p0, p1, c1.face_colors[0], 2)
                # 震動粒子沿光束飄移
                if random.random() < 0.6:
                    t  = random.random()
                    mx = int(p0[0]*(1-t)+p1[0]*t)
                    my = int(p0[1]*(1-t)+p1[1]*t)
                    col = c0.face_colors[0] if t < 0.5 else c1.face_colors[0]
                    ps.add(mx/fw2, my/fh2,
                           random.uniform(-0.003,0.003),
                           random.uniform(-0.003,0.003),
                           random.randint(10,20), col, r=4)
                # 中心魔法陣
                mid = ((p0[0]+p1[0])//2, (p0[1]+p1[1])//2)
                r_ring = int(math.hypot(p1[0]-p0[0],p1[1]-p0[1])*0.15)
                if r_ring > 5:
                    col_mix = tuple((a+b)//2 for a,b in
                                    zip(c0.face_colors[0],c1.face_colors[0]))
                    cv2.circle(beam_layer, mid, r_ring, col_mix, 2)
                    cv2.circle(beam_layer, mid, r_ring+5,
                               tuple(c//2 for c in col_mix), 1)
                frame[:] = cv2.add(frame, cv2.GaussianBlur(beam_layer,(11,11),0))
                frame[:] = cv2.add(frame, beam_layer)

            # ── 奇異博士系統：魔法陣、傳送門、護盾 ──
            magic_circle.update(hands)
            magic_circle.draw(frame)
            for portal in portals.values():
                portal.update(ps)
                portal.draw(frame)
            for shield in shields.values():
                shield.draw(frame)

            # 粒子（加法混合）
            ps.update()
            fh,fw=frame.shape[:2]
            frame[:]=cv2.add(frame,ps.render_additive(fw,fh))

            # 縮放顯示
            dh=int(fh*DISPLAY_W/fw)
            display=cv2.resize(frame,(DISPLAY_W,dh),interpolation=cv2.INTER_CUBIC)

            # 暈影（預計算）
            if vignette is None or vignette.shape[:2]!=(dh,DISPLAY_W):
                Y,X=np.ogrid[:dh,:DISPLAY_W]
                d=np.sqrt((X-DISPLAY_W/2)**2+(Y-dh/2)**2)
                vignette=np.clip(1.0-0.55*(d/d.max()),0.0,1.0)[:,:,np.newaxis].astype(np.float32)
            display=(display.astype(np.float32)*vignette).astype(np.uint8)

            # HUD
            now=time.time()
            fps=1.0/max(now-prev_time,1e-6); prev_time=now
            state_zh={'conjuring':'召喚中','held':'持有中','flying':'飛行中','idle':''}
            all_cubes=list(active_cubes.values())+flying_cubes
            state_parts=[state_zh[c.state] for c in all_cubes if c.state!='idle']
            status=' | '.join(state_parts) if state_parts else '張開手掌召喚魔法方塊'
            zoom_hint = f"  縮放：{zoom:.1f}×" if zoom>1.01 else ""
            hud=f" ✦ {status}  手：{len(hands)}  FPS：{fps:.0f}{zoom_hint} "
            display=put_cjk(display,hud,(10,10),color=(200,140,255))
            # 積分牌（左右兩側）
            dh2,dw2=display.shape[:2]
            sc_l, sc_r = scores['Left'], scores['Right']
            display=put_cjk(display,f'左手  {sc_l}',(18, dh2-52),
                            color=(120,220,255),font=_FONT_BIG)
            display=put_cjk(display,f'{sc_r}  右手',(dw2-130, dh2-52),
                            color=(255,180,120),font=_FONT_BIG)

            # 手勢導引覆蓋層
            guide.tick()
            display=guide.draw(display)

            cv2.imshow('Mage Spell',display)
            key=cv2.waitKey(1)&0xFF
            if key in(ord('q'),27): break
            elif key==ord('h'): guide.toggle()
            elif key==ord('f'):
                fullscreen=not fullscreen
                cv2.setWindowProperty('Mage Spell',cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif key==ord('z'): zoom=min(round(zoom+0.1,1),3.0); vignette=None
            elif key==ord('x'): zoom=max(round(zoom-0.1,1),1.0); vignette=None
            elif key==ord('r'): scores['Left']=0; scores['Right']=0
            if cv2.getWindowProperty('Mage Spell',cv2.WND_PROP_VISIBLE)<1: break

    cap.release()
    cv2.destroyAllWindows()

if __name__=='__main__':
    main()

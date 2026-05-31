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
                base_mult = 18 if gesture == 'point' else 14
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

    DISPLAY_W  = 1280
    fullscreen = False
    prev_time  = time.time()
    frame_ts   = 0
    vignette   = None   # 預計算暈影遮罩

    cv2.namedWindow('Mage Spell', cv2.WINDOW_AUTOSIZE)
    print("張開手掌 → 召喚魔法方塊  快速揮手 → 投射  F=全螢幕  Q=離開")

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret,frame=cap.read()
            if not ret: break
            frame=cv2.flip(frame,1)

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
                    # 速度追蹤：比1用指尖速度，其他用掌心
                    if gesture == 'point':
                        trackers[label].push(tip_x, tip_y)
                    else:
                        trackers[label].push(px, py)
                    spd = trackers[label].speed()
                    vel = trackers[label].vel()
                    cube.update(px,py,tip_x,tip_y,True,gesture,spd,vel,ps,
                                handedness=label,lms=lms)
                    cube.draw(frame,px,py)
                else:
                    cube.update(cube.x,cube.y,cube.x,cube.y,False,'fist',0,(0,0),ps)
                    cube.draw(frame,None,None)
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

            # ── 攔截：握拳靠近飛行方塊 → 擊碎消滅 ──
            CATCH_DIST = 0.10   # 掌心距離門檻（歸一化座標）
            surviving=[]
            for fc in flying_cubes:
                caught=False
                for lms in hands.values():
                    hpx,hpy = palm_center(lms)
                    if (math.hypot(hpx-fc.x, hpy-fc.y) < CATCH_DIST
                            and detect_gesture(lms)=='fist'):
                        # 爆炸粒子 + 額外白光
                        ps.burst(fc.x,fc.y, 60, fc.face_colors[0],
                                 speed=0.04, life=55)
                        for col in fc.face_colors[1::2]:
                            ps.burst(fc.x,fc.y, 18, col, speed=0.028, life=38)
                        ps.burst(fc.x,fc.y, 25, (255,255,255),
                                 speed=0.022, life=30)
                        caught=True
                        break
                if not caught:
                    surviving.append(fc)
            flying_cubes=surviving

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
            hud=f" ✦ {status}  手：{len(hands)}  FPS：{fps:.0f} "
            display=put_cjk(display,hud,(10,10),color=(200,140,255))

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
            if cv2.getWindowProperty('Mage Spell',cv2.WND_PROP_VISIBLE)<1: break

    cap.release()
    cv2.destroyAllWindows()

if __name__=='__main__':
    main()

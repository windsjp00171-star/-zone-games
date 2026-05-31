"""
tutorial.py — 遊戲手勢導引覆蓋層

用法：
    from tutorial import TutorialOverlay
    guide = TutorialOverlay(TITLE, CARDS)

    # 每幀：
    guide.tick()
    frame = guide.draw(frame)

    # 按鍵：
    if key == ord('h'): guide.toggle()
"""

import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ── 字型 ──────────────────────────────────────────────────────────────────────

def _load_font(size):
    for path in [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msjh.ttc",
    ]:
        import os
        if os.path.exists(path):
            try: return ImageFont.truetype(path, size)
            except: pass
    return ImageFont.load_default()

_F_TITLE = _load_font(34)
_F_CARD  = _load_font(22)
_F_SUB   = _load_font(17)
_F_HINT  = _load_font(15)

def _put(frame, text, pos, color=(255,255,255), font=None):
    if font is None: font = _F_SUB
    img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    draw.text(pos, text, font=font, fill=(color[2],color[1],color[0]))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def _text_size(text, font):
    bb = font.getbbox(text)
    return bb[2]-bb[0], bb[3]-bb[1]

# ── 手勢圖示繪製 ──────────────────────────────────────────────────────────────

# ext = [thumb, index, middle, ring, pinky]
_GESTURES = {
    'open':      [True,  True,  True,  True,  True ],
    'fist':      [False, False, False, False, False],
    'point':     [False, True,  False, False, False],
    'peace':     [False, True,  True,  False, False],
    'palm_push': [True,  True,  True,  True,  True ],
    'two_hands': [True,  True,  True,  True,  True ],
    'wave':      [True,  True,  True,  True,  True ],
}

# 每根手指的方向角（0=正上方，順時針）
_FINGER_ANGLES = [-55, -25, 0, 25, 50]
_FINGER_LEN    = [0.50, 0.72, 0.80, 0.72, 0.58]

def _draw_hand(canvas, cx, cy, size, color, gesture='open', flip=False):
    ext   = _GESTURES.get(gesture, _GESTURES['open'])
    pr    = int(size * 0.30)
    lw    = max(3, int(size * 0.13))
    tip_r = max(2, int(size * 0.09))

    # 掌心
    cv2.ellipse(canvas, (cx, cy+pr//3), (pr, int(pr*1.1)), 0, 0, 360, color, -1)

    for i, (ang_deg, lf, is_ext) in enumerate(zip(_FINGER_ANGLES, _FINGER_LEN, ext)):
        a = math.radians(ang_deg - 90) * (-1 if flip else 1)
        base_x = cx + int(math.cos(a) * pr * 0.6)
        base_y = cy + int(math.sin(a) * pr * 0.6) - pr//3
        if is_ext:
            tip_x = cx + int(math.cos(a) * size * lf)
            tip_y = cy + int(math.sin(a) * size * lf) - pr//3
            cv2.line(canvas, (base_x, base_y), (tip_x, tip_y), color, lw)
            cv2.circle(canvas, (tip_x, tip_y), tip_r, color, -1)
        else:
            fold_x = base_x + int(math.cos(a) * size * lf * 0.25)
            fold_y = base_y + int(math.sin(a) * size * lf * 0.25)
            cv2.line(canvas, (base_x, base_y), (fold_x, fold_y), color, lw-1)

def _draw_two_hands(canvas, cx, cy, size, color):
    _draw_hand(canvas, cx - size//2, cy, size, color, 'open', flip=False)
    _draw_hand(canvas, cx + size//2, cy, size, color, 'open', flip=True)

def _draw_peace_hold(canvas, cx, cy, size, color, t):
    """剪刀手 + 進度環"""
    _draw_hand(canvas, cx, cy, size, color, 'peace')
    # 外圈進度環
    prog = (math.sin(t)*0.5+0.5)
    cv2.ellipse(canvas, (cx, cy), (size, size), -90,
                0, int(360*prog), (255,200,100), 3)

ICON_FNS = {
    'open':      lambda c,x,y,s,col,t: _draw_hand(c,x,y,s,col,'open'),
    'fist':      lambda c,x,y,s,col,t: _draw_hand(c,x,y,s,col,'fist'),
    'point':     lambda c,x,y,s,col,t: _draw_hand(c,x,y,s,col,'point'),
    'peace':     lambda c,x,y,s,col,t: _draw_peace_hold(c,x,y,s,col,t),
    'two_hands': lambda c,x,y,s,col,t: _draw_two_hands(c,x,y,s,col),
    'wave':      lambda c,x,y,s,col,t: _draw_hand(c,x,y+int(math.sin(t*3)*6),s,col,'open'),
}

# ── 卡片 dataclass ────────────────────────────────────────────────────────────

class Card:
    """
    icon:    gesture key (see ICON_FNS)
    gesture: 手勢名稱（繁體中文）
    effect:  效果描述
    color:   BGR
    """
    def __init__(self, icon, gesture, effect, color=(100,200,255)):
        self.icon    = icon
        self.gesture = gesture
        self.effect  = effect
        self.color   = color

# ── 預設手勢卡片 ─────────────────────────────────────────────────────────────

MORPH_BALL_CARDS = [
    Card('fist',      '握拳靠近球',        '→ 抓住球，移動可拋出',       (80,180,255)),
    Card('open',      '張開拳頭',          '→ 放開球（帶速度飛出）',     (80,220,150)),
    Card('open',      '手掌快速靠近',      '→ 推動球體',                (80,180,255)),
    Card('point',     '食指指向球',        '→ 磁力吸引，球緩緩飄向你',   (100,220,255)),
    Card('two_hands', '雙手同時靠近黏土',  '→ 兩手一起揉捏變形',        (60,120,220)),
    Card('peace',     '✌ 剪刀手持續 1 秒', '→ 切換球體 / 黏土模式',     (200,120,255)),
]

MAGE_SPELL_CARDS = [
    Card('open',      '手掌張開、掌心朝上',        '→ 掌心召喚旋轉魔法方塊',        (200, 80,255)),
    Card('point',     '比 1（食指豎起）',       '→ 指尖直接生成方塊、劇烈旋轉', (150, 50,220)),
    Card('point',     '比 1 靜止蓄力',          '→ 充能光環，拋出最多 2.8× 威力',(220,160, 50)),
    Card('wave',      '快速揮手',               '→ 拋出方塊',                   (255,120,200)),
    Card('two_hands', '雙手同時持有方塊',        '→ 兩手之間出現魔法連線光束',    (180,100,255)),
    Card('fist',      '方塊碰牆',               '→ 彩色爆炸消失',               (80, 80,220)),
    Card('two_hands', '雙手同時張開',           '→ 兩手之間旋轉金色魔法陣',      (20, 200, 255)),
    Card('point',     '食指在空中畫圈',          '→ 召喚橙色傳送門光圈',          (50, 140, 255)),
    Card('open',      '張手掌心朝外推出',         '→ 生成六角魔法護盾，擋住方塊',  (255, 200, 80)),
]

# ── 覆蓋層主類別 ──────────────────────────────────────────────────────────────

AUTO_HIDE_FRAMES = 270   # 9 秒後自動隱藏

class TutorialOverlay:
    def __init__(self, title: str, cards: list[Card]):
        self.title   = title
        self.cards   = cards
        self.visible = True
        self._timer  = AUTO_HIDE_FRAMES
        self._anim   = 0.0

    def tick(self):
        self._anim += 0.04
        if self.visible and self._timer > 0:
            self._timer -= 1
            if self._timer == 0:
                self.visible = False

    def toggle(self):
        self.visible = not self.visible
        if self.visible:
            self._timer = AUTO_HIDE_FRAMES

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.visible:
            return frame

        h, w = frame.shape[:2]
        COLS       = 2
        CARD_W     = w // COLS - 40
        CARD_H     = 115
        PAD        = 20
        HEADER_H   = 70
        rows       = math.ceil(len(self.cards) / COLS)
        panel_h    = HEADER_H + rows * (CARD_H + PAD) + PAD + 38

        # 面板背景
        panel_y = h // 2 - panel_h // 2
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (w, h), (5, 8, 20), -1)
        frame = cv2.addWeighted(ov, 0.72, frame, 0.28, 0)

        # 面板框
        px, py = PAD * 2, panel_y
        pw = w - PAD * 4
        cv2.rectangle(frame, (px, py), (px+pw, py+panel_h), (40,30,60), -1)
        cv2.rectangle(frame, (px, py), (px+pw, py+panel_h), (130,80,200), 2)

        # 標題
        frame = _put(frame, self.title,
                     (px + pw//2 - _text_size(self.title,_F_TITLE)[0]//2, py+12),
                     (220,180,255), _F_TITLE)

        # 計時條
        if self._timer > 0:
            bar_w = int(pw * self._timer / AUTO_HIDE_FRAMES)
            cv2.rectangle(frame, (px, py+panel_h-6), (px+bar_w, py+panel_h-2),
                          (130,80,200), -1)

        # 卡片
        for idx, card in enumerate(self.cards):
            col = idx % COLS
            row = idx // COLS
            cx = px + PAD + col * (CARD_W + PAD * 2)
            cy = py + HEADER_H + row * (CARD_H + PAD)

            # 卡片底色
            ov2 = frame.copy()
            cv2.rectangle(ov2, (cx, cy), (cx+CARD_W, cy+CARD_H), card.color, -1)
            frame = cv2.addWeighted(ov2, 0.18, frame, 0.82, 0)
            cv2.rectangle(frame, (cx, cy), (cx+CARD_W, cy+CARD_H), card.color, 1)

            # 手勢圖示
            icon_cx = cx + 58
            icon_cy = cy + CARD_H // 2
            icon_sz = 32
            icon_fn = ICON_FNS.get(card.icon, ICON_FNS['open'])
            icon_fn(frame, icon_cx, icon_cy, icon_sz, card.color, self._anim)

            # 文字
            tx = cx + 125
            frame = _put(frame, card.gesture,
                         (tx, cy + 18), card.color, _F_CARD)
            frame = _put(frame, card.effect,
                         (tx, cy + 52), (210,210,220), _F_SUB)

        # 底部提示
        hint = " H = 顯示 / 隱藏導引    SPACE / ✌ = 切換模式    Q = 離開 "
        hw, hh = _text_size(hint, _F_HINT)
        frame = _put(frame, hint,
                     (w//2 - hw//2, py + panel_h + 8),
                     (140,120,170), _F_HINT)

        return frame

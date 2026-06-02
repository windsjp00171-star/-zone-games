"""
launcher.py — 區域遊戲選單

  移動手掌停在選項上 1 秒 → 進入遊戲
  Q / ESC → 離開
"""

import sys, os, math, time, subprocess, urllib.request
import cv2
import numpy as np
import mediapipe as mp
import mediapipe.tasks as mp_tasks
from PIL import Image, ImageDraw, ImageFont

# ── 模型 ──────────────────────────────────────────────────────────────────────

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_model():
    if os.path.exists(MODEL_PATH): return
    print("下載 Hand Landmarker 模型（約 9MB）...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("下載完成")

# ── 字型 ──────────────────────────────────────────────────────────────────────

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

_FONT_TITLE = _load_font(54)
_FONT_CARD  = _load_font(36)
_FONT_SUB   = _load_font(20)

def put_cjk(frame, text, pos, color=(255,255,255), font=None):
    if font is None: font = _FONT_SUB
    img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

# ── 遊戲清單 ──────────────────────────────────────────────────────────────────

GAMES = [
    {
        'title': '球體 / 黏土',
        'desc':  '握拳抓球・揉捏變形',
        'script': 'morph_ball.py',
        'color': (60, 160, 255),    # BGR 橘
        'icon_fn': '_draw_ball',
    },
    {
        'title': '法師魔法',
        'desc':  '張手召喚・揮手投射',
        'script': 'mage_spell.py',
        'color': (200, 60, 220),    # BGR 紫
        'icon_fn': '_draw_cube',
    },
]

# ── 選單繪製 ──────────────────────────────────────────────────────────────────

def _draw_ball(canvas, cx, cy, r, color, t):
    cv2.circle(canvas, (cx,cy), r, color, -1)
    hi = tuple(min(255,c+80) for c in color)
    cv2.circle(canvas, (cx-r//4, cy-r//4), r//3, hi, -1)

def _draw_cube(canvas, cx, cy, r, color, t):
    s = r * 0.7
    ang = t * 1.5
    verts2d = []
    for dx,dy,dz in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                     (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]:
        rx = dx*math.cos(ang) - dz*math.sin(ang)
        rz = dx*math.sin(ang) + dz*math.cos(ang)
        f  = 3.5/(rz+4.5)
        verts2d.append((int(cx+rx*f*s), int(cy+dy*f*s)))
    edges=[(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
           (0,4),(1,5),(2,6),(3,7)]
    for a,b in edges:
        cv2.line(canvas, verts2d[a], verts2d[b], color, 2)

_ICON_FNS = {'_draw_ball': _draw_ball, '_draw_cube': _draw_cube}

HOLD_SECS   = 1.0   # 停住多少秒觸發
DISPLAY_W   = 1280
CARD_H      = 320
CARD_W      = 380
CARD_GAP    = 60

_PALM_IDS = [0,5,9,13,17]
def palm_center(lms):
    return (sum(lms[i].x for i in _PALM_IDS)/5,
            sum(lms[i].y for i in _PALM_IDS)/5)

def open_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ret, _ = cap.read()
            if ret: return cap
            cap.release()
    return None

# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    ensure_model()
    vision  = mp_tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    while True:   # ← 外層：遊戲結束後自動回選單
        cap = open_camera()
        if cap is None:
            print("找不到相機"); sys.exit(1)

        frame_ts      = 0
        hover_idx     = -1
        hover_t       = 0.0
        anim_t        = 0.0
        script_to_run = None

        cv2.namedWindow('Zone Games', cv2.WINDOW_AUTOSIZE)

        with vision.HandLandmarker.create_from_options(options) as detector:
          while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_ts += 33
            result = detector.detect_for_video(mp_img, frame_ts)

            anim_t += 0.04
            dh = int(fh * DISPLAY_W / fw)
            canvas = cv2.resize(frame, (DISPLAY_W, dh), interpolation=cv2.INTER_CUBIC)

            # 半透明暗底
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0,0), (DISPLAY_W, dh), (8,8,20), -1)
            canvas[:] = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)

            # 標題
            canvas = put_cjk(canvas, '✦  區域互動體感遊戲  ✦',
                             (DISPLAY_W//2 - 260, 36), (180,140,255), _FONT_TITLE)
            canvas = put_cjk(canvas, '手掌停在選項上 1 秒即可進入',
                             (DISPLAY_W//2 - 170, 108), (130,110,180), _FONT_SUB)

            # 卡片佈局
            n = len(GAMES)
            total_w = n * CARD_W + (n-1) * CARD_GAP
            x0 = (DISPLAY_W - total_w) // 2
            card_y = dh // 2 - CARD_H // 2 + 20

            card_rects = []
            for i, g in enumerate(GAMES):
                cx = x0 + i * (CARD_W + CARD_GAP)
                card_rects.append((cx, card_y, CARD_W, CARD_H))

            # 手掌座標
            palm_px, palm_py = None, None
            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                px, py = palm_center(lms)
                palm_px = int(px * DISPLAY_W)
                palm_py = int(py * dh)

            # 偵測 hover
            cur_hover = -1
            if palm_px is not None:
                for i, (cx, cy, cw, ch) in enumerate(card_rects):
                    if cx <= palm_px <= cx+cw and cy <= palm_py <= cy+ch:
                        cur_hover = i
                        break

            now = time.time()
            if cur_hover == hover_idx and cur_hover >= 0:
                hover_t += 1/30
            else:
                hover_idx = cur_hover
                hover_t   = 0.0

            # 繪製卡片
            for i, (g, (cx, cy, cw, ch)) in enumerate(zip(GAMES, card_rects)):
                color  = g['color']
                is_hov = (i == hover_idx)
                prog   = min(1.0, hover_t / HOLD_SECS) if is_hov else 0.0

                # 卡片底板
                alpha = 0.35 + prog * 0.25
                ov = canvas.copy()
                cv2.rectangle(ov, (cx, cy), (cx+cw, cy+ch), color, -1)
                canvas[:] = cv2.addWeighted(ov, alpha, canvas, 1-alpha, 0)
                border_c = tuple(min(255, c+60) for c in color) if is_hov else color
                cv2.rectangle(canvas, (cx, cy), (cx+cw, cy+ch), border_c, 2)

                # 圖示
                icon_fn = _ICON_FNS[g['icon_fn']]
                icx, icy = cx + cw//2, cy + 80
                icon_fn(canvas, icx, icy, 48, tuple(min(255,c+100) for c in color), anim_t+i*1.2)

                # 文字
                canvas = put_cjk(canvas, g['title'], (cx+20, cy+150), (240,240,255), _FONT_CARD)
                canvas = put_cjk(canvas, g['desc'],  (cx+20, cy+200), (180,170,210), _FONT_SUB)

                # 進度條
                if is_hov and prog > 0:
                    bar_y = cy + ch - 14
                    cv2.rectangle(canvas, (cx+8, bar_y), (cx+cw-8, bar_y+8), (40,40,60), -1)
                    bw = int((cw-16)*prog)
                    cv2.rectangle(canvas, (cx+8, bar_y), (cx+8+bw, bar_y+8), border_c, -1)

            # 手掌游標
            if palm_px is not None:
                cv2.circle(canvas, (palm_px, palm_py), 18, (255,255,255), 2)
                cv2.circle(canvas, (palm_px, palm_py),  4, (255,255,255), -1)

            cv2.imshow('Zone Games', canvas)

            # 觸發啟動
            if hover_idx >= 0 and hover_t >= HOLD_SECS:
                script_to_run = GAMES[hover_idx]['script']
                cap.release()
                cv2.destroyAllWindows()
                break   # 跳出內層，去執行遊戲

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                cap.release(); cv2.destroyAllWindows(); return
            if key == ord('1'): hover_idx=0; hover_t=HOLD_SECS
            if key == ord('2'): hover_idx=1; hover_t=HOLD_SECS
            if cv2.getWindowProperty('Zone Games', cv2.WND_PROP_VISIBLE) < 1:
                cap.release(); cv2.destroyAllWindows(); return

        cap.release()
        cv2.destroyAllWindows()

        if script_to_run:
            print(f"啟動：{script_to_run}")
            subprocess.run([sys.executable, script_to_run])
            # 遊戲結束 → 外層 while True 繼續 → 自動回選單
        else:
            return

if __name__ == '__main__':
    main()

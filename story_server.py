"""
story_server.py — 沉浸式敘事體驗伺服器

  python story_server.py                      ← 五餅二魚（預設）
  python story_server.py --demo               ← 無相機測試
  python story_server.py --preset abraham     ← 亞伯拉罕獻以撒
  python story_server.py --preset prodigal    ← 浪子回頭
  python story_server.py --preset paul        ← 保羅遇到大光
  python story_server.py --preset walk        ← 走在海面上
  python story_server.py --preset wedding     ← 婚禮模式

  任何 preset 都可加 --demo

瀏覽器：
  大螢幕  →  http://localhost:8768/story.html
  主持人  →  http://localhost:8768/story_host.html
"""

import sys, os, math, time, threading, asyncio, json, urllib.request
import pathlib, socket, http.server, socketserver
import cv2
import mediapipe as mp
import mediapipe.tasks as mp_tasks
import websockets
from websockets.server import serve as ws_serve

# PyInstaller 打包後 __file__ 不可靠，改用 exe 所在目錄
if getattr(sys, 'frozen', False):
    BASE_DIR = pathlib.Path(sys.executable).parent
else:
    BASE_DIR = pathlib.Path(__file__).parent

def get_local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('8.8.8.8', 80))
            return s.getsockname()[0]
    except:
        return 'localhost'

def _http_server():
    class _H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(BASE_DIR), **kw)
        def log_message(self, *a): pass
    with socketserver.TCPServer(('', 8768), _H) as srv:
        srv.serve_forever()

MODEL_PATH      = "pose_landmarker.task"
MODEL_URL       = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
HAND_MODEL_PATH = "hand_landmarker.task"
HAND_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_model():
    for path, url, name in [
        (MODEL_PATH,      MODEL_URL,      "Pose Landmarker（約 5MB）"),
        (HAND_MODEL_PATH, HAND_MODEL_URL, "Hand Landmarker（約 9MB）"),
    ]:
        if os.path.exists(path): continue
        print(f"下載 {name}...")
        urllib.request.urlretrieve(url, path)
        print("下載完成")

ZONES = {
    'A': (0.0, 0.0, 0.5, 0.5),
    'B': (0.5, 0.0, 1.0, 0.5),
    'C': (0.0, 0.5, 0.5, 1.0),
    'D': (0.5, 0.5, 1.0, 1.0),
}

def get_zone(x, y):
    for name, (x1, y1, x2, y2) in ZONES.items():
        if x1 <= x < x2 and y1 <= y < y2:
            return name
    return None

# ══════════════════════════════════════════════════════════════
#  故事內容 — 只改這裡即可換故事，引擎不需修改
#
#  每個場景欄位：
#    id        → 場景識別碼（英文，不重複即可）
#    chapter   → 顯示在畫面上方的標題
#    lines     → 旁白文字，一次顯示一行（陣列）
#    bg        → 無圖時的背景色（十六進位，例如 '#0d0d2b'）
#    bg_image  → 背景圖路徑或 URL（留空字串 '' 表示不用圖）
#                本機圖片放在本資料夾，填檔名即可：'scene1.jpg'
#                AI 生成圖直接貼 URL 也可以
#    effect    → 粒子特效：stars / embers / golden_ray / bread_rain / golden_bloom
#    trigger   → 自動推進條件：
#                  count_gte  偵測人數 >= value
#                  spread     人分布在 zones 個以上的區
#                  all_zones  四個區都有人
#                  auto       seconds 秒後自動推進
#                  none       只能手動推進（主持人按下一章）
# ══════════════════════════════════════════════════════════════

PRESET_FILES = {
    'church':   BASE_DIR / 'story.json',
    'wedding':  BASE_DIR / 'wedding_story.json',
    'camp':     BASE_DIR / 'camp_story.json',
    'abraham':  BASE_DIR / 'abraham_story.json',
    'prodigal': BASE_DIR / 'prodigal_story.json',
    'paul':     BASE_DIR / 'paul_story.json',
    'walk':     BASE_DIR / 'walk_story.json',
}
STORY_FILE = BASE_DIR / 'story.json'

def _resolve_story_file(preset: str | None):
    global STORY_FILE
    if preset and preset in PRESET_FILES:
        STORY_FILE = PRESET_FILES[preset]
    elif preset:
        candidate = BASE_DIR / f'{preset}_story.json'
        if candidate.exists():
            STORY_FILE = candidate

def _load_story_file():
    global STORY
    if STORY_FILE.exists():
        try:
            data = json.loads(STORY_FILE.read_text(encoding='utf-8'))
            if isinstance(data, list) and data:
                STORY = data
                print(f"已從 {STORY_FILE.name} 載入故事（{len(STORY)} 個場景）")
        except Exception as e:
            print(f"{STORY_FILE.name} 讀取失敗，使用預設：{e}")

def _save_story_file():
    STORY_FILE.write_text(
        json.dumps(STORY, ensure_ascii=False, indent=2),
        encoding='utf-8')

STORY = [
    {
        'id':       'gather',
        'chapter':  '第一章  ·  聚集',
        'lines':    ['曠野的夕陽正緩緩落下……', '人群從四面八方湧來，', '跟隨那位說話有權柄的人。'],
        'bg':       '#0d0d2b',
        'bg_image': '',          # 填圖片路徑，例如 'scene1.jpg' 或 AI 生成圖的 URL
        'effect':   'stars',
        'trigger':  {'kind': 'count_gte', 'value': 1},
    },
    {
        'id':      'hunger',
        'chapter': '第二章  ·  飢餓',
        'lines':   ['五千人聚集在曠野，', '天色漸晚，眾人腹中飢餓。', '「我們只有五個餅、兩條魚……」'],
        'bg':      '#1c0e06',
        'effect':  'embers',
        'trigger': {'kind': 'auto', 'seconds': 9},
    },
    {
        'id':      'offer',
        'chapter': '第三章  ·  獻上',
        'lines':   ['一個孩子默默走出人群，', '將手中所有的，輕輕放下——', '「在祢手中，再少也夠了。」'],
        'bg':      '#0a1500',
        'effect':  'golden_ray',
        'trigger': {'kind': 'auto', 'seconds': 11},
        'targets': [{'x': 0.5, 'y': 0.65, 'r': 0.072, 'label': '獻上', 'action': 'next'}],
    },
    {
        'id':      'miracle',
        'chapter': '第四章  ·  神蹟',
        'lines':   ['祂拿起餅，望天，祝謝，', '掰開，遞給門徒，再遞給眾人……', '餅——沒有少。魚——還在增加。'],
        'bg':      '#180f00',
        'effect':  'bread_rain',
        'trigger': {'kind': 'spread', 'zones': 2},
    },
    {
        'id':      'feast',
        'chapter': '第五章  ·  豐足',
        'lines':   ['五千人，都吃飽了。', '收拾剩下的碎屑——整整十二籃。', '你手中的「不夠」，從來都夠了。'],
        'bg':      '#1a1000',
        'effect':  'golden_bloom',
        'trigger': {'kind': 'auto', 'seconds': 9},
    },
    {
        'id':      'close',
        'chapter': '',
        'lines':   ['願這份豐盛，', '也流進你今天帶來的每一個需要。', ''],
        'bg':      '#0d0d2b',
        'effect':  'stars',
        'trigger': {'kind': 'none'},
    },
]

# ══════════════════════════════════════════════════════════════
#  故事引擎
# ══════════════════════════════════════════════════════════════

class StoryEngine:
    def __init__(self):
        self.scene_idx  = 0
        self.counts     = {z: 0 for z in ZONES}
        self.total      = 0
        self.people_pos = []
        self._auto_task = None
        self._advancing = False

    def snapshot(self):
        return {
            'scene_idx':    self.scene_idx,
            'total_scenes': len(STORY),
            'scene':        STORY[self.scene_idx],
            'all_scenes':   STORY,
            'counts':       self.counts,
            'total':        self.total,
            'people_pos':   self.people_pos,
        }

    def update_counts(self, counts: dict):
        self.counts = counts
        self.total  = sum(counts.values())

    def check_trigger(self) -> bool:
        if self._advancing:
            return False
        t    = STORY[self.scene_idx].get('trigger', {})
        kind = t.get('kind', 'none')
        if kind == 'count_gte':
            return self.total >= t.get('value', 1)
        elif kind == 'spread':
            return sum(1 for v in self.counts.values() if v > 0) >= t.get('zones', 2)
        elif kind == 'all_zones':
            return all(v > 0 for v in self.counts.values())
        return False

    async def advance(self, broadcast):
        if self._advancing:
            return
        self._advancing = True
        if self._auto_task:
            self._auto_task.cancel()
            self._auto_task = None
        if self.scene_idx < len(STORY) - 1:
            self.scene_idx += 1
            await broadcast(json.dumps(self.snapshot()))
            t = STORY[self.scene_idx].get('trigger', {})
            if t.get('kind') == 'auto':
                self._auto_task = asyncio.get_event_loop().create_task(
                    self._auto_advance(t['seconds'], broadcast))
        self._advancing = False

    async def _auto_advance(self, seconds: float, broadcast):
        await asyncio.sleep(seconds)
        await self.advance(broadcast)

    async def handle(self, data: dict, broadcast):
        global STORY
        cmd = data.get('cmd', '')
        if cmd == 'next':
            await self.advance(broadcast)
        elif cmd == 'prev':
            if self._auto_task:
                self._auto_task.cancel()
                self._auto_task = None
            if self.scene_idx > 0:
                self.scene_idx -= 1
                await broadcast(json.dumps(self.snapshot()))
                t = STORY[self.scene_idx].get('trigger', {})
                if t.get('kind') == 'auto':
                    self._auto_task = asyncio.get_event_loop().create_task(
                        self._auto_advance(t['seconds'], broadcast))
        elif cmd == 'goto':
            idx = int(data.get('idx', 0))
            if 0 <= idx < len(STORY):
                if self._auto_task:
                    self._auto_task.cancel()
                    self._auto_task = None
                self.scene_idx = idx
                await broadcast(json.dumps(self.snapshot()))
                t = STORY[self.scene_idx].get('trigger', {})
                if t.get('kind') == 'auto':
                    self._auto_task = asyncio.get_event_loop().create_task(
                        self._auto_advance(t['seconds'], broadcast))
        elif cmd == 'set_story':
            scenes = data.get('scenes')
            if isinstance(scenes, list) and scenes:
                STORY = scenes
                _save_story_file()
                self.scene_idx  = 0
                self._advancing = False
                if self._auto_task:
                    self._auto_task.cancel()
                    self._auto_task = None
                await broadcast(json.dumps(self.snapshot()))
        elif cmd == 'reset':
            if self._auto_task:
                self._auto_task.cancel()
                self._auto_task = None
            self.scene_idx  = 0
            self._advancing = False
            await broadcast(json.dumps(self.snapshot()))


story    = StoryEngine()
_clients         = set()
_cursor_clients  = set()
_loop            = None

async def broadcast(message: str):
    dead = set()
    for ws in list(_clients):
        try:    await ws.send(message)
        except: dead.add(ws)
    _clients.difference_update(dead)

async def broadcast_cursors(message: str):
    dead = set()
    for ws in list(_cursor_clients):
        try:    await ws.send(message)
        except: dead.add(ws)
    _cursor_clients.difference_update(dead)

def open_camera():
    _dshow = getattr(cv2, 'CAP_DSHOW', None)
    apis = [a for a in [_dshow, cv2.CAP_ANY] if a is not None]
    for i in range(4):
        for api in apis:
            cap = cv2.VideoCapture(i, api)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ret, _ = cap.read()
            if ret:
                label = 'DSHOW' if api == _dshow else 'default'
                print(f"相機 index={i} 開啟成功 ({label})")
                return cap
            cap.release()
    return None

_last_trigger_t  = 0.0
_last_broadcast_t = 0.0

# ── Demo 模式：模擬真實觀眾行為 ───────────────────────────────
# 場景：一群人陸續入場 → 分散各區 → 聚集 → 有人舉手
_DEMO_ANCHORS = [
    (0.20, 0.35), (0.40, 0.28), (0.30, 0.60), (0.15, 0.55),
    (0.72, 0.32), (0.85, 0.25), (0.78, 0.62), (0.90, 0.58),
    (0.50, 0.42), (0.50, 0.72), (0.62, 0.50), (0.38, 0.50),
]
_DEMO_WANDER = [
    (0.06*math.sin(i*1.7+j), 0.05*math.cos(i*2.3+j))
    for i, (ax, ay) in enumerate(_DEMO_ANCHORS)
    for j in (i,)
]

def _demo_people(t: float) -> list[tuple[float,float]]:
    """隨時間模擬觀眾陸續入場並在各區移動。"""
    # 前 30 秒人陸續進場（每 3 秒多一個人，最多 12 人）
    n = min(12, int(t / 3) + 1)
    people = []
    for i in range(n):
        ax, ay = _DEMO_ANCHORS[i]
        wx = 0.07 * math.sin(t * 0.4 + i * 1.7)
        wy = 0.05 * math.cos(t * 0.5 + i * 2.3)
        people.append((ax + wx, ay + wy))
    return people

def detection_thread(demo: bool):
    global _last_trigger_t, _last_broadcast_t
    vision = mp_tasks.vision

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=10,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=4,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ) if os.path.exists(HAND_MODEL_PATH) else None

    cap = None
    if not demo:
        cap = open_camera()
        if cap is None:
            print("找不到相機，改用 demo 模式")
            demo = True

    frame_ts = 0
    t_demo   = 0.0

    def _run(pose_det, hand_det):
        nonlocal frame_ts, t_demo
        _last_cursor_t = 0.0
        while True:
            counts  = {z: 0 for z in ZONES}
            cursors = []

            if demo:
                t_demo += 0.033
                for fx, fy in _demo_people(t_demo):
                    z = get_zone(max(0.0, min(0.999, fx)),
                                 max(0.0, min(0.999, fy)))
                    if z: counts[z] += 1
                time.sleep(0.033)
            else:
                ret, frame = cap.read()
                if not ret: break
                frame  = cv2.flip(frame, 1)
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frame_ts += 33

                people_pos = []
                pose_result = pose_det.detect_for_video(mp_img, frame_ts)
                for pose_lms in pose_result.pose_landmarks:
                    lhip = pose_lms[23]; rhip = pose_lms[24]
                    hx   = (lhip.x + rhip.x) / 2
                    hy   = (lhip.y + rhip.y) / 2
                    z    = get_zone(hx, hy)
                    if z: counts[z] += 1
                    people_pos.append({'x': round(hx, 3), 'y': round(hy, 3)})
                story.people_pos = people_pos

                if hand_det:
                    hand_result = hand_det.detect_for_video(mp_img, frame_ts)
                    for i, (lms, handedness) in enumerate(
                            zip(hand_result.hand_landmarks, hand_result.handedness)):
                        tip = lms[8]
                        cursors.append({
                            'id':   i,
                            'x':    round(tip.x, 4),
                            'y':    round(tip.y, 4),
                            'hand': handedness[0].category_name,
                        })

                # ── 預覽視窗 ──────────────────────────────────────
                try:
                    h, w = frame.shape[:2]
                    prev = frame.copy()
                    zone_clr = {'A':(50,150,255),'B':(50,255,100),
                                'C':(255,200,50),'D':(200,50,255)}
                    for zn, (x1,y1,x2,y2) in ZONES.items():
                        p1 = (int(x1*w), int(y1*h))
                        p2 = (int(x2*w), int(y2*h))
                        cv2.rectangle(prev, p1, p2, zone_clr[zn], 2)
                        cv2.putText(prev, f'{zn}:{counts[zn]}',
                                    (p1[0]+8, p1[1]+28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, zone_clr[zn], 2)
                    for pose_lms in pose_result.pose_landmarks:
                        lhip = pose_lms[23]; rhip = pose_lms[24]
                        hx = (lhip.x + rhip.x) / 2
                        hy = (lhip.y + rhip.y) / 2
                        cx, cy = int(hx*w), int(hy*h)
                        cv2.circle(prev, (cx,cy), 12, (255,255,255), -1)
                        cv2.circle(prev, (cx,cy),  8, (0,200,255),   -1)
                    for c in cursors:
                        px, py = int(c['x']*w), int(c['y']*h)
                        clr = (100,255,100) if c['hand']=='Right' else (100,100,255)
                        cv2.circle(prev, (px,py), 14, clr, 3)
                        cv2.circle(prev, (px,py),  5, clr, -1)
                    total = sum(counts.values())
                    cv2.putText(prev, f'People: {total}',
                                (10, h-14), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (200,200,200), 1)
                    cv2.imshow('StoryEngine Preview', prev)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                except Exception:
                    pass

            story.update_counts(counts)

            now = time.time()
            if story.check_trigger() and now - _last_trigger_t > 5.0:
                _last_trigger_t = now
                if _loop:
                    asyncio.run_coroutine_threadsafe(story.advance(broadcast), _loop)

            if _loop and _clients and now - _last_broadcast_t > 0.2:
                _last_broadcast_t = now
                snap = story.snapshot()
                snap['demo'] = demo
                asyncio.run_coroutine_threadsafe(broadcast(json.dumps(snap)), _loop)

            if _loop and cursors and now - _last_cursor_t > 0.033:
                _last_cursor_t = now
                asyncio.run_coroutine_threadsafe(
                    broadcast_cursors(json.dumps({'cursors': cursors})), _loop)

        if cap: cap.release()
        try: cv2.destroyAllWindows()
        except Exception: pass

    with vision.PoseLandmarker.create_from_options(pose_opts) as pd:
        if hand_opts:
            with vision.HandLandmarker.create_from_options(hand_opts) as hd:
                _run(pd, hd)
        else:
            _run(pd, None)

async def cursor_ws_handler(websocket):
    _cursor_clients.add(websocket)
    try:
        async for _ in websocket:
            pass
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        _cursor_clients.discard(websocket)

async def ws_handler(websocket):
    _clients.add(websocket)
    print(f"故事用戶端連接  (共 {len(_clients)} 個)")
    await websocket.send(json.dumps(story.snapshot()))
    try:
        async for raw in websocket:
            try:
                data = json.loads(raw)
                await story.handle(data, broadcast)
            except Exception as e:
                print(f"指令錯誤：{e}")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        _clients.discard(websocket)
        print(f"故事用戶端斷線  (剩 {len(_clients)} 個)")

async def main_async(demo: bool):
    _load_story_file()
    global _loop
    _loop = asyncio.get_event_loop()
    threading.Thread(target=detection_thread, args=(demo,), daemon=True).start()
    threading.Thread(target=_http_server, daemon=True).start()

    ip = get_local_ip()
    print("─" * 60)
    print(f"  教會主題    →  http://{ip}:8768/story.html?theme=church")
    print(f"  婚禮主題    →  http://{ip}:8768/story.html?theme=wedding")
    print(f"  營隊主題    →  http://{ip}:8768/story.html?theme=camp")
    print(f"  主持人      →  http://{ip}:8768/story_host.html")
    print("  Ctrl+C 停止")
    print("─" * 60)

    async with ws_serve(ws_handler, "0.0.0.0", 8767):
        async with ws_serve(cursor_ws_handler, "0.0.0.0", 8769):
            await asyncio.Future()

def _get_arg(flag: str) -> str | None:
    for i, a in enumerate(sys.argv[1:], 1):
        if a == flag and i < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(flag + '='):
            return a.split('=', 1)[1]
    return None

def main():
    demo   = '--demo' in sys.argv
    preset = _get_arg('--preset')
    _resolve_story_file(preset)
    ensure_model()
    _LABELS = {'wedding':'婚禮模式','camp':'營隊模式','church':'教會模式'}
    label = _LABELS.get(preset, preset) if preset else ("DEMO 模式" if demo else "相機模式")
    print(f"故事引擎 — {label}" + (f" [{STORY_FILE.name}]" if preset else ""))
    try:
        asyncio.run(main_async(demo))
    except KeyboardInterrupt:
        print("\n伺服器停止")

if __name__ == '__main__':
    main()

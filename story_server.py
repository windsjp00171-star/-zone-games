"""
story_server.py — 沉浸式敘事體驗伺服器

  python story_server.py           ← 相機模式
  python story_server.py --demo    ← 無相機測試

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

MODEL_PATH = "pose_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

def ensure_model():
    if os.path.exists(MODEL_PATH): return
    print("下載 Pose Landmarker 模型（約 5MB）...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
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
#  trigger 種類：
#    count_gte  → 偵測人數 >= value
#    spread     → 人分布在 zones 個以上的區
#    all_zones  → 四個區都有人
#    auto       → seconds 秒後自動推進
#    none       → 只能手動推進
# ══════════════════════════════════════════════════════════════

STORY = [
    {
        'id':      'persecutor',
        'chapter': '第一章  ·  迫害者',
        'lines':   ['掃羅，仍然向主的門徒口吐威嚇兇殺的話，', '他走在前往大馬士革的路上，', '手持文書，要把基督徒拿回耶路撒冷。'],
        'bg':      '#1c0800',
        'effect':  'embers',
        'trigger': {'kind': 'count_gte', 'value': 1},
    },
    {
        'id':      'light',
        'chapter': '第二章  ·  大光',
        'lines':   ['忽然，從天上發出大光，', '四面照著他。', '比日頭還亮。'],
        'bg':      '#1a1400',
        'effect':  'golden_bloom',
        'trigger': {'kind': 'auto', 'seconds': 8},
    },
    {
        'id':      'fall',
        'chapter': '第三章  ·  倒地',
        'lines':   ['他就仆倒在地，', '聽見有聲音對他說：', '「掃羅！掃羅！你為什麼逼迫我？」'],
        'bg':      '#0d0d2b',
        'effect':  'stars',
        'trigger': {'kind': 'auto', 'seconds': 9},
    },
    {
        'id':      'voice',
        'chapter': '第四章  ·  問聲',
        'lines':   ['「主啊，祢是誰？」', '「我就是你所逼迫的耶穌。', '起來，進城去，你所當做的事，必有人告訴你。」'],
        'bg':      '#0a0f00',
        'effect':  'golden_ray',
        'trigger': {'kind': 'spread', 'zones': 2},
    },
    {
        'id':      'sight',
        'chapter': '第五章  ·  重見',
        'lines':   ['亞拿尼亞按手在他身上，', '他眼睛上好像有鱗立刻掉下來，', '他又能看見了。'],
        'bg':      '#1a1000',
        'effect':  'golden_bloom',
        'trigger': {'kind': 'auto', 'seconds': 10},
    },
    {
        'id':      'close',
        'chapter': '',
        'lines':   ['你手中最緊握的對抗，', '有時候，正是祂呼喚你的方式。', ''],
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
        elif cmd == 'reset':
            if self._auto_task:
                self._auto_task.cancel()
                self._auto_task = None
            self.scene_idx  = 0
            self._advancing = False
            await broadcast(json.dumps(self.snapshot()))


story    = StoryEngine()
_clients = set()
_loop    = None

async def broadcast(message: str):
    dead = set()
    for ws in list(_clients):
        try:    await ws.send(message)
        except: dead.add(ws)
    _clients.difference_update(dead)

def open_camera():
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ret, _ = cap.read()
            if ret:
                print(f"相機 index={i} 開啟成功")
                return cap
            cap.release()
    return None

_last_trigger_t  = 0.0
_last_broadcast_t = 0.0

def detection_thread(demo: bool):
    global _last_trigger_t, _last_broadcast_t
    vision  = mp_tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=10,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    cap = None
    if not demo:
        cap = open_camera()
        if cap is None:
            print("找不到相機，改用 demo 模式")
            demo = True

    frame_ts = 0
    t_demo   = 0.0

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            counts = {z: 0 for z in ZONES}

            if demo:
                t_demo += 0.04
                people = [
                    (0.5 + 0.38*math.sin(t_demo),       0.5 + 0.38*math.cos(t_demo)),
                    (0.5 + 0.30*math.sin(t_demo*0.7+2), 0.5 + 0.30*math.cos(t_demo*0.7+2)),
                    (0.5 + 0.28*math.sin(t_demo*0.5+4), 0.5 + 0.28*math.cos(t_demo*0.5+4)),
                ]
                for fx, fy in people:
                    z = get_zone(fx, fy)
                    if z: counts[z] += 1
                time.sleep(0.033)
            else:
                ret, frame = cap.read()
                if not ret: break
                frame  = cv2.flip(frame, 1)
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frame_ts += 33
                result = detector.detect_for_video(mp_img, frame_ts)
                for pose_lms in result.pose_landmarks:
                    lhip = pose_lms[23]; rhip = pose_lms[24]
                    hx   = (lhip.x + rhip.x) / 2
                    hy   = (lhip.y + rhip.y) / 2
                    z    = get_zone(hx, hy)
                    if z: counts[z] += 1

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

    if cap: cap.release()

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
    global _loop
    _loop = asyncio.get_event_loop()
    threading.Thread(target=detection_thread, args=(demo,), daemon=True).start()
    threading.Thread(target=_http_server, daemon=True).start()

    ip = get_local_ip()
    print("─" * 60)
    print(f"  故事大螢幕  →  http://{ip}:8768/story.html")
    print(f"  主持人      →  http://{ip}:8768/story_host.html")
    print("  Ctrl+C 停止")
    print("─" * 60)

    async with ws_serve(ws_handler, "0.0.0.0", 8767):
        await asyncio.Future()

def main():
    demo = '--demo' in sys.argv
    ensure_model()
    print("故事引擎 — DEMO 模式" if demo else "故事引擎 — 相機模式")
    try:
        asyncio.run(main_async(demo))
    except KeyboardInterrupt:
        print("\n伺服器停止")

if __name__ == '__main__':
    main()

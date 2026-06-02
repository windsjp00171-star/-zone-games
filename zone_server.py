"""
zone_server.py — 區域體感遊戲伺服器

  python zone_server.py           ← 相機模式
  python zone_server.py --demo    ← 無相機測試

瀏覽器（同一台電腦）：
  大螢幕  →  http://localhost:8766/zone_game.html
  主持人  →  http://localhost:8766/host.html

區域網路（其他設備）：
  把 localhost 換成本機 IP，如 http://192.168.1.5:8766/zone_game.html
"""

import sys, os, math, time, threading, asyncio, json, urllib.request
import pathlib, socket, http.server, socketserver
import cv2
import mediapipe as mp
import mediapipe.tasks as mp_tasks
import numpy as np
import websockets
from websockets.server import serve as ws_serve

BASE_DIR = pathlib.Path(__file__).parent

# ── 本機 IP ───────────────────────────────────────────────────────────────────

def get_local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('8.8.8.8', 80))
            return s.getsockname()[0]
    except:
        return 'localhost'

# ── HTTP 靜態檔案伺服器（port 8766）────────────────────────────────────────────

def _http_server():
    class _H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(BASE_DIR), **kw)
        def log_message(self, *a): pass
    with socketserver.TCPServer(('', 8766), _H) as srv:
        srv.serve_forever()

# ── 模型 ──────────────────────────────────────────────────────────────────────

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

# ── 區域定義 ──────────────────────────────────────────────────────────────────

ZONES = {
    'A': (0.0, 0.0, 0.5, 0.5),
    'B': (0.5, 0.0, 1.0, 0.5),
    'C': (0.0, 0.5, 0.5, 1.0),
    'D': (0.5, 0.5, 1.0, 1.0),
}
ZONE_LABELS = {'A': '紅區', 'B': '綠區', 'C': '藍區', 'D': '黃區'}

def get_zone(x, y):
    for name, (x1, y1, x2, y2) in ZONES.items():
        if x1 <= x < x2 and y1 <= y < y2:
            return name
    return None

# ── 遊戲引擎 ──────────────────────────────────────────────────────────────────

class GameEngine:
    DEFAULT_TIME = 20   # 每題預設秒數

    def __init__(self):
        self.questions      = []
        self.q_idx          = -1
        self.state          = 'lobby'
        self.countdown      = 0
        self.counts         = {z: 0 for z in ZONES}
        self.scores         = {z: 0 for z in ZONES}
        self.round_info     = {}
        self._ticker        = None
        self._manual_counts = None   # 手動備援：不為 None 時停止相機覆蓋
        self.config         = {
            'event_title': '區域大挑戰',
            'zone_names':  {'A': '紅區', 'B': '綠區', 'C': '藍區', 'D': '黃區'},
            'mode':        '4zone',   # '4zone' | '2zone'
            'left_name':   '左側隊伍',
            'right_name':  '右側隊伍',
            'bg_image':    '',
        }

    # ── 快照（廣播給所有 client）──────────────────────────────────────────────

    def snapshot(self):
        q   = self.questions[self.q_idx] if 0 <= self.q_idx < len(self.questions) else None
        snap = {
            'state':        self.state,
            'q_idx':        self.q_idx,
            'total_q':      len(self.questions),
            'questions':    self.questions,
            'question':     q,
            'countdown':    self.countdown,
            'counts':       self.counts,
            'scores':       self.scores,
            'round_info':   self.round_info,
            'config':       self.config,
            'manual_mode':  self._manual_counts is not None,
        }
        if self.config.get('mode') == '2zone':
            snap['team_counts'] = {
                'left':  self.counts.get('A',0) + self.counts.get('C',0),
                'right': self.counts.get('B',0) + self.counts.get('D',0),
            }
            snap['team_scores'] = {
                'left':  self.scores.get('A',0) + self.scores.get('C',0),
                'right': self.scores.get('B',0) + self.scores.get('D',0),
            }
        return snap

    # ── 處理主持人指令 ────────────────────────────────────────────────────────

    async def handle(self, data: dict, broadcast):
        cmd = data.get('cmd', '')

        if cmd == 'add_q':
            self.questions.append({
                'text':    data.get('text', '（未填題目）'),
                'options': data.get('options', {'A':'','B':'','C':'','D':''}),
                'answer':  data.get('answer', 'A'),
                'time':    int(data.get('time', self.DEFAULT_TIME)),
                'image':   data.get('image', ''),
            })

        elif cmd == 'del_q':
            idx = data.get('idx', -1)
            if 0 <= idx < len(self.questions):
                self.questions.pop(idx)
                if self.q_idx >= len(self.questions):
                    self.q_idx = len(self.questions) - 1

        elif cmd == 'edit_q':
            idx = data.get('idx', -1)
            if 0 <= idx < len(self.questions):
                q = self.questions[idx]
                q['text']    = data.get('text',    q['text'])
                q['options'] = data.get('options', q['options'])
                q['answer']  = data.get('answer',  q['answer'])
                q['time']    = int(data.get('time', q['time']))
                q['image']   = data.get('image',   q.get('image', ''))

        elif cmd == 'start':
            if not self.questions:
                return
            self.q_idx  = 0
            self.scores = {z: 0 for z in ZONES}
            self.round_info = {}
            await self._show_question(broadcast)
            return

        elif cmd == 'next':
            if self._ticker: self._ticker.cancel()
            nxt = self.q_idx + 1
            if nxt < len(self.questions):
                self.q_idx = nxt
                await self._show_question(broadcast)
                return
            else:
                self.state = 'board'

        elif cmd == 'reveal':
            if self.state == 'question':
                if self._ticker: self._ticker.cancel()
                await self._do_reveal(broadcast)
                return

        elif cmd == 'board':
            if self._ticker: self._ticker.cancel()
            self.state = 'board'

        elif cmd == 'lobby':
            if self._ticker: self._ticker.cancel()
            self.state = 'lobby'

        elif cmd == 'reset':
            if self._ticker: self._ticker.cancel()
            cfg = self.config
            self.__init__()
            self.config = cfg

        elif cmd == 'set_config':
            cfg = data.get('config', {})
            for key in ('event_title', 'mode', 'left_name', 'right_name', 'bg_image'):
                if key in cfg:
                    self.config[key] = str(cfg[key])
            if 'zone_names' in cfg:
                self.config['zone_names'].update(cfg['zone_names'])

        elif cmd == 'adjust_count':
            z     = data.get('zone')
            delta = int(data.get('delta', 0))
            if z in self.counts:
                if self._manual_counts is None:
                    self._manual_counts = dict(self.counts)
                self._manual_counts[z] = max(0, self._manual_counts.get(z, 0) + delta)
                self.counts = dict(self._manual_counts)

        elif cmd == 'auto_counts':
            self._manual_counts = None

        elif cmd == 'set_time':
            self.DEFAULT_TIME = int(data.get('time', 20))

        await broadcast(json.dumps(self.snapshot()))

    # ── 內部：顯示題目 ────────────────────────────────────────────────────────

    async def _show_question(self, broadcast):
        self.state      = 'question'
        self.round_info = {}
        q = self.questions[self.q_idx]
        self.countdown  = q['time']
        await broadcast(json.dumps(self.snapshot()))
        self._ticker = asyncio.get_event_loop().create_task(
            self._tick(broadcast))

    async def _tick(self, broadcast):
        while self.countdown > 0 and self.state == 'question':
            await asyncio.sleep(1)
            self.countdown -= 1
            await broadcast(json.dumps(self.snapshot()))
        if self.state == 'question':
            await self._do_reveal(broadcast)

    # ── 內部：公布答案 ────────────────────────────────────────────────────────

    async def _do_reveal(self, broadcast):
        if self._ticker: self._ticker.cancel()
        q   = self.questions[self.q_idx]
        ans = q['answer']
        if self.config.get('mode') == '2zone':
            # 左隊 = A+C，右隊 = B+D；answer 'A'=左隊勝, 'B'=右隊勝
            left  = self.counts.get('A',0) + self.counts.get('C',0)
            right = self.counts.get('B',0) + self.counts.get('D',0)
            correct = left  if ans in ('A','C') else right
            wrong   = right if ans in ('A','C') else left
        else:
            correct = self.counts.get(ans, 0)
            wrong   = sum(v for k, v in self.counts.items() if k != ans)
        self.scores[ans] += correct
        self.round_info = {
            'answer':  ans,
            'correct': correct,
            'wrong':   wrong,
            'counts':  dict(self.counts),
        }
        self.state = 'reveal'
        await broadcast(json.dumps(self.snapshot()))

    # ── 更新人數（由偵測執行緒呼叫）─────────────────────────────────────────

    def update_counts(self, counts: dict):
        if self._manual_counts is None:
            self.counts = counts


# ── 全域狀態 ──────────────────────────────────────────────────────────────────

game     = GameEngine()
_clients = set()
_loop    = None

# ── 廣播 ──────────────────────────────────────────────────────────────────────

async def broadcast(message: str):
    dead = set()
    for ws in list(_clients):
        try:    await ws.send(message)
        except: dead.add(ws)
    _clients.difference_update(dead)

# ── 偵測執行緒 ────────────────────────────────────────────────────────────────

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

def detection_thread(demo: bool):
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

    prev_t   = time.time()
    frame_ts = 0
    t_demo   = 0.0

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            counts = {z: 0 for z in ZONES}

            if demo:
                t_demo += 0.05
                people = [
                    (0.5+0.38*math.sin(t_demo),       0.5+0.38*math.cos(t_demo)),
                    (0.5+0.30*math.sin(t_demo*0.7+2), 0.5+0.30*math.cos(t_demo*0.7+2)),
                ]
                for fx, fy in people:
                    z = get_zone(fx, fy)
                    if z: counts[z] += 1
                time.sleep(0.033)
            else:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frame_ts += 33
                result = detector.detect_for_video(mp_img, frame_ts)
                for pose_lms in result.pose_landmarks:
                    lhip = pose_lms[23]; rhip = pose_lms[24]
                    hx = (lhip.x + rhip.x) / 2
                    hy = (lhip.y + rhip.y) / 2
                    z  = get_zone(hx, hy)
                    if z: counts[z] += 1

            game.update_counts(counts)

            now = time.time()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            if _loop and _clients:
                snap = game.snapshot()
                snap['fps']  = round(fps, 1)
                snap['mode'] = 'demo' if demo else 'live'
                asyncio.run_coroutine_threadsafe(
                    broadcast(json.dumps(snap)), _loop)

    if cap: cap.release()

# ── WebSocket handler ─────────────────────────────────────────────────────────

async def ws_handler(websocket):
    _clients.add(websocket)
    print(f"用戶端連接  (共 {len(_clients)} 個)")
    # 立刻推送目前狀態
    await websocket.send(json.dumps(game.snapshot()))
    try:
        async for raw in websocket:
            try:
                data = json.loads(raw)
                await game.handle(data, broadcast)
            except Exception as e:
                print(f"指令錯誤：{e}")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        _clients.discard(websocket)
        print(f"用戶端斷線  (剩 {len(_clients)} 個)")

# ── 主程式 ────────────────────────────────────────────────────────────────────

async def main_async(demo: bool):
    global _loop
    _loop = asyncio.get_event_loop()

    threading.Thread(target=detection_thread, args=(demo,), daemon=True).start()
    threading.Thread(target=_http_server, daemon=True).start()

    ip = get_local_ip()
    print("─" * 56)
    print(f"  大螢幕  →  http://{ip}:8766/zone_game.html")
    print(f"  主持人  →  http://{ip}:8766/host.html")
    print(f"  （同 WiFi 的平板也可用上方網址）")
    print("  Ctrl+C 停止")
    print("─" * 56)

    async with ws_serve(ws_handler, "0.0.0.0", 8765):
        await asyncio.Future()

def main():
    demo = '--demo' in sys.argv
    ensure_model()
    print("DEMO 模式" if demo else "相機模式")
    try:
        asyncio.run(main_async(demo))
    except KeyboardInterrupt:
        print("\n伺服器停止")

if __name__ == '__main__':
    main()

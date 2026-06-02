"""
cursor_server.py — 手部游標追蹤伺服器

  python cursor_server.py           ← 相機模式
  python cursor_server.py --demo    ← 無相機測試

WebSocket port: 8769  （搭配 story_server.py port 8767/8768 同時執行）

廣播格式（~30fps）：
{
  "cursors": [
    {"id": 0, "x": 0.42, "y": 0.38, "hand": "Right"},
    {"id": 1, "x": 0.65, "y": 0.55, "hand": "Left"}
  ]
}
x / y 為標準化座標 0.0–1.0，原點左上，已鏡像對應螢幕
"""

import sys, os, math, time, threading, asyncio, json, urllib.request
import pathlib, socket, cv2
import mediapipe as mp
import mediapipe.tasks as mp_tasks
import websockets
from websockets.server import serve as ws_serve

if getattr(sys, 'frozen', False):
    BASE_DIR = pathlib.Path(sys.executable).parent
else:
    BASE_DIR = pathlib.Path(__file__).parent

HAND_MODEL_PATH = "hand_landmarker.task"
HAND_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_model():
    if os.path.exists(HAND_MODEL_PATH): return
    print("下載 Hand Landmarker 模型（約 9MB）...")
    urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
    print("下載完成")

# ── 全域狀態 ──────────────────────────────────────────────────
_clients  = set()
_loop     = None
_cursors  = []
_cur_lock = threading.Lock()

async def broadcast(msg: str):
    dead = set()
    for ws in list(_clients):
        try:    await ws.send(msg)
        except: dead.add(ws)
    _clients.difference_update(dead)

# ── 偵測執行緒 ────────────────────────────────────────────────
def detection_thread(demo: bool):
    global _cursors

    if demo:
        t = 0.0
        while True:
            t += 0.04
            cursors = [
                {'id': 0, 'x': round(0.5 + 0.3*math.sin(t),      3),
                          'y': round(0.5 + 0.2*math.cos(t*1.3),   3), 'hand': 'Right'},
                {'id': 1, 'x': round(0.5 + 0.25*math.sin(t+2.1), 3),
                          'y': round(0.5 + 0.18*math.cos(t*0.8),  3), 'hand': 'Left'},
            ]
            with _cur_lock:
                _cursors = cursors
            if _loop and _clients:
                asyncio.run_coroutine_threadsafe(
                    broadcast(json.dumps({'cursors': cursors})), _loop)
            time.sleep(0.033)
        return

    vision  = mp_tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=4,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = None
    for i in range(4):
        c = cv2.VideoCapture(i)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ret, _ = c.read()
            if ret:
                print(f"相機 index={i} 開啟成功")
                cap = c
                break
            c.release()

    if cap is None:
        print("找不到相機，改用 demo 模式")
        detection_thread(True)
        return

    frame_ts = 0

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_ts += 33
            result = detector.detect_for_video(mp_img, frame_ts)

            cursors = []
            for i, (lms, handedness) in enumerate(
                    zip(result.hand_landmarks, result.handedness)):
                tip = lms[8]  # index fingertip
                cursors.append({
                    'id':   i,
                    'x':    round(tip.x, 4),
                    'y':    round(tip.y, 4),
                    'hand': handedness[0].category_name,
                })

            with _cur_lock:
                _cursors = cursors

            if _loop and _clients:
                asyncio.run_coroutine_threadsafe(
                    broadcast(json.dumps({'cursors': cursors})), _loop)

    cap.release()

# ── WebSocket handler ─────────────────────────────────────────
async def ws_handler(websocket):
    _clients.add(websocket)
    with _cur_lock:
        await websocket.send(json.dumps({'cursors': list(_cursors)}))
    try:
        async for _ in websocket:
            pass
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        _clients.discard(websocket)

# ── 主程式 ────────────────────────────────────────────────────
async def main_async(demo: bool):
    global _loop
    _loop = asyncio.get_event_loop()
    threading.Thread(target=detection_thread, args=(demo,), daemon=True).start()
    print("─" * 50)
    print(f"  手部游標伺服器  ws://0.0.0.0:8769")
    print(f"  DEMO 模式" if demo else f"  相機模式")
    print(f"  搭配 story_server.py 使用")
    print("─" * 50)
    async with ws_serve(ws_handler, "0.0.0.0", 8769):
        await asyncio.Future()

def main():
    demo = '--demo' in sys.argv
    ensure_model()
    try:
        asyncio.run(main_async(demo))
    except KeyboardInterrupt:
        print("\n手部游標伺服器停止")

if __name__ == '__main__':
    main()

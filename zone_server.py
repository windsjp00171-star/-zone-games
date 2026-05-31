"""
zone_server.py — 區域偵測 WebSocket 伺服器

啟動後在 ws://localhost:8765 推送即時區域資料，
瀏覽器開啟同資料夾的 index.html 即可看到卡通介面。

  python zone_server.py           ← 相機模式（需連接相機）
  python zone_server.py --demo    ← 合成測試，無需相機

需要：pip install websockets
"""

import sys, os, math, time, threading, asyncio, json, urllib.request
import cv2
import mediapipe as mp
import mediapipe.tasks as mp_tasks
import numpy as np
import websockets
from websockets.server import serve as ws_serve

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

def get_zone(x, y):
    for name, (x1, y1, x2, y2) in ZONES.items():
        if x1 <= x < x2 and y1 <= y < y2:
            return name
    return None

# ── 全域共享狀態 ──────────────────────────────────────────────────────────────

_state   = {'counts': {z: 0 for z in ZONES}, 'fps': 0.0, 'mode': 'live'}
_clients = set()
_loop    = None            # 主 asyncio 事件迴圈（在 camera_thread 裡廣播用）

# ── 相機 / 偵測執行緒 ─────────────────────────────────────────────────────────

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

def camera_thread(demo: bool):
    global _state, _loop

    vision  = mp_tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=5,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = None
    if not demo:
        cap = open_camera()
        if cap is None:
            print("找不到相機，改用 demo 模式")
            demo = True

    prev_time = time.time()
    frame_ts  = 0
    t_demo    = 0.0

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            counts = {z: 0 for z in ZONES}

            if demo:
                t_demo += 0.05
                demo_people = [
                    (0.5 + 0.38*math.sin(t_demo),        0.5 + 0.38*math.cos(t_demo)),
                    (0.5 + 0.30*math.sin(t_demo*0.7+2),  0.5 + 0.30*math.cos(t_demo*0.7+2)),
                ]
                for fx, fy in demo_people:
                    z = get_zone(fx, fy)
                    if z: counts[z] += 1
                time.sleep(0.033)
            else:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]

                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frame_ts += 33
                result = detector.detect_for_video(mp_img, frame_ts)

                for pose_lms in result.pose_landmarks:
                    lhip = pose_lms[23]; rhip = pose_lms[24]
                    hx = (lhip.x + rhip.x) / 2
                    hy = (lhip.y + rhip.y) / 2
                    z = get_zone(hx, hy)
                    if z: counts[z] += 1

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            _state = {
                'counts': counts,
                'fps':    round(fps, 1),
                'mode':   'demo' if demo else 'live',
                'total':  sum(counts.values()),
            }

            if _loop and _clients:
                msg = json.dumps(_state)
                asyncio.run_coroutine_threadsafe(_broadcast(msg), _loop)

    if cap: cap.release()

# ── WebSocket 伺服器 ──────────────────────────────────────────────────────────

async def _broadcast(message: str):
    if not _clients: return
    dead = set()
    for ws in list(_clients):
        try:
            await ws.send(message)
        except Exception:
            dead.add(ws)
    _clients.difference_update(dead)

async def ws_handler(websocket):
    _clients.add(websocket)
    n = len(_clients)
    print(f"瀏覽器連接  (共 {n} 個)")
    try:
        # 立刻推送一次目前狀態
        await websocket.send(json.dumps(_state))
        await websocket.wait_closed()
    finally:
        _clients.discard(websocket)
        print(f"瀏覽器斷線  (剩 {len(_clients)} 個)")

async def main_async(demo: bool):
    global _loop
    _loop = asyncio.get_event_loop()

    t = threading.Thread(target=camera_thread, args=(demo,), daemon=True)
    t.start()

    print("─" * 50)
    print("  WebSocket：ws://localhost:8765")
    print("  瀏覽器開啟  index.html  即可查看介面")
    print("  Ctrl+C 停止伺服器")
    print("─" * 50)

    async with ws_serve(ws_handler, "localhost", 8765):
        await asyncio.Future()   # 永久運行

def main():
    demo = '--demo' in sys.argv
    ensure_model()
    print("Demo 模式" if demo else "相機模式")
    try:
        asyncio.run(main_async(demo))
    except KeyboardInterrupt:
        print("\n伺服器停止")

if __name__ == '__main__':
    main()

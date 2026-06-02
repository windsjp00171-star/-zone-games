"""
zone_detector.py — 區域偵測（OpenCV 視窗）

  python zone_detector.py           ← 相機模式
  python zone_detector.py --demo    ← 合成測試，無需相機

使用 MediaPipe Tasks API（PoseLandmarker），支援最多 5 人同時偵測。
區域判斷以髖部中心為準（比腳踝更穩定）。
"""

import sys, os, math, time, urllib.request
import cv2
import mediapipe as mp
import mediapipe.tasks as mp_tasks
import numpy as np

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

# ── 區域定義（歸一化座標）────────────────────────────────────────────────────

ZONES = {
    'A': (0.0, 0.0, 0.5, 0.5),   # 左上（紅）
    'B': (0.5, 0.0, 1.0, 0.5),   # 右上（綠）
    'C': (0.0, 0.5, 0.5, 1.0),   # 左下（藍）
    'D': (0.5, 0.5, 1.0, 1.0),   # 右下（黃）
}
ZONE_COLORS = {
    'A': (80,  80,  255),
    'B': (80,  200, 80 ),
    'C': (255, 100, 80 ),
    'D': (80,  220, 255),
}

def get_zone(x, y):
    for name, (x1, y1, x2, y2) in ZONES.items():
        if x1 <= x < x2 and y1 <= y < y2:
            return name
    return None

# ── 繪製 ──────────────────────────────────────────────────────────────────────

def draw_zones(frame, counts):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    for name, (x1, y1, x2, y2) in ZONES.items():
        px1, py1 = int(x1*w), int(y1*h)
        px2, py2 = int(x2*w), int(y2*h)
        col = ZONE_COLORS[name]
        alpha = 0.25 if counts.get(name, 0) > 0 else 0.10
        cv2.rectangle(overlay, (px1,py1), (px2,py2), col, -1)
        frame[:] = cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)
        overlay  = frame.copy()
        cv2.rectangle(frame, (px1,py1), (px2,py2), col, 3)
        cv2.putText(frame, name, (px1+18, py1+58),
                    cv2.FONT_HERSHEY_DUPLEX, 2.2, col, 3)
        cnt = counts.get(name, 0)
        if cnt > 0:
            cx = int((x1+x2)/2*w); cy = int((y1+y2)/2*h)
            cv2.putText(frame, str(cnt), (cx-28, cy+28),
                        cv2.FONT_HERSHEY_DUPLEX, 3.5, col, 6)

# ── 相機 ──────────────────────────────────────────────────────────────────────

def open_camera():
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"相機 index={i}  解析度 {w}x{h}")
                return cap
            cap.release()
    return None

# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    demo = '--demo' in sys.argv
    ensure_model()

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
            print("找不到相機，切換到 demo 模式。")
            demo = True

    print("Demo 模式" if demo else "相機模式", "— Q=離開")

    prev_time = time.time()
    frame_ts  = 0
    t_demo    = 0.0

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            if demo:
                t_demo += 0.06
                fh, fw = 480, 640
                frame  = np.zeros((fh, fw, 3), np.uint8)
                # 兩個模擬人繞不同圓
                demo_people = [
                    (0.5 + 0.38*math.sin(t_demo),        0.5 + 0.38*math.cos(t_demo)),
                    (0.5 + 0.30*math.sin(t_demo*0.7+2),  0.5 + 0.30*math.cos(t_demo*0.7+2)),
                ]
                counts = {z: 0 for z in ZONES}
                for fx, fy in demo_people:
                    z = get_zone(fx, fy)
                    if z: counts[z] += 1
                    cv2.circle(frame, (int(fx*fw), int(fy*fh)), 20, (0,200,255), -1)
                draw_zones(frame, counts)
            else:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]

                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frame_ts += 33
                result = detector.detect_for_video(mp_img, frame_ts)

                counts = {z: 0 for z in ZONES}
                for pose_lms in result.pose_landmarks:
                    # 髖部中心為人員位置
                    lhip = pose_lms[23]; rhip = pose_lms[24]
                    hx = (lhip.x + rhip.x) / 2
                    hy = (lhip.y + rhip.y) / 2
                    z = get_zone(hx, hy)
                    if z: counts[z] += 1
                    # 畫十字標記
                    px, py = int(hx*fw), int(hy*fh)
                    col = ZONE_COLORS.get(z, (200,200,200)) if z else (200,200,200)
                    cv2.circle(frame, (px,py), 14, col, -1)
                    cv2.circle(frame, (px,py), 16, (255,255,255), 2)

                draw_zones(frame, counts)

            now  = time.time()
            fps  = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            mode_label = "[DEMO]" if demo else "[LIVE]"
            cv2.putText(frame, f"Zone Detector {mode_label}  FPS:{fps:.0f}  Q=quit",
                        (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.imshow('Zone Detector', frame)
            key = cv2.waitKey(1 if demo else 1) & 0xFF
            if key in (ord('q'), 27): break
            if cv2.getWindowProperty('Zone Detector', cv2.WND_PROP_VISIBLE) < 1: break

    if cap: cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

"""
pose_detector.py — 動態動作偵測引擎

偵測對象：
  靜態姿勢：站立 / 雙手舉起 / 舉左手 / 舉右手 / 蹲下
  動態事件：跳躍（追蹤髖部 y 座標歷史）

用法：
  python pose_detector.py           # 使用相機
  python pose_detector.py --demo    # 合成測試（無相機）

依賴：
  pip install opencv-python mediapipe
  模型檔 pose_landmarker.task 會自動下載（約 5MB）
"""

import sys
import os
import time
import collections
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
import mediapipe.tasks as mp_tasks

# ── 模型 ──────────────────────────────────────────────────────────────────────

MODEL_PATH = "pose_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print(f"下載 MediaPipe Pose 模型（約 5MB）...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("下載完成")
    except Exception as e:
        print(f"下載失敗：{e}")
        print(f"請手動下載並放至：{os.path.abspath(MODEL_PATH)}")
        sys.exit(1)


# ── 骨架常數 ──────────────────────────────────────────────────────────────────

NOSE       = 0
L_SHOULDER = 11
R_SHOULDER = 12
L_ELBOW    = 13
R_ELBOW    = 14
L_WRIST    = 15
R_WRIST    = 16
L_HIP      = 23
R_HIP      = 24
L_KNEE     = 25
R_KNEE     = 26
L_ANKLE    = 27
R_ANKLE    = 28

SKELETON = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP),  (R_SHOULDER, R_HIP),
    (L_HIP, R_HIP),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
]

POSE_COLORS = {
    '站立':      (180, 180, 180),
    '雙手舉起':  (0,   220,  0),
    '舉左手':    (0,   180, 255),
    '舉右手':    (255, 150,  0),
    '蹲下':      (80,  80,  255),
}
JUMP_COLOR = (0, 255, 255)


# ── 姿勢分類 ──────────────────────────────────────────────────────────────────

def classify_pose(lms) -> str:
    """
    輸入：normalized_landmarks 列表（y=0 在上方，y=1 在下方）
    輸出：姿勢名稱字串
    """
    s_y  = (lms[L_SHOULDER].y + lms[R_SHOULDER].y) / 2
    h_y  = (lms[L_HIP].y     + lms[R_HIP].y)      / 2
    k_y  = (lms[L_KNEE].y    + lms[R_KNEE].y)      / 2
    lw_y = lms[L_WRIST].y
    rw_y = lms[R_WRIST].y
    ls_y = lms[L_SHOULDER].y
    rs_y = lms[R_SHOULDER].y

    torso_h = max(h_y - s_y, 0.01)

    # 蹲下：膝蓋比正常站立時更靠近臀部
    if (k_y - h_y) < torso_h * 0.6:
        return '蹲下'

    l_up = lw_y < ls_y  # 左腕高過左肩
    r_up = rw_y < rs_y  # 右腕高過右肩

    if l_up and r_up:
        return '雙手舉起'
    if l_up:
        return '舉左手'
    if r_up:
        return '舉右手'
    return '站立'


# ── 跳躍偵測 ─────────────────────────────────────────────────────────────────

class JumpDetector:
    """
    記錄髖部 y 座標歷史，偵測突然上升（y 下降）的跳躍動作。
    每人各自一個 instance。
    """
    WINDOW   = 14   # frames
    THRESHOLD = 0.055  # normalized units
    COOLDOWN  = 20   # frames

    def __init__(self):
        self.buf      = collections.deque(maxlen=self.WINDOW)
        self.cooldown = 0

    def update(self, hip_y: float) -> bool:
        self.buf.append(hip_y)
        if self.cooldown > 0:
            self.cooldown -= 1
            return False
        if len(self.buf) < self.WINDOW:
            return False
        baseline = float(np.median(list(self.buf)[:6]))
        peak     = min(list(self.buf)[-6:])   # 最小 y = 最高位置
        if baseline - peak > self.THRESHOLD:
            self.cooldown = self.COOLDOWN
            return True
        return False


# ── 繪圖 ─────────────────────────────────────────────────────────────────────

def draw_person(frame, lms, label: str, color: tuple, jumped: bool):
    h, w = frame.shape[:2]
    pts = {i: (int(lms[i].x * w), int(lms[i].y * h)) for i in range(len(lms))}

    for a, b in SKELETON:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], color, 2)
    for pt in pts.values():
        cv2.circle(frame, pt, 5, color, -1)

    head = pts.get(NOSE) or pts.get(L_SHOULDER) or (0, 40)
    text = f"{'[跳!] ' if jumped else ''}{label}"
    text_color = JUMP_COLOR if jumped else color
    cv2.putText(frame, text, (max(head[0] - 60, 0), max(head[1] - 25, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, text_color, 2)


# ── 相機 ──────────────────────────────────────────────────────────────────────

def open_camera():
    for idx in range(4):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"相機 index={idx} 開啟成功")
                return cap
            cap.release()
    return None


# ── Demo 模式（合成畫面） ──────────────────────────────────────────────────────

def make_demo_frame(t, w=640, h=480):
    """
    產生合成黑色畫面，並回傳兩個 fake 人的骨架字典（不經 MediaPipe）。
    人1 做輪番姿勢，人2 做跳躍。
    """
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # 人1：每 60 幀換一個姿勢
    phase = int(t / 60) % 5
    poses = ['站立', '雙手舉起', '舉左手', '舉右手', '蹲下']
    label1 = poses[phase]

    # 人2：上下跳動
    jump_y_offset = abs(np.sin(t * 0.1)) * 0.12  # 向上偏移

    # 只畫示意圓點，不做實際骨架
    cx1, cy1 = int(w * 0.3), int(h * 0.5)
    cx2, cy2 = int(w * 0.7), int(h * (0.5 - jump_y_offset))
    cv2.circle(frame, (cx1, cy1), 15, POSE_COLORS.get(label1, (200,200,200)), -1)
    cv2.circle(frame, (cx2, cy2), 15, (0, 255, 255), -1)
    cv2.putText(frame, label1,       (cx1 - 60, cy1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, POSE_COLORS.get(label1,(200,200,200)), 2)
    cv2.putText(frame, "人2(跳躍測試)", (cx2 - 60, cy2 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    return frame


# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    demo_mode = '--demo' in sys.argv
    ensure_model()

    vision = mp_tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=10,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    if not demo_mode:
        cap = open_camera()
        if cap is None:
            print("找不到可用相機。改用 Demo 模式：python pose_detector.py --demo")
            sys.exit(1)

    jump_detectors: dict[int, JumpDetector] = {}
    prev_time = time.time()
    frame_ts  = 0
    frame_idx = 0

    with vision.PoseLandmarker.create_from_options(options) as detector:
        while True:
            if demo_mode:
                frame = make_demo_frame(frame_idx, 640, 480)
                frame_idx += 1
                # demo 模式不跑 MediaPipe，直接顯示合成畫面
                now  = time.time()
                fps  = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now
                cv2.putText(frame, f"[DEMO]  FPS:{fps:.1f}  Q=quit",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow('Pose Detector', frame)
                key = cv2.waitKey(33) & 0xFF
                if key == ord('q') or key == 27:
                    break
                if cv2.getWindowProperty('Pose Detector', cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue

            ret, frame = cap.read()
            if not ret:
                print("相機讀取失敗，結束。")
                break
            frame = cv2.flip(frame, 1)

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_ts += 33
            result   = detector.detect_for_video(mp_image, frame_ts)

            # 按 x 座標排序，讓人員 slot ID 在左→右方向上保持穩定
            sorted_people = sorted(
                result.pose_landmarks,
                key=lambda lms: lms[L_SHOULDER].x if len(lms) > L_SHOULDER else 0.0,
            )

            for slot, lms in enumerate(sorted_people):
                if slot not in jump_detectors:
                    jump_detectors[slot] = JumpDetector()

                hip_y  = (lms[L_HIP].y + lms[R_HIP].y) / 2
                jumped = jump_detectors[slot].update(hip_y)
                pose   = classify_pose(lms)
                color  = POSE_COLORS.get(pose, (255, 255, 255))
                draw_person(frame, lms, pose, color, jumped)

                if jumped:
                    print(f"[事件] 人{slot + 1} 跳躍！")

            now  = time.time()
            fps  = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                frame,
                f"Pose Detector  人數:{len(sorted_people)}  FPS:{fps:.1f}  Q=quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )
            cv2.imshow('Pose Detector', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            if cv2.getWindowProperty('Pose Detector', cv2.WND_PROP_VISIBLE) < 1:
                break

    if not demo_mode:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

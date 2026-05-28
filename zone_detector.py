import sys
import time
import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

ZONES = {
    'A': (0.0, 0.0, 0.5, 0.5),   # 左上
    'B': (0.5, 0.0, 1.0, 0.5),   # 右上
    'C': (0.0, 0.5, 0.5, 1.0),   # 左下
    'D': (0.5, 0.5, 1.0, 1.0),   # 右下
}

ZONE_COLORS = {
    'A': (255, 100, 100),
    'B': (100, 255, 100),
    'C': (100, 100, 255),
    'D': (255, 255, 100),
}


def get_zone(x, y):
    for name, (x_min, y_min, x_max, y_max) in ZONES.items():
        if x_min <= x < x_max and y_min <= y < y_max:
            return name
    return None


def draw_zones(frame):
    h, w = frame.shape[:2]
    for name, (x_min, y_min, x_max, y_max) in ZONES.items():
        x1, y1 = int(x_min * w), int(y_min * h)
        x2, y2 = int(x_max * w), int(y_max * h)
        color = ZONE_COLORS[name]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(frame, name, (x1 + 20, y1 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, color, 4)


def draw_counts(frame, counts):
    h, w = frame.shape[:2]
    for name, (x_min, y_min, x_max, y_max) in ZONES.items():
        count = counts.get(name, 0)
        if count == 0:
            continue
        cx = int((x_min + x_max) / 2 * w)
        cy = int((y_min + y_max) / 2 * h)
        color = ZONE_COLORS[name]
        cv2.putText(frame, str(count), (cx - 20, cy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, color, 6)


def open_camera():
    """嘗試開啟第一個可用的相機，印出偵測結果。"""
    for index in range(4):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"相機 index={index} 開啟成功")
                return cap
            cap.release()
    return None


def make_demo_frame(t, w=640, h=480):
    """產生合成測試畫面：一個模擬人沿圓形軌跡巡遊四個區域（無需相機）。"""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    fx = 0.5 + 0.4 * np.sin(t)
    fy = 0.5 + 0.4 * np.cos(t)
    px, py = int(fx * w), int(fy * h)
    cv2.circle(frame, (px, py), 20, (0, 200, 255), -1)
    return frame, fx, fy


def main():
    demo_mode = '--demo' in sys.argv

    if demo_mode:
        print("Demo 模式：合成畫面，不需要相機。按 Q 離開。")
        cap = None
    else:
        cap = open_camera()
        if cap is None:
            print("找不到可用的相機。請確認相機已連接，或改用 --demo 模式：")
            print("  python zone_detector.py --demo")
            sys.exit(1)

    prev_time = time.time()
    t = 0.0

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            if demo_mode:
                t += 0.15
                frame, demo_x, demo_y = make_demo_frame(t)
                results = type('R', (), {'pose_landmarks': None})()  # 空結果
                foot_x, foot_y = demo_x, demo_y
                detected = True
            else:
                ret, frame = cap.read()
                if not ret:
                    print("無法讀取相機畫面，結束。")
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(rgb)
                detected = False
                foot_x = foot_y = 0.0

            # 半透明區域覆蓋層
            overlay = frame.copy()
            h, w = frame.shape[:2]
            for name, (x_min, y_min, x_max, y_max) in ZONES.items():
                x1, y1 = int(x_min * w), int(y_min * h)
                x2, y2 = int(x_max * w), int(y_max * h)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), ZONE_COLORS[name], -1)
            frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)

            draw_zones(frame)

            counts = {z: 0 for z in ZONES}

            if demo_mode:
                zone = get_zone(foot_x, foot_y)
                if zone:
                    counts[zone] += 1
                    cv2.circle(frame, (int(foot_x * w), int(foot_y * h)), 12, (0, 200, 255), -1)
            elif results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                left_ankle = lm[mp_pose.PoseLandmark.LEFT_ANKLE]
                right_ankle = lm[mp_pose.PoseLandmark.RIGHT_ANKLE]
                foot_x = (left_ankle.x + right_ankle.x) / 2
                foot_y = (left_ankle.y + right_ankle.y) / 2
                zone = get_zone(foot_x, foot_y)
                if zone:
                    counts[zone] += 1
                mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            draw_counts(frame, counts)

            # FPS 與提示文字
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            mode_label = "[DEMO]" if demo_mode else "[LIVE]"
            cv2.putText(frame, f"Zone Detector {mode_label}  FPS:{fps:.1f}  Q=quit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('Zone Detector', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            if cv2.getWindowProperty('Zone Detector', cv2.WND_PROP_VISIBLE) < 1:
                break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

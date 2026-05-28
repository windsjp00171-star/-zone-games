import cv2
import mediapipe as mp

# 初始化 MediaPipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

ZONES = {
    'A': (0.0, 0.0, 0.5, 0.5),   # 左上 (x_min, y_min, x_max, y_max)
    'B': (0.5, 0.0, 1.0, 0.5),   # 右上
    'C': (0.0, 0.5, 0.5, 1.0),   # 左下
    'D': (0.5, 0.5, 1.0, 1.0),   # 右下
}

ZONE_COLORS = {
    'A': (255, 100, 100),  # 藍
    'B': (100, 255, 100),  # 綠
    'C': (100, 100, 255),  # 紅
    'D': (255, 255, 100),  # 青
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
        cx = int((x_min + x_max) / 2 * w)
        cy = int((y_min + y_max) / 2 * h)
        color = ZONE_COLORS[name]
        cv2.putText(frame, str(counts.get(name, 0)), (cx - 20, cy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, color, 6)

cap = cv2.VideoCapture(0)
print("按 Q 離開")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        overlay = frame.copy()
        for name, (x_min, y_min, x_max, y_max) in ZONES.items():
            h, w = frame.shape[:2]
            x1, y1 = int(x_min * w), int(y_min * h)
            x2, y2 = int(x_max * w), int(y_max * h)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), ZONE_COLORS[name], -1)
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)

        draw_zones(frame)

        counts = {z: 0 for z in ZONES}
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            # 用左右腳踝的中點判斷站位
            left_ankle = lm[mp_pose.PoseLandmark.LEFT_ANKLE]
            right_ankle = lm[mp_pose.PoseLandmark.RIGHT_ANKLE]
            foot_x = (left_ankle.x + right_ankle.x) / 2
            foot_y = (left_ankle.y + right_ankle.y) / 2
            zone = get_zone(foot_x, foot_y)
            if zone:
                counts[zone] += 1
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        draw_counts(frame, counts)

        cv2.putText(frame, "Zone Detector - Press Q to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Zone Detector', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

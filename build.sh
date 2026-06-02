#!/usr/bin/env bash
set -e
echo "================================================"
echo " 故事引擎 — macOS / Linux 打包腳本"
echo "================================================"
echo

echo "[1/4] 安裝 Python 依賴..."
pip3 install -r requirements.txt
pip3 install pyinstaller

echo
echo "[2/4] 預先下載 AI 模型（確保離線可用）..."
python3 download_models.py

echo
echo "[3/4] 打包成執行檔（約 3-8 分鐘）..."
echo

pyinstaller \
  --onedir \
  --name StoryEngine \
  --console \
  --collect-all mediapipe \
  --hidden-import cv2 \
  --hidden-import websockets \
  --hidden-import websockets.server \
  --hidden-import websockets.legacy \
  --hidden-import websockets.legacy.server \
  --add-data "*.html:." \
  --add-data "story.json:." \
  --add-data "*_story.json:." \
  --add-data "pose_landmarker.task:." \
  --add-data "hand_landmarker.task:." \
  app_main.py

echo
echo "[4/4] 複製資源檔案到 dist..."
cp *.html dist/StoryEngine/
cp story.json dist/StoryEngine/ 2>/dev/null || true
cp *_story.json dist/StoryEngine/
cp *.task dist/StoryEngine/ 2>/dev/null || true

echo
echo "================================================"
echo " 完成！"
echo " 執行：./dist/StoryEngine/StoryEngine"
echo " 婚禮：./dist/StoryEngine/StoryEngine --preset wedding"
echo " 測試：./dist/StoryEngine/StoryEngine --demo"
echo "================================================"

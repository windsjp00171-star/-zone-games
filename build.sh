#!/usr/bin/env bash
set -e

echo "================================================"
echo " 故事引擎 — macOS / Linux 打包腳本"
echo "================================================"
echo

echo "安裝依賴..."
pip3 install -r requirements.txt
pip3 install pyinstaller

echo
echo "開始打包（約需 2-5 分鐘）..."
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
  app_main.py

echo
echo "複製靜態檔案到 dist..."
cp *.html dist/StoryEngine/
cp story.json dist/StoryEngine/ 2>/dev/null || true
cp *_story.json dist/StoryEngine/

echo
echo "================================================"
echo " 完成！"
echo " 執行：./dist/StoryEngine/StoryEngine"
echo " 或製作 .app：pyinstaller --windowed ...（見說明）"
echo "================================================"

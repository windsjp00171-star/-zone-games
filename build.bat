@echo off
chcp 65001 >/dev/null
echo ================================================
echo  故事引擎 — Windows 打包腳本
echo ================================================
echo.

echo 安裝依賴...
pip install -r requirements.txt
pip install pyinstaller

echo.
echo 開始打包（約需 2-5 分鐘）...
echo.

pyinstaller ^
  --onedir ^
  --name StoryEngine ^
  --console ^
  --collect-all mediapipe ^
  --hidden-import cv2 ^
  --hidden-import websockets ^
  --hidden-import websockets.server ^
  --hidden-import websockets.legacy ^
  --hidden-import websockets.legacy.server ^
  --add-data "*.html;." ^
  --add-data "story.json;." ^
  --add-data "*_story.json;." ^
  app_main.py

echo.
echo 複製靜態檔案到 dist...
xcopy /Y *.html dist\StoryEngine\
xcopy /Y story.json dist\StoryEngine\ 2>/dev/null
xcopy /Y *_story.json dist\StoryEngine\

echo.
echo ================================================
echo  完成！執行檔在：dist\StoryEngine\StoryEngine.exe
echo  雙擊即可啟動。
echo ================================================
pause

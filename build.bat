@echo off
chcp 65001 >/dev/null
echo ================================================
echo  故事引擎 — Windows 打包腳本
echo ================================================
echo.

echo [1/4] 安裝 Python 依賴...
pip install -r requirements.txt
pip install pyinstaller
if errorlevel 1 ( echo 安裝失敗 & pause & exit /b 1 )

echo.
echo [2/4] 預先下載 AI 模型（確保離線可用）...
python download_models.py
if errorlevel 1 ( echo 模型下載失敗，請確認網路 & pause & exit /b 1 )

echo.
echo [3/4] 打包成執行檔（約 3-8 分鐘）...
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
  --add-data "pose_landmarker.task;." ^
  --add-data "hand_landmarker.task;." ^
  app_main.py
if errorlevel 1 ( echo 打包失敗 & pause & exit /b 1 )

echo.
echo [4/4] 複製資源檔案到 dist...
xcopy /Y *.html           dist\StoryEngine\ >/dev/null
xcopy /Y story.json       dist\StoryEngine\ >/dev/null 2>&1
xcopy /Y *_story.json     dist\StoryEngine\ >/dev/null
xcopy /Y *.task           dist\StoryEngine\ >/dev/null

echo.
echo ================================================
echo  完成！
echo  執行檔位置：dist\StoryEngine\StoryEngine.exe
echo  婚禮模式：  StoryEngine.exe --preset wedding
echo  測試模式：  StoryEngine.exe --demo
echo ================================================
pause

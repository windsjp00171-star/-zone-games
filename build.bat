@echo off
chcp 65001 >nul
echo ╔══════════════════════════════════════════════════╗
echo ║   故事引擎 — Windows 打包腳本                   ║
echo ║   輸出：dist\StoryEngine_Setup.exe               ║
echo ╚══════════════════════════════════════════════════╝
echo.

echo [1/5] 安裝 Python 依賴...
pip install -r requirements.txt
pip install pyinstaller
if errorlevel 1 ( echo x 安裝失敗 & pause & exit /b 1 )

echo.
echo [2/5] 預先下載 AI 模型（確保離線可用）...
python download_models.py
if errorlevel 1 ( echo x 模型下載失敗，請確認網路 & pause & exit /b 1 )

echo.
echo [3/5] 打包成執行檔（約 3-8 分鐘）...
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
if errorlevel 1 ( echo x 打包失敗 & pause & exit /b 1 )

echo.
echo [4/5] 複製資源檔案到 dist...
for %%f in (*.html)        do copy /Y "%%f" "dist\StoryEngine\" >nul
for %%f in (*_story.json)  do copy /Y "%%f" "dist\StoryEngine\" >nul
copy /Y story.json         "dist\StoryEngine\" >nul 2>&1
for %%f in (*.task)        do copy /Y "%%f" "dist\StoryEngine\" >nul 2>&1

echo.
echo [5/5] 打包成安裝程式（Inno Setup）...
set ISCC1="C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
set ISCC2="C:\Program Files\Inno Setup 6\ISCC.exe"

if exist %ISCC1% ( %ISCC1% installer.iss & goto :installer_done )
if exist %ISCC2% ( %ISCC2% installer.iss & goto :installer_done )

echo.
echo   ! 未找到 Inno Setup 6，跳過安裝程式製作。
echo     純執行檔仍可使用：dist\StoryEngine\StoryEngine.exe
echo     若需安裝程式，請下載：https://jrsoftware.org/isinfo.php
goto :done

:installer_done
echo.
echo ╔══════════════════════════════════════════════════╗
echo ║  完成！                                         ║
echo ║  安裝程式：dist\StoryEngine_Setup.exe            ║
echo ║  純執行檔：dist\StoryEngine\StoryEngine.exe      ║
echo ║                                                  ║
echo ║  教會模式：StoryEngine.exe --preset church       ║
echo ║  婚禮模式：StoryEngine.exe --preset wedding      ║
echo ║  營隊模式：StoryEngine.exe --preset camp         ║
echo ║  測試模式：StoryEngine.exe --demo                ║
echo ╚══════════════════════════════════════════════════╝
pause
exit /b 0

:done
echo.
echo ╔══════════════════════════════════════════════════╗
echo ║  完成（純執行檔模式，無安裝程式）                ║
echo ║  執行檔：dist\StoryEngine\StoryEngine.exe        ║
echo ╚══════════════════════════════════════════════════╝
pause

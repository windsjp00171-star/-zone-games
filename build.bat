@echo off
chcp 65001 >nul
echo ================================================
echo  故事引擎 -- Windows 打包腳本
echo ================================================
echo.

echo [0/5] 清除舊版打包檔案...
taskkill /f /im StoryEngine.exe >nul 2>&1
if exist build       rmdir /s /q build
if exist dist        rmdir /s /q dist
if exist __pycache__ rmdir /s /q __pycache__
if exist dist ( echo 錯誤：dist\ 刪不掉，請手動關閉 StoryEngine.exe 後重試 & pause & exit /b 1 )
echo.

echo [1/5] 安裝 Python 依賴...
pip install -r requirements.txt
pip install pyinstaller
if errorlevel 1 ( echo 安裝失敗 & pause & exit /b 1 )

echo.
echo [2/5] 預先下載 AI 模型...
python download_models.py
if errorlevel 1 ( echo 模型下載失敗 & pause & exit /b 1 )

echo.
echo [3/5] 打包成執行檔 (約 3-8 分鐘)...
echo.

pyinstaller ^
  --clean ^
  --onedir ^
  --name StoryEngine ^
  --console ^
  --collect-all mediapipe ^
  --hidden-import story_server ^
  --hidden-import cv2 ^
  --hidden-import websockets ^
  --hidden-import websockets.server ^
  --hidden-import websockets.legacy ^
  --hidden-import websockets.legacy.server ^
  --add-data "*.html;." ^
  --add-data "*story*.json;." ^
  --add-data "pose_landmarker.task;." ^
  --add-data "hand_landmarker.task;." ^
  app_main.py
if errorlevel 1 ( echo 打包失敗 & pause & exit /b 1 )

echo.
echo [4/5] 複製資源檔案到 dist...
for %%f in (*.html)       do copy /Y "%%f" "dist\StoryEngine\" >nul
for %%f in (*story*.json) do copy /Y "%%f" "dist\StoryEngine\" >nul
for %%f in (*.task)       do copy /Y "%%f" "dist\StoryEngine\" >nul 2>&1
copy /Y story_server.py   "dist\StoryEngine\" >nul

echo.
echo [5/5] 打包成安裝程式 (Inno Setup)...

rem 搜尋 Inno Setup（依序嘗試各種安裝位置）
set ISCC=
where ISCC >nul 2>&1 && set ISCC=ISCC
if not defined ISCC if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe
if not defined ISCC if exist "%APPDATA%\Programs\Inno Setup 6\ISCC.exe"      set ISCC=%APPDATA%\Programs\Inno Setup 6\ISCC.exe
if not defined ISCC if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"  set ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe
if not defined ISCC if exist "C:\Program Files\Inno Setup 6\ISCC.exe"        set ISCC=C:\Program Files\Inno Setup 6\ISCC.exe
if not defined ISCC if exist "C:\Program Files (x86)\Inno Setup 5\ISCC.exe"  set ISCC=C:\Program Files (x86)\Inno Setup 5\ISCC.exe

if defined ISCC (
  "%ISCC%" installer.iss
  goto :installer_done
)

echo.
echo   ! 未找到 Inno Setup，跳過安裝程式製作。
echo     執行檔位置：dist\StoryEngine\StoryEngine.exe
echo     下載 Inno Setup：https://jrsoftware.org/isinfo.php
goto :done

:installer_done
echo.
echo ================================================
echo  完成！
echo  安裝程式：dist\StoryEngine_Setup.exe
echo  執行檔  ：dist\StoryEngine\StoryEngine.exe
echo ================================================
pause
exit /b 0

:done
echo.
echo ================================================
echo  完成 (無安裝程式)
echo  執行檔：dist\StoryEngine\StoryEngine.exe
echo ================================================
pause

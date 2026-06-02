@echo off
chcp 65001 > nul
echo ====================================================
echo   區域體感遊戲系統  —  安裝所需套件
echo ====================================================
echo.
echo 正在檢查 Python...
python --version > nul 2>&1
if %errorlevel% neq 0 (
    echo.
    echo  ❌ 找不到 Python！
    echo     請先至 https://www.python.org/ 下載並安裝 Python
    echo     安裝時記得勾選「Add Python to PATH」
    pause
    exit /b 1
)
python --version
echo.
echo 正在安裝套件（約 2-5 分鐘，請耐心等待）...
echo.
pip install -r requirements.txt
if %errorlevel% == 0 (
    echo.
    echo  ✅ 安裝完成！
    echo     現在可以雙擊 start.bat 啟動遊戲了
) else (
    echo.
    echo  ❌ 安裝失敗，請截圖上方錯誤訊息並聯繫技術支援
)
echo.
pause

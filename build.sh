#!/usr/bin/env bash
set -e

echo "╔══════════════════════════════════════════════════╗"
echo "║   故事引擎 — macOS 打包腳本                      ║"
echo "║   輸出：dist/StoryEngine.app + StoryEngine.dmg   ║"
echo "╚══════════════════════════════════════════════════╝"
echo

# ── 步驟 1：依賴 ──────────────────────────────────────────────
echo "[1/5] 安裝 Python 依賴..."
pip3 install -r requirements.txt
pip3 install pyinstaller

# ── 步驟 2：AI 模型 ───────────────────────────────────────────
echo
echo "[2/5] 預先下載 AI 模型（確保離線可用）..."
python3 download_models.py

# ── 步驟 3：PyInstaller ───────────────────────────────────────
echo
echo "[3/5] 打包成執行檔（約 3-8 分鐘）..."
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

# ── 步驟 4：複製資源 ──────────────────────────────────────────
echo
echo "[4/5] 複製資源檔案到 dist..."
cp *.html dist/StoryEngine/
cp *_story.json dist/StoryEngine/
cp story.json dist/StoryEngine/ 2>/dev/null || true
cp *.task dist/StoryEngine/ 2>/dev/null || true

# ── 步驟 5：建立 .app Bundle + .dmg ──────────────────────────
echo
echo "[5/5] 建立 macOS App Bundle..."

APP="dist/StoryEngine.app"
APP_MACOS="$APP/Contents/MacOS"
APP_RES="$APP/Contents/Resources"
BIN_DIR="dist/StoryEngine"

rm -rf "$APP"
mkdir -p "$APP_MACOS" "$APP_RES"

# 把 PyInstaller 輸出整個複製進 app bundle
cp -r "$BIN_DIR" "$APP_RES/StoryEngine"

# Launcher：雙擊 .app 時開啟 Terminal 並執行伺服器
cat > "$APP_MACOS/StoryEngine" << 'LAUNCHER'
#!/usr/bin/env bash
# 找到 .app 內部的二進位路徑
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$SCRIPT_DIR/../Resources/StoryEngine/StoryEngine"
WD="$SCRIPT_DIR/../Resources/StoryEngine"

# 用 AppleScript 開啟新 Terminal 視窗執行伺服器
osascript << APPLESCRIPT
tell application "Terminal"
    activate
    do script "cd '$WD' && clear && ./StoryEngine ; echo '' ; echo '── 伺服器已停止，可關閉此視窗 ──'"
end tell
APPLESCRIPT
LAUNCHER

chmod +x "$APP_MACOS/StoryEngine"

# Info.plist
cat > "$APP/Contents/Info.plist" << 'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>   <string>StoryEngine</string>
  <key>CFBundleIdentifier</key>   <string>com.zonegames.storyengine</string>
  <key>CFBundleName</key>         <string>StoryEngine</string>
  <key>CFBundleDisplayName</key>  <string>故事引擎 StoryEngine</string>
  <key>CFBundleVersion</key>      <string>1.0</string>
  <key>CFBundlePackageType</key>  <string>APPL</string>
  <key>CFBundleIconFile</key>     <string>AppIcon</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSUIElement</key>          <false/>
</dict>
</plist>
PLIST

# 複製 icon（如果已生成）
if [ -f "assets/icon.icns" ]; then
  cp "assets/icon.icns" "$APP_RES/AppIcon.icns"
  echo "   ✓ App icon 套用完成"
fi

echo "   ✓ StoryEngine.app 建立完成"

# ── .dmg ─────────────────────────────────────────────────────
if command -v hdiutil &>/dev/null; then
  echo
  echo "   建立 .dmg 磁碟映像..."
  DMG_TMP="dist/_dmg_staging"
  DMG_OUT="dist/StoryEngine.dmg"
  rm -rf "$DMG_TMP"
  mkdir -p "$DMG_TMP"
  cp -r "$APP" "$DMG_TMP/"
  # 加一個指向 /Applications 的捷徑，讓使用者直接拖入
  ln -s /Applications "$DMG_TMP/Applications"
  rm -f "$DMG_OUT"
  hdiutil create \
    -volname "StoryEngine 故事引擎" \
    -srcfolder "$DMG_TMP" \
    -ov -format UDZO \
    "$DMG_OUT"
  rm -rf "$DMG_TMP"
  echo "   ✓ StoryEngine.dmg 建立完成"
else
  echo "   (hdiutil 不存在，跳過 .dmg 製作)"
fi

echo
echo "╔══════════════════════════════════════════════════╗"
echo "║  完成！                                         ║"
echo "║  App：    dist/StoryEngine.app                  ║"
echo "║  DMG：    dist/StoryEngine.dmg   （給客戶）      ║"
echo "║                                                  ║"
echo "║  教會模式：--preset church                       ║"
echo "║  婚禮模式：--preset wedding                      ║"
echo "║  營隊模式：--preset camp                         ║"
echo "║  測試模式：--demo                               ║"
echo "╚══════════════════════════════════════════════════╝"

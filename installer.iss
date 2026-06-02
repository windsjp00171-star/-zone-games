; ── Inno Setup 腳本 ─────────────────────────────────────────────
; 執行方式：
;   1. 先跑 build.bat（產生 dist\StoryEngine\）
;   2. 用 Inno Setup 6 開啟此檔，按 Build > Compile
;      或由 build.bat 自動呼叫 ISCC.exe
; ──────────────────────────────────────────────────────────────────

#define AppName    "StoryEngine 故事引擎"
#define AppVersion "1.0"
#define AppPublisher "Zone Games"
#define AppExeName "StoryEngine.exe"

[Setup]
AppId={{8A4F2C1D-9E3B-4F7A-BC56-D2E890F1A234}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\StoryEngine
DefaultGroupName={#AppName}
AllowNoIcons=yes
OutputDir=dist
OutputBaseFilename=StoryEngine_Setup
; SetupIconFile=assets\icon.ico   ← 取消註解並放入 256x256 .ico 檔即可自訂圖示
WizardStyle=modern
Compression=lzma2/ultra64
SolidCompression=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#AppExeName}

; 安裝前詢問是否建立桌面捷徑
[Tasks]
Name: "desktopicon"; Description: "在桌面建立捷徑"; GroupDescription: "其他選項:"

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
; 主執行檔資料夾（PyInstaller 輸出）
Source: "dist\StoryEngine\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\StoryEngine\_internal\*"; DestDir: "{app}\_internal"; Flags: ignoreversion recursesubdirs createallsubdirs
; 網頁 / 故事檔
Source: "dist\StoryEngine\*.html"; DestDir: "{app}"; Flags: ignoreversion
Source: "dist\StoryEngine\*.json"; DestDir: "{app}"; Flags: ignoreversion
; AI 模型（離線用）
Source: "dist\StoryEngine\*.task"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\{#AppName}";   Filename: "{app}\{#AppExeName}"
Name: "{group}\卸除安裝";       Filename: "{uninstallexe}"
Name: "{commondesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
; 安裝完後詢問是否立即執行
Filename: "{app}\{#AppExeName}"; Description: "立即啟動故事引擎"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; 解除安裝時清除伺服器產生的暫存
Type: filesandordirs; Name: "{app}\__pycache__"

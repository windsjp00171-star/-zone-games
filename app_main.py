"""
app_main.py — 故事引擎整合啟動器

  直接執行  →  python app_main.py
  婚禮模式  →  python app_main.py --preset wedding
  無相機    →  python app_main.py --demo
  組合      →  python app_main.py --preset wedding --demo

打包後雙擊 StoryEngine.exe（或 StoryEngine）即可啟動。
"""

import sys, os, pathlib, asyncio, threading, webbrowser, time, socket

# ── 路徑：PyInstaller 凍結模式 vs 一般執行 ─────────────────────
if getattr(sys, 'frozen', False):
    BASE_DIR = pathlib.Path(sys.executable).parent
else:
    BASE_DIR = pathlib.Path(__file__).parent

os.chdir(BASE_DIR)                   # 讓所有相對路徑都以此為基礎
sys.path.insert(0, str(BASE_DIR))

import story_server                  # 在 chdir 之後才 import，確保路徑正確

# ── 工具函式 ────────────────────────────────────────────────────
def get_local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('8.8.8.8', 80))
            return s.getsockname()[0]
    except Exception:
        return 'localhost'

def _open_browser_delayed(url: str, delay: float = 2.5):
    time.sleep(delay)
    webbrowser.open(url)

# ── 主程式 ──────────────────────────────────────────────────────
def main():
    demo   = '--demo' in sys.argv
    preset = story_server._get_arg('--preset')
    story_server._resolve_story_file(preset)
    story_server.ensure_model()

    ip       = get_local_ip()
    home_url = f'http://{ip}:8768/'

    print()
    print('╔══════════════════════════════════════════════════════╗')
    print('║          故事引擎  Story Engine                      ║')
    print('╠══════════════════════════════════════════════════════╣')
    print(f'║  首頁 / 工具列表  →  http://{ip}:8768/         ')
    print(f'║  故事大螢幕      →  http://{ip}:8768/story.html ')
    print(f'║  主持人控制台    →  http://{ip}:8768/story_host.html')
    print(f'║  故事編輯器      →  http://{ip}:8768/story_editor.html')
    print('╠══════════════════════════════════════════════════════╣')
    if preset:
        print(f'║  模式：{preset}  [{story_server.STORY_FILE.name}]')
    else:
        print(f'║  模式：{"DEMO（無相機）" if demo else "相機偵測"}')
    print('║  Ctrl+C 停止伺服器')
    print('╚══════════════════════════════════════════════════════╝')
    print()
    print('  瀏覽器將在 3 秒後自動開啟…\n')

    threading.Thread(
        target=_open_browser_delayed, args=(home_url, 3.0), daemon=True
    ).start()

    try:
        asyncio.run(story_server.main_async(demo))
    except KeyboardInterrupt:
        print('\n伺服器已停止。')

if __name__ == '__main__':
    main()

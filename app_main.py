"""
app_main.py — 故事引擎整合啟動器（含 Tkinter 控制面板）

  直接執行  →  python app_main.py
  婚禮模式  →  python app_main.py --preset wedding
  無相機    →  python app_main.py --demo
"""

import sys, os, pathlib, asyncio, threading, webbrowser, time, socket

# ── 路徑：PyInstaller 凍結模式 vs 一般執行 ─────────────────────
if getattr(sys, 'frozen', False):
    BASE_DIR = pathlib.Path(sys.executable).parent
else:
    BASE_DIR = pathlib.Path(__file__).parent

os.chdir(BASE_DIR)
sys.path.insert(0, str(BASE_DIR))

import story_server
import cursor_server

# ── 工具函式 ────────────────────────────────────────────────────
def get_local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('8.8.8.8', 80))
            return s.getsockname()[0]
    except Exception:
        return 'localhost'

def _open_browser_delayed(url: str, delay: float = 3.0):
    time.sleep(delay)
    webbrowser.open(url)

# ── Tkinter 控制面板 ─────────────────────────────────────────────
def _run_gui(ip: str, demo: bool, preset: str | None):
    try:
        import tkinter as tk
        from tkinter import font as tkfont
    except ImportError:
        return  # 無 tkinter，靜默跳過

    BG    = '#0d0d18'
    CARD  = '#16162a'
    GOLD  = '#f0c060'
    ROSE  = '#f0a0b8'
    TEAL  = '#34d399'
    WHITE = '#dddddd'
    DIM   = '#445566'
    RED   = '#ff6655'

    root = tk.Tk()
    root.title('故事引擎 StoryEngine')
    root.geometry('440x370')
    root.resizable(False, False)
    root.configure(bg=BG)

    # ── 標題 ──────────────────────────────────────────────────────
    tk.Label(root, text='故事引擎  StoryEngine',
             bg=BG, fg=GOLD, font=('微軟正黑體', 15, 'bold')).pack(pady=(18, 2))

    tk.Label(root, text='● 伺服器運行中',
             bg=BG, fg='#44ee88', font=('微軟正黑體', 9)).pack()

    mode = '模式：DEMO（無相機）' if demo else '模式：相機偵測'
    if preset:
        mode = f'模式：{preset} 故事'
    tk.Label(root, text=mode, bg=BG, fg=DIM,
             font=('微軟正黑體', 9)).pack(pady=(2, 14))

    # ── URL 按鈕 ──────────────────────────────────────────────────
    btn_frame = tk.Frame(root, bg=BG)
    btn_frame.pack(padx=24, fill='x')

    buttons = [
        ('教會主題',  f'http://{ip}:8768/story.html?theme=church',  GOLD),
        ('婚禮主題',  f'http://{ip}:8768/story.html?theme=wedding', ROSE),
        ('營隊主題',  f'http://{ip}:8768/story.html?theme=camp',    TEAL),
        ('主持人',    f'http://{ip}:8768/story_host.html',          WHITE),
        ('編輯器',    f'http://{ip}:8768/story_editor.html',        WHITE),
        ('首頁',      f'http://{ip}:8768/',                          WHITE),
    ]

    for i, (label, url, fg) in enumerate(buttons):
        r, c = divmod(i, 3)
        btn = tk.Button(
            btn_frame, text=label, bg=CARD, fg=fg,
            relief='flat', bd=0, padx=0, pady=10,
            font=('微軟正黑體', 10), cursor='hand2',
            activebackground='#22223a', activeforeground=fg,
            command=lambda u=url: webbrowser.open(u)
        )
        btn.grid(row=r, column=c, padx=5, pady=5, sticky='ew')
        btn_frame.columnconfigure(c, weight=1)

    # ── IP 顯示 ───────────────────────────────────────────────────
    ip_frame = tk.Frame(root, bg=CARD, pady=8)
    ip_frame.pack(fill='x', padx=24, pady=(14, 0))

    tk.Label(ip_frame, text='區域網路位址（其他裝置可用此連入）：',
             bg=CARD, fg=DIM, font=('微軟正黑體', 8)).pack()
    tk.Label(ip_frame, text=f'{ip}:8768',
             bg=CARD, fg=WHITE, font=('Consolas', 12, 'bold')).pack()

    # ── 停止按鈕 ──────────────────────────────────────────────────
    def on_stop():
        root.destroy()
        os._exit(0)

    tk.Button(
        root, text='停 止 伺 服 器', bg='#1e0e0e', fg=RED,
        relief='flat', bd=0, padx=20, pady=10,
        font=('微軟正黑體', 10), cursor='hand2',
        activebackground='#2e1010', activeforeground='#ff8866',
        command=on_stop
    ).pack(pady=16)

    root.protocol('WM_DELETE_WINDOW', on_stop)
    root.mainloop()

# ── 主程式 ──────────────────────────────────────────────────────
def main():
    demo   = '--demo' in sys.argv
    preset = story_server._get_arg('--preset')
    story_server._resolve_story_file(preset)
    story_server.ensure_model()

    ip = get_local_ip()

    # 兩個伺服器都在背景執行緒跑
    def run_story():
        try:
            asyncio.run(story_server.main_async(demo))
        except Exception:
            pass

    def run_cursor():
        try:
            asyncio.run(cursor_server.main_async(demo))
        except Exception:
            pass

    threading.Thread(target=run_story,  daemon=True).start()
    threading.Thread(target=run_cursor, daemon=True).start()

    # 3 秒後開啟瀏覽器
    threading.Thread(
        target=_open_browser_delayed, args=(f'http://{ip}:8768/', 3.0), daemon=True
    ).start()

    # 主執行緒跑 GUI（若無 tkinter 則 fallback 到 console）
    try:
        import tkinter
        _run_gui(ip, demo, preset)
    except Exception:
        # fallback：純文字模式
        print(f'\n  故事引擎啟動  http://{ip}:8768/')
        print('  Ctrl+C 停止\n')
        try:
            asyncio.run(story_server.main_async(demo))
        except KeyboardInterrupt:
            print('\n已停止。')

if __name__ == '__main__':
    main()

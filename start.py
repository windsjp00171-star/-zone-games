"""
start.py — 一鍵啟動區域體感遊戲

  python start.py           ← 相機模式
  python start.py --demo    ← 無相機 DEMO
"""
import sys, os, time, subprocess, webbrowser, pathlib

BASE = pathlib.Path(__file__).parent.resolve()

def main():
    demo = '--demo' in sys.argv
    args = [sys.executable, str(BASE / 'zone_server.py')]
    if demo:
        args.append('--demo')

    print("=" * 52)
    print("  區域體感遊戲系統 — 啟動中")
    print("=" * 52)
    print("  模式：", "DEMO（無相機）" if demo else "相機模式")

    proc = subprocess.Popen(args, cwd=str(BASE))

    print("  等待伺服器就緒（2 秒）…")
    time.sleep(2)

    if proc.poll() is not None:
        print("\n  ⚠ 伺服器啟動失敗，請確認 zone_server.py 無錯誤")
        input("按 Enter 結束…")
        return

    idx_url  = (BASE / 'index.html').as_uri()
    host_url = (BASE / 'host.html').as_uri()
    webbrowser.open(idx_url)
    time.sleep(0.4)
    webbrowser.open(host_url)

    print()
    print("  大螢幕 ➜  index.html（投影幕）")
    print("  主持人 ➜  host.html")
    print()
    print("  按 Ctrl+C 停止伺服器")
    print("=" * 52)

    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print("\n  伺服器已停止")

if __name__ == '__main__':
    main()

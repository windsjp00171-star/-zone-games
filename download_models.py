"""
download_models.py — 預先下載 AI 模型（打包前或首次使用前執行）

  python download_models.py

下載完成後，模型檔案會放在同一目錄，之後離線也能執行。
"""

import os, sys, urllib.request, pathlib

MODELS = {
    'pose_landmarker.task': (
        'https://storage.googleapis.com/mediapipe-models/'
        'pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
        '人體姿態偵測模型（約 5 MB）'
    ),
    'hand_landmarker.task': (
        'https://storage.googleapis.com/mediapipe-models/'
        'hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        '手部偵測模型（約 9 MB）'
    ),
}

def _progress(block, block_size, total):
    if total <= 0:
        return
    pct = min(100, block * block_size * 100 // total)
    bar = '█' * (pct // 5) + '░' * (20 - pct // 5)
    print(f'\r  [{bar}] {pct:3d}%', end='', flush=True)

def main():
    base = pathlib.Path(sys.executable).parent if getattr(sys, 'frozen', False) \
           else pathlib.Path(__file__).parent
    print('=' * 52)
    print('  AI 模型下載工具')
    print('=' * 52)
    all_ok = True
    for filename, (url, desc) in MODELS.items():
        dest = base / filename
        if dest.exists():
            print(f'  ✓ {filename}（已存在，跳過）')
            continue
        print(f'\n  下載 {desc}')
        print(f'  {filename}')
        try:
            urllib.request.urlretrieve(url, dest, _progress)
            size_mb = dest.stat().st_size / 1024 / 1024
            print(f'\n  ✓ 完成（{size_mb:.1f} MB）')
        except Exception as e:
            print(f'\n  ✗ 下載失敗：{e}')
            if dest.exists():
                dest.unlink()
            all_ok = False
    print()
    if all_ok:
        print('  所有模型已就緒，可離線使用。')
    else:
        print('  部分模型下載失敗，請確認網路後重試。')
    print('=' * 52)

if __name__ == '__main__':
    main()

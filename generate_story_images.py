"""
generate_story_images.py — 為故事場景批次生成背景圖

用法：
  python generate_story_images.py              ← 生成所有尚缺圖的場景
  python generate_story_images.py --dry-run    ← 只印 prompt，不呼叫 API
  python generate_story_images.py --scene offer ← 只生成指定場景 id

需要環境變數：
  OPENAI_API_KEY=sk-...

生成的圖存在 story_images/<scene_id>.png
執行完會印出每個場景要填入 bg_image 的路徑
"""

import ast, re, os, sys, time, pathlib, urllib.request

try:
    from openai import OpenAI
except ImportError:
    print("請先安裝：pip install openai")
    sys.exit(1)

BASE_DIR = pathlib.Path(__file__).parent
IMG_DIR  = BASE_DIR / 'story_images'
IMG_DIR.mkdir(exist_ok=True)

# ── 從 story_server.py 讀取 STORY 資料（不執行整個模組）────────
def load_story() -> list:
    src = (BASE_DIR / 'story_server.py').read_text(encoding='utf-8')
    m   = re.search(r'^STORY\s*=\s*(\[.*?\n\])', src, re.MULTILINE | re.DOTALL)
    if not m:
        raise ValueError("在 story_server.py 找不到 STORY 定義")
    return ast.literal_eval(m.group(1))

# ── 每種特效的視覺氛圍關鍵字 ──────────────────────────────────
EFFECT_STYLE = {
    'stars':        'deep indigo night sky filled with stars, serene and vast, ethereal glow',
    'embers':       'warm firelight, glowing orange embers rising, dramatic chiaroscuro shadows',
    'golden_ray':   'single powerful golden light beam descending from above, sacred atmosphere, divine radiance',
    'bread_rain':   'warm golden harvest light, abundance, overflowing blessing, soft bokeh',
    'golden_bloom': 'radiant expanding golden light, divine glory, luminous warm tones',
}

def build_prompt(scene: dict) -> str:
    chapter = scene.get('chapter', '').replace('·', '').strip()
    lines   = [l for l in scene.get('lines', []) if l]
    effect  = scene.get('effect', '')
    style   = EFFECT_STYLE.get(effect, 'cinematic atmospheric lighting')

    # 用章節標題 + 前兩行台詞給模型故事語境
    story_hint = '. '.join(lines[:2]) if lines else chapter

    return (
        f"Cinematic ultra-widescreen background photograph for a church worship experience. "
        f"Biblical scene: {chapter}. {story_hint}. "
        f"Visual style: {style}. "
        f"Requirements: NO text, NO people, NO faces, NO hands. "
        f"Environmental landscape only — sky, desert, sea, mountains, or abstract light. "
        f"Aspect ratio 16:9. Professional photography or digital art quality. "
        f"Suitable for large projector display in a dark room."
    )

# ── 生成單一場景 ──────────────────────────────────────────────
def generate_scene(scene: dict, client, dry_run: bool) -> str:
    sid     = scene['id']
    outfile = IMG_DIR / f"{sid}.png"

    if outfile.exists():
        print(f"  [{sid}] 圖片已存在，略過")
        return f"story_images/{sid}.png"

    prompt = build_prompt(scene)
    print(f"\n▶ [{sid}]  {scene.get('chapter', '')}")
    print(f"  prompt: {prompt[:160]}…")

    if dry_run:
        print("  [dry-run] 略過 API 呼叫")
        return ''

    try:
        resp = client.images.generate(
            model   = 'dall-e-3',
            prompt  = prompt,
            size    = '1792x1024',
            quality = 'hd',
            n       = 1,
        )
        url = resp.data[0].url
        urllib.request.urlretrieve(url, outfile)
        print(f"  ✓ 已儲存 → story_images/{sid}.png")
        return f"story_images/{sid}.png"
    except Exception as e:
        print(f"  ✗ 生成失敗：{e}")
        return ''

# ── 主程式 ────────────────────────────────────────────────────
def main():
    dry_run    = '--dry-run' in sys.argv
    only_scene = None
    if '--scene' in sys.argv:
        idx = sys.argv.index('--scene')
        only_scene = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else None

    if not dry_run:
        api_key = os.environ.get('OPENAI_API_KEY', '')
        if not api_key:
            print("錯誤：請設定環境變數 OPENAI_API_KEY")
            print("  Windows: set OPENAI_API_KEY=sk-...")
            print("  Mac/Linux: export OPENAI_API_KEY=sk-...")
            sys.exit(1)
        client = OpenAI(api_key=api_key)
    else:
        client = None

    story = load_story()
    print(f"讀取到 {len(story)} 個場景  |  {'dry-run 模式' if dry_run else '正式生成'}")
    if only_scene:
        story = [s for s in story if s['id'] == only_scene]
        if not story:
            print(f"找不到場景 id='{only_scene}'")
            sys.exit(1)

    results = {}
    for scene in story:
        sid = scene['id']
        # 已填 bg_image 就不重複生成
        if scene.get('bg_image') and not only_scene:
            print(f"  [{sid}] bg_image 已設定，略過")
            results[sid] = scene['bg_image']
            continue
        path = generate_scene(scene, client, dry_run)
        results[sid] = path
        if not dry_run and path:
            time.sleep(2)   # dall-e-3 rate limit 緩衝

    # 印出填入指南
    print("\n" + "─" * 52)
    print("完成！請把以下路徑填入 story_server.py 對應場景的 bg_image：")
    print("─" * 52)
    for sid, path in results.items():
        if path:
            print(f"  '{sid}'  →  bg_image = '{path}'")
    print()

if __name__ == '__main__':
    main()

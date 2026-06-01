"""
generate_story_images.py — 為故事場景批次生成背景圖

用法：
  python generate_story_images.py --provider gemini   ← Gemini 免費額度
  python generate_story_images.py --provider openai   ← DALL-E 3
  python generate_story_images.py --dry-run           ← 只印 prompt，不呼叫 API
  python generate_story_images.py --scene offer       ← 只生成指定場景 id

環境變數：
  GOOGLE_API_KEY=...    （Gemini，從 aistudio.google.com 取得）
  OPENAI_API_KEY=sk-... （OpenAI）

生成的圖存在 story_images/<scene_id>.png
執行完會印出每個場景要填入 bg_image 的路徑
"""

import ast, re, os, sys, time, base64, pathlib, urllib.request, json

BASE_DIR = pathlib.Path(__file__).parent

def _current_branch() -> str:
    try:
        import subprocess
        r = subprocess.run(['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
                          capture_output=True, text=True, cwd=BASE_DIR)
        name = r.stdout.strip() or 'default'
        # 把 story/ 前綴去掉讓資料夾名稱短一點
        return name.replace('story/', '').replace('claude/', '')
    except Exception:
        return 'default'

BRANCH   = _current_branch()
IMG_DIR  = BASE_DIR / 'story_images' / BRANCH
IMG_DIR.mkdir(parents=True, exist_ok=True)

# ── 從 story_server.py 讀取 STORY 資料（不執行整個模組）────────
def load_story() -> list:
    # prefer story.json (saved by editor) over hardcoded Python STORY
    story_json = BASE_DIR / 'story.json'
    if story_json.exists():
        try:
            data = json.loads(story_json.read_text(encoding='utf-8'))
            if isinstance(data, list) and data:
                print(f"從 story.json 讀取（{len(data)} 個場景）")
                return data
        except Exception:
            pass
    # fallback: parse from story_server.py
    src = (BASE_DIR / 'story_server.py').read_text(encoding='utf-8')
    m   = re.search(r'^STORY\s*=\s*(\[.*?\n\])', src, re.MULTILINE | re.DOTALL)
    if not m:
        raise ValueError("找不到 STORY 定義")
    return ast.literal_eval(m.group(1))

# ── 每種特效的視覺氛圍 ─────────────────────────────────────────
EFFECT_STYLE = {
    'stars':        'deep indigo night sky filled with stars, serene and vast, ethereal glow',
    'embers':       'warm firelight, glowing orange embers rising, dramatic chiaroscuro shadows',
    'golden_ray':   'single powerful golden light beam descending from above, sacred atmosphere, divine radiance',
    'bread_rain':   'warm golden harvest light, abundance, overflowing blessing, soft bokeh',
    'golden_bloom': 'radiant expanding golden light, divine glory, luminous warm tones',
}

def build_prompt(scene: dict) -> str:
    chapter = scene.get('chapter', '').replace('·', '').strip() or '結語'
    lines   = [l for l in scene.get('lines', []) if l]
    effect  = scene.get('effect', '')
    style   = EFFECT_STYLE.get(effect, 'cinematic atmospheric lighting')
    story_hint = '. '.join(lines[:2]) if lines else chapter
    return (
        f"Cinematic widescreen background for a church worship experience. "
        f"Biblical scene: {chapter}. {story_hint}. "
        f"Visual style: {style}. "
        f"NO text, NO people, NO faces. Environmental landscape only. "
        f"16:9 aspect ratio. Professional photography or digital art. "
        f"Suitable for large projector display in a dark room."
    )

# ── Gemini 生成（免費額度）────────────────────────────────────
def generate_gemini(scene: dict, api_key: str, dry_run: bool) -> str:
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print("請先安裝：pip install google-genai")
        sys.exit(1)

    sid     = scene['id']
    outfile = IMG_DIR / f"{sid}.png"
    if outfile.exists():
        print(f"  [{sid}] 圖片已存在，略過")
        return f"story_images/{BRANCH}/{sid}.png"

    prompt = build_prompt(scene)
    print(f"\n▶ [{sid}]  {scene.get('chapter', '')}")
    print(f"  prompt: {prompt[:140]}…")
    if dry_run:
        print("  [dry-run] 略過")
        return ''

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model    = 'gemini-2.0-flash-preview-image-generation',
            contents = prompt,
            config   = types.GenerateContentConfig(
                response_modalities = ['IMAGE', 'TEXT'],
            ),
        )
        img_bytes = None
        for part in response.candidates[0].content.parts:
            if hasattr(part, 'inline_data') and part.inline_data:
                img_bytes = base64.b64decode(part.inline_data.data)
                break

        if not img_bytes:
            print(f"  ✗ 回應中沒有圖片（可能模型暫時不支援）")
            return ''

        outfile.write_bytes(img_bytes)
        print(f"  ✓ 已儲存 → story_images/{BRANCH}/{sid}.png")
        return f"story_images/{BRANCH}/{sid}.png"
    except Exception as e:
        print(f"  ✗ 生成失敗：{e}")
        return ''

# ── OpenAI 生成（gpt-image-1 或 dall-e-3）────────────────────
def generate_openai(scene: dict, api_key: str, dry_run: bool,
                    model: str = 'gpt-image-1') -> str:
    try:
        from openai import OpenAI
    except ImportError:
        print("請先安裝：pip install openai")
        sys.exit(1)

    sid     = scene['id']
    outfile = IMG_DIR / f"{sid}.png"
    if outfile.exists():
        print(f"  [{sid}] 圖片已存在，略過")
        return f"story_images/{BRANCH}/{sid}.png"

    prompt = build_prompt(scene)
    print(f"\n▶ [{sid}]  {scene.get('chapter', '')}  [{model}]")
    print(f"  prompt: {prompt[:140]}…")
    if dry_run:
        print("  [dry-run] 略過")
        return ''

    try:
        client = OpenAI(api_key=api_key)
        if model == 'gpt-image-1':
            resp = client.images.generate(
                model   = 'gpt-image-1',
                prompt  = prompt,
                size    = '1536x1024',   # gpt-image-1 支援的最近 16:9 尺寸
                quality = 'high',
                n       = 1,
            )
            # gpt-image-1 直接回傳 base64
            img_bytes = base64.b64decode(resp.data[0].b64_json)
            outfile.write_bytes(img_bytes)
        else:
            resp = client.images.generate(
                model   = 'dall-e-3',
                prompt  = prompt,
                size    = '1792x1024',
                quality = 'hd',
                n       = 1,
            )
            url = resp.data[0].url
            urllib.request.urlretrieve(url, outfile)
        print(f"  ✓ 已儲存 → story_images/{BRANCH}/{sid}.png")
        return f"story_images/{BRANCH}/{sid}.png"
    except Exception as e:
        print(f"  ✗ 生成失敗：{e}")
        return ''

# ── 主程式 ────────────────────────────────────────────────────
def main():
    dry_run    = '--dry-run' in sys.argv
    only_scene = sys.argv[sys.argv.index('--scene') + 1] if '--scene' in sys.argv else None

    # provider / model 選擇
    if '--provider' in sys.argv:
        provider = sys.argv[sys.argv.index('--provider') + 1]
    else:
        provider = 'gemini'

    # openai 可再指定 model：--model gpt-image-1 或 --model dall-e-3
    oai_model = 'gpt-image-1'
    if '--model' in sys.argv:
        oai_model = sys.argv[sys.argv.index('--model') + 1]

    if provider == 'gemini':
        api_key = os.environ.get('GOOGLE_API_KEY', '')
        key_hint = 'GOOGLE_API_KEY（從 aistudio.google.com 取得，免費）'
    else:
        api_key = os.environ.get('OPENAI_API_KEY', '')
        key_hint = 'OPENAI_API_KEY'

    if not api_key and not dry_run:
        print(f"錯誤：請設定環境變數 {key_hint}")
        print(f"  Windows: set {key_hint.split('（')[0]}=你的key")
        sys.exit(1)

    story = load_story()
    if only_scene:
        story = [s for s in story if s['id'] == only_scene]
        if not story:
            print(f"找不到場景 id='{only_scene}'")
            sys.exit(1)

    model_label = oai_model if provider == 'openai' else 'gemini-flash'
    print(f"provider: {provider} ({model_label})  |  場景數: {len(story)}  |  {'dry-run' if dry_run else '正式生成'}")

    results = {}
    for scene in story:
        sid = scene['id']
        if scene.get('bg_image') and not only_scene:
            print(f"  [{sid}] bg_image 已設定，略過")
            results[sid] = scene['bg_image']
            continue
        if provider == 'gemini':
            path = generate_gemini(scene, api_key, dry_run)
        else:
            path = generate_openai(scene, api_key, dry_run, oai_model)
        results[sid] = path
        if not dry_run and path:
            time.sleep(1.5)

    print("\n" + "─" * 52)
    print("完成！把以下路徑填入 story_server.py 對應場景的 bg_image：")
    print("─" * 52)
    for sid, path in results.items():
        if path:
            print(f"  '{sid}'  →  'bg_image': '{path}'")
    print()

if __name__ == '__main__':
    main()

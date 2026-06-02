"""
make_icon.py — 產生 StoryEngine 應用程式圖示

執行：python make_icon.py
輸出：assets/icon.png  assets/icon.ico  (assets/icon.icns 需在 macOS 上跑)
"""

import math, pathlib
from PIL import Image, ImageDraw, ImageFilter

SIZE   = 1024
HALF   = SIZE // 2
assets = pathlib.Path(__file__).parent / 'assets'
assets.mkdir(exist_ok=True)

# ── 畫布 ──────────────────────────────────────────────────────
img  = Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

# ── 背景圓（深夜藍紫）────────────────────────────────────────
def filled_circle(d, cx, cy, r, fill):
    d.ellipse([cx-r, cy-r, cx+r, cy+r], fill=fill)

filled_circle(draw, HALF, HALF, HALF,      (14, 10, 28, 255))
filled_circle(draw, HALF, HALF, HALF-18,   (18, 13, 38, 255))

# ── 放射光環（金色，多層）────────────────────────────────────
glow_layer = Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0))
gd = ImageDraw.Draw(glow_layer)

for i, (r, a) in enumerate([
    (390, 18), (360, 30), (330, 22), (305, 14), (280, 8)
]):
    alpha = int(a * 255 / 100)
    gd.ellipse([HALF-r, HALF-r, HALF+r, HALF+r],
               outline=(255, 210, 80, alpha), width=max(1, 5-i))

glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=6))
img = Image.alpha_composite(img, glow_layer)
draw = ImageDraw.Draw(img)

# ── 人體輪廓（剪影）──────────────────────────────────────────
cx, cy = HALF, HALF

# 頭
head_r = 62
head_cx, head_cy = cx, cy - 200
filled_circle(draw, head_cx, head_cy, head_r, (255, 215, 90, 230))

# 頸
draw.rectangle([cx-18, cy-137, cx+18, cy-108], fill=(255, 215, 90, 210))

# 軀幹
torso_pts = [
    (cx-72, cy-108),
    (cx+72, cy-108),
    (cx+58, cy+55),
    (cx-58, cy+55),
]
draw.polygon(torso_pts, fill=(255, 215, 90, 220))

# 左臂（張開，歡迎手勢）
arm_pts_l = [
    (cx-72, cy-90),
    (cx-72-12, cy-88),
    (cx-200, cy-10),
    (cx-185, cy+18),
]
draw.polygon(arm_pts_l, fill=(255, 215, 90, 210))

# 右臂
arm_pts_r = [
    (cx+72, cy-90),
    (cx+72+12, cy-88),
    (cx+200, cy-10),
    (cx+185, cy+18),
]
draw.polygon(arm_pts_r, fill=(255, 215, 90, 210))

# 左腿
leg_pts_l = [
    (cx-58, cy+55),
    (cx-10, cy+55),
    (cx-18, cy+240),
    (cx-68, cy+240),
]
draw.polygon(leg_pts_l, fill=(255, 215, 90, 215))

# 右腿
leg_pts_r = [
    (cx+10, cy+55),
    (cx+58, cy+55),
    (cx+68, cy+240),
    (cx+18, cy+240),
]
draw.polygon(leg_pts_r, fill=(255, 215, 90, 215))

# ── 人物光暈（柔和外發光）────────────────────────────────────
glow2 = Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0))
gd2   = ImageDraw.Draw(glow2)
# 以人物中心做橢圓光暈
gd2.ellipse([cx-210, cy-290, cx+210, cy+260], fill=(255, 200, 60, 45))
glow2 = glow2.filter(ImageFilter.GaussianBlur(radius=32))
img   = Image.alpha_composite(img, glow2)
draw  = ImageDraw.Draw(img)

# ── 偵測區域光圈（四個小圓，模擬體感區）─────────────────────
zone_col = (80, 230, 200, 90)   # 青色半透明
zone_data = [
    (cx-270, cy-90,  52),
    (cx+270, cy-90,  52),
    (cx-180, cy+270, 46),
    (cx+180, cy+270, 46),
]
for zx, zy, zr in zone_data:
    draw.ellipse([zx-zr, zy-zr, zx+zr, zy+zr],
                 outline=(80, 230, 200, 140), width=4)
    inner = Image.new('RGBA', (SIZE, SIZE), (0, 0, 0, 0))
    id2   = ImageDraw.Draw(inner)
    id2.ellipse([zx-zr, zy-zr, zx+zr, zy+zr], fill=(80, 230, 200, 28))
    img   = Image.alpha_composite(img, inner)

draw = ImageDraw.Draw(img)

# ── 最外圈裝飾線 ─────────────────────────────────────────────
for angle_deg in range(0, 360, 30):
    a = math.radians(angle_deg)
    r1, r2 = 430, 448
    x1 = HALF + r1 * math.cos(a)
    y1 = HALF + r1 * math.sin(a)
    x2 = HALF + r2 * math.cos(a)
    y2 = HALF + r2 * math.sin(a)
    draw.line([x1, y1, x2, y2], fill=(255, 210, 80, 100), width=3)

# ── 外框圓 ────────────────────────────────────────────────────
r_border = HALF - 9
draw.ellipse([HALF-r_border, HALF-r_border, HALF+r_border, HALF+r_border],
             outline=(255, 200, 70, 180), width=6)

# ── 存檔 ──────────────────────────────────────────────────────
out_png = assets / 'icon.png'
img.save(out_png)
print(f'✓ {out_png}  ({SIZE}x{SIZE} PNG)')

# .ico（Windows）多尺寸
ico_sizes = [256, 128, 64, 48, 32, 16]
ico_imgs  = [img.resize((s, s), Image.LANCZOS) for s in ico_sizes]
out_ico   = assets / 'icon.ico'
ico_imgs[0].save(out_ico, format='ICO', sizes=[(s, s) for s in ico_sizes],
                 append_images=ico_imgs[1:])
print(f'✓ {out_ico}  (多尺寸 ICO)')

print()
print('macOS .icns 請在 Mac 上執行：')
print('  mkdir icon.iconset')
print('  sips -z 1024 1024 assets/icon.png --out icon.iconset/icon_512x512@2x.png')
print('  sips -z 512 512  assets/icon.png --out icon.iconset/icon_512x512.png')
print('  sips -z 256 256  assets/icon.png --out icon.iconset/icon_256x256.png')
print('  sips -z 128 128  assets/icon.png --out icon.iconset/icon_128x128.png')
print('  sips -z 64 64    assets/icon.png --out icon.iconset/icon_32x32@2x.png')
print('  sips -z 32 32    assets/icon.png --out icon.iconset/icon_32x32.png')
print('  sips -z 16 16    assets/icon.png --out icon.iconset/icon_16x16.png')
print('  iconutil -c icns icon.iconset -o assets/icon.icns')

"""Synthetic CAPTCHAs: arithmetic (label = answer) and text (label = text). Writes syn/*.png and syn.jsonl. Needs fc-list.

    python3 gen_syn.py 1500 2500"""
import json, os, random, subprocess, sys, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

H = Path.cwd(); O = H / "syn"; O.mkdir(exist_ok=True)
KEEP = ("Liberation", "DejaVu", "Free", "Ubuntu", "IBMPlex", "Purisa", "Tlwg", "Norasi", "Kinnari", "Garuda", "Waree", "Loma", "Umpush")
FONTS = sorted({l.split(":")[0] for l in subprocess.run(["fc-list", ":", "file"], capture_output=True, text=True).stdout.splitlines()
                if l.split(":")[0].endswith(".ttf") and any(k in l for k in KEEP)})
R = random.Random(7)
ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"

def rcol(dark):
    return tuple(R.randint(0, 90) for _ in range(3)) if dark else tuple(R.randint(170, 255) for _ in range(3))

def render(text, w, h, dark_text=True, noise=1.0, per_char=True):
    bg = rcol(not dark_text)
    im = Image.new("RGB", (w, h), bg); d = ImageDraw.Draw(im)
    if R.random() < 0.4:  # speckle
        for _ in range(int(w * h * 0.02 * noise)):
            d.point((R.randrange(w), R.randrange(h)), fill=rcol(R.random() < 0.5))
    font = ImageFont.truetype(R.choice(FONTS), R.randint(int(h * 0.55), int(h * 0.85)))
    if per_char:
        x = R.randint(2, max(3, w // 12))
        for ch in text:
            ci = Image.new("RGBA", (h * 2, h * 2), (0, 0, 0, 0)); cd = ImageDraw.Draw(ci)
            cd.text((h // 2, h // 3), ch, font=font, fill=rcol(dark_text) + (255,))
            ci = ci.rotate(R.uniform(-25, 25) * noise, resample=Image.BICUBIC)
            bb = ci.getbbox() or (0, 0, 1, 1); ci = ci.crop(bb)
            y = max(0, (h - ci.height) // 2 + R.randint(-3, 3))
            if x + ci.width > w - 2: return None
            im.paste(ci, (x, y), ci); x += ci.width + R.randint(-2, 4)
    else:
        x0 = R.randint(2, 8); bb = d.textbbox((x0, 0), text, font=font)
        if bb[2] > w - 2: return None
        d.text((x0, R.randint(0, max(1, h // 6))), text, font=font, fill=rcol(dark_text))
    for _ in range(R.randint(0, int(5 * noise))):  # noise lines
        d.line([(R.randrange(w), R.randrange(h)), (R.randrange(w), R.randrange(h))], fill=rcol(R.random() < 0.6), width=R.randint(1, 2))
    for _ in range(R.randint(0, int(2 * noise))):  # circles
        cx, cy, r = R.randrange(w), R.randrange(h), R.randint(4, h // 2)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=rcol(R.random() < 0.5))
    if R.random() < 0.3: im = im.filter(ImageFilter.GaussianBlur(R.uniform(0.3, 0.9)))
    if R.random() < 0.3:  # wave warp
        a, f = R.uniform(1, 3), R.uniform(0.03, 0.12)
        im = im.transform(im.size, Image.MESH, [((x0, 0, x0 + 4, h), (x0, a * math.sin(f * x0), x0, h + a * math.sin(f * x0),
                          x0 + 4, h + a * math.sin(f * (x0 + 4)), x0 + 4, a * math.sin(f * (x0 + 4)))) for x0 in range(0, w, 4)],
                          resample=Image.BICUBIC, fillcolor=bg)
    return im

def math_item():
    op = R.choices(["+", "-", "x"], [0.7, 0.2, 0.1])[0]
    if op == "+": a, b = R.randint(0, 99), R.randint(0, 99); v = a + b
    elif op == "-": a = R.randint(1, 99); b = R.randint(0, a); v = a - b
    else: a, b = R.randint(1, 12), R.randint(1, 12); v = a * b
    sym = op if op != "x" else R.choice(["x", "*", "×"])
    tail = R.choice(["=?", " = ?", "=", "", " =?"])
    sp = R.choice(["", " "])
    return f"{a}{sp}{sym}{sp}{b}{tail}", str(v)

rows = []
nm, nt = int(sys.argv[1]), int(sys.argv[2])
for i in range(nm):
    t, v = math_item()
    w, h = R.choice([(130, 30), (76, 35), (120, 40), (150, 40), (100, 32)])
    im = None
    while im is None:
        im = render(t, w, h, dark_text=R.random() < 0.85, noise=R.uniform(0.3, 1.2), per_char=R.random() < 0.6); w += 15
    p = O / f"m{i}.png"; im.save(p); rows.append({"path": str(p), "label": v, "src": "syn_math", "text": t})
for i in range(nt):
    L = R.randint(4, 8)
    t = "".join(R.choice(ALNUM) for _ in range(L))
    if R.random() < 0.3: t = t.upper()
    elif R.random() < 0.2: t = t.lower()
    w = R.randint(L * 18, L * 30); h = R.randint(30, 60)
    im = None
    while im is None:
        im = render(t, w, h, dark_text=R.random() < 0.75, noise=R.uniform(0.2, 1.3), per_char=True); w += 15
    p = O / f"t{i}.png"; im.save(p); rows.append({"path": str(p), "label": t, "src": "syn_text"})
open(H / "syn.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print("fonts", len(FONTS), "rows", len(rows))

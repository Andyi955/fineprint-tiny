"""Generate crisp minimalist PNG icons (16, 48, 128) for the FinePrint-Tiny extension."""

from pathlib import Path
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parents[1] / "extension" / "icons"


def make_icon(size: int) -> Image.Image:
    scale = 4
    S = size * scale
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Rounded dark-slate badge with indigo-to-emerald feel
    pad = int(S * 0.06)
    rad = int(S * 0.22)
    d.rounded_rectangle([pad, pad, S - pad, S - pad], radius=rad, fill=(15, 23, 42, 255), outline=(99, 102, 241, 255), width=max(2, S // 24))

    # Document outline inside
    dx0, dy0, dx1, dy1 = int(S * 0.26), int(S * 0.19), int(S * 0.72), int(S * 0.81)
    d.rounded_rectangle([dx0, dy0, dx1, dy1], radius=max(2, S // 22), fill=(30, 41, 59, 255), outline=(226, 232, 240, 255), width=max(2, S // 30))

    # Lines of "fine print" + amber highlighted trap line
    lw = max(2, S // 18)
    for idx, frac in enumerate([0.33, 0.46, 0.59, 0.70]):
        ly = int(S * frac)
        x0 = int(S * 0.34)
        x1 = int(S * (0.64 if idx != 3 else 0.52))
        col = (251, 146, 60, 255) if idx == 2 else (148, 163, 184, 255)
        d.line([x0, ly, x1, ly], fill=col, width=lw)

    # Magnifier lens accent (bottom right)
    cx, cy, r = int(S * 0.69), int(S * 0.68), int(S * 0.15)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(16, 185, 129, 230), outline=(255, 255, 255, 255), width=max(2, S // 30))
    d.line([cx + int(r * 0.7), cy + int(r * 0.7), cx + int(r * 1.3), cy + int(r * 1.3)], fill=(255, 255, 255, 255), width=max(2, S // 18))

    return img.resize((size, size), Image.Resampling.LANCZOS)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sz in (16, 48, 128):
        im = make_icon(sz)
        out = OUT_DIR / f"icon{sz}.png"
        im.save(out, "PNG")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()

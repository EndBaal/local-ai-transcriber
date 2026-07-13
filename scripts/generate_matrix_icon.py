from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
ICON_PATH = ASSETS_DIR / "local_ai_transcriber_matrix.ico"
PREVIEW_PATH = ASSETS_DIR / "local_ai_transcriber_matrix_preview.png"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "C:/Windows/Fonts/cour.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rounded_rectangle(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int] | None = None,
    outline: tuple[int, int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def build_icon(size: int = 1024) -> Image.Image:
    random.seed(1138)
    image = Image.new("RGBA", (size, size), (1, 8, 4, 255))
    draw = ImageDraw.Draw(image, "RGBA")

    # Subtle radial green-black background.
    center = size / 2
    for radius in range(size, 0, -8):
        distance = radius / size
        green = int(8 + (1.0 - distance) * 26)
        alpha = int(30 + (1.0 - distance) * 70)
        box = (
            int(center - radius / 2),
            int(center - radius / 2),
            int(center + radius / 2),
            int(center + radius / 2),
        )
        draw.ellipse(box, fill=(0, green, 16, alpha))

    # Digital-rain columns. ASCII only, original pattern, no trademark/logo.
    glyphs = "010101101001<>/{}[]AI"
    rain_font = _font(max(12, size // 28))
    column_gap = max(22, size // 22)
    for x in range(-column_gap, size + column_gap, column_gap):
        y_offset = random.randint(-size // 3, size // 5)
        speed_phase = random.random() * math.tau
        for row in range(-2, size // column_gap + 5):
            y = y_offset + row * column_gap
            if y < -column_gap or y > size:
                continue
            char = random.choice(glyphs)
            fade = 1.0 - abs((y - center) / center)
            twinkle = 0.55 + 0.45 * math.sin(row * 0.7 + speed_phase)
            alpha = int(max(20, min(150, 45 + 120 * fade * twinkle)))
            color = (20, 255, 92, alpha)
            draw.text((x, y), char, font=rain_font, fill=color)

    # Dark glass panel for icon readability at small sizes.
    panel_margin = int(size * 0.14)
    panel = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    panel_draw = ImageDraw.Draw(panel, "RGBA")
    _rounded_rectangle(
        panel_draw,
        (panel_margin, panel_margin, size - panel_margin, size - panel_margin),
        int(size * 0.11),
        fill=(0, 14, 8, 190),
        outline=(34, 255, 118, 85),
        width=max(3, size // 96),
    )
    image = Image.alpha_composite(image, panel)
    draw = ImageDraw.Draw(image, "RGBA")

    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow, "RGBA")

    # Central microphone silhouette.
    mic_x1 = int(size * 0.39)
    mic_y1 = int(size * 0.23)
    mic_x2 = int(size * 0.61)
    mic_y2 = int(size * 0.57)
    mic_radius = int(size * 0.10)
    glow_color = (37, 255, 119, 190)
    bright = (112, 255, 160, 255)
    mid = (32, 236, 99, 255)
    dark = (2, 35, 18, 255)

    _rounded_rectangle(glow_draw, (mic_x1, mic_y1, mic_x2, mic_y2), mic_radius, fill=glow_color)
    glow_draw.arc(
        (int(size * 0.30), int(size * 0.36), int(size * 0.70), int(size * 0.72)),
        16,
        164,
        fill=glow_color,
        width=max(18, size // 32),
    )
    glow_draw.line(
        (int(size * 0.50), int(size * 0.60), int(size * 0.50), int(size * 0.74)),
        fill=glow_color,
        width=max(18, size // 28),
    )
    glow_draw.line(
        (int(size * 0.39), int(size * 0.78), int(size * 0.61), int(size * 0.78)),
        fill=glow_color,
        width=max(18, size // 30),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(10, size // 34)))
    image = Image.alpha_composite(image, glow)
    draw = ImageDraw.Draw(image, "RGBA")

    _rounded_rectangle(draw, (mic_x1, mic_y1, mic_x2, mic_y2), mic_radius, fill=dark, outline=bright, width=max(8, size // 64))
    for i in range(5):
        y = int(mic_y1 + (i + 1) * (mic_y2 - mic_y1) / 6)
        draw.line(
            (int(size * 0.43), y, int(size * 0.57), y),
            fill=(36, 255, 117, 180),
            width=max(3, size // 170),
        )

    draw.arc(
        (int(size * 0.30), int(size * 0.36), int(size * 0.70), int(size * 0.72)),
        16,
        164,
        fill=mid,
        width=max(12, size // 44),
    )
    draw.line(
        (int(size * 0.50), int(size * 0.60), int(size * 0.50), int(size * 0.75)),
        fill=mid,
        width=max(10, size // 50),
    )
    draw.line(
        (int(size * 0.39), int(size * 0.78), int(size * 0.61), int(size * 0.78)),
        fill=bright,
        width=max(10, size // 52),
    )

    # Transcript lines beneath the mic: speech becomes text.
    line_y = int(size * 0.84)
    for idx, width_factor in enumerate((0.48, 0.34, 0.42)):
        y = line_y + idx * int(size * 0.045)
        x1 = int(size * (0.5 - width_factor / 2))
        x2 = int(size * (0.5 + width_factor / 2))
        draw.line((x1, y, x2, y), fill=(114, 255, 161, 215), width=max(5, size // 90))

    # Small scanline polish.
    for y in range(0, size, max(6, size // 120)):
        draw.line((0, y, size, y), fill=(0, 0, 0, 22), width=1)

    return image


def main() -> int:
    ASSETS_DIR.mkdir(exist_ok=True)
    base = build_icon(1024)
    base.save(PREVIEW_PATH)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    base.save(ICON_PATH, sizes=sizes)
    print(f"Wrote {ICON_PATH}")
    print(f"Wrote {PREVIEW_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

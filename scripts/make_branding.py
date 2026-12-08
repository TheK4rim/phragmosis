#!/usr/bin/env python3
"""Generates every phragmosis brand asset from geometry defined in this file.

    python scripts/make_branding.py            # SVG + PNG + ICO/ICNS into phragmosis/assets/

The mark: phragmosis is the behaviour of animals that close the entrance of
their burrow with their own body. The logo shows exactly that - a ring (the
burrow entrance) sealed by a disc-shaped plug whose top carries three
merlons, the defensive outline of a rook. Everything is drawn from circles,
arcs and straight lines computed below; the wordmark is a monoline geometric
alphabet constructed here as well, so no font files are needed or embedded.
The piece set is likewise original and constructed from simple geometry.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "phragmosis" / "assets" / "brand"
PIECES = ROOT / "phragmosis" / "assets" / "pieces" / "phragmosis"

INK = "#141414"  # mark colour on light backgrounds
PAPER = "#F2F1EC"  # mark colour on dark backgrounds


def fmt(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


# ------------------------------------------------------------------ mark
def mark_paths(small: bool = False) -> tuple[str, str]:
    """Returns (ring, plug) as SVG elements' geometry on a 64x64 grid.

    The ring is a stroked circle; the plug is a filled outline: a disc with
    two rectangular notches cut into its top. The small variant (for 16-24
    px) uses a heavier ring, a wider gap and deeper notches.
    """
    c = 32.0
    if small:
        ring_r, ring_w, plug_r, notch, merlon_half, floor = 27.0, 7.0, 18.5, 7.0, 4.25, 19.5
    else:
        ring_r, ring_w, plug_r, notch, merlon_half, floor = 27.5, 5.0, 21.5, 6.5, 4.0, 19.0
    x_in = c - merlon_half  # inner edges of the notches
    x_out = x_in - notch  # outer edges

    def top_y(x: float) -> float:
        return c - math.sqrt(plug_r * plug_r - (x - c) ** 2)

    a, b = x_out, x_in
    a2, b2 = 2 * c - b, 2 * c - a
    r = fmt(plug_r)
    plug = (
        f"M{fmt(a)} {fmt(top_y(a))} L{fmt(a)} {fmt(floor)} L{fmt(b)} {fmt(floor)} L{fmt(b)} {fmt(top_y(b))} "
        f"A{r} {r} 0 0 1 {fmt(a2)} {fmt(top_y(a2))} L{fmt(a2)} {fmt(floor)} L{fmt(b2)} {fmt(floor)} "
        f"L{fmt(b2)} {fmt(top_y(b2))} A{r} {r} 0 1 1 {fmt(a)} {fmt(top_y(a))} Z"
    )
    ring = f'cx="32" cy="32" r="{fmt(ring_r)}" stroke-width="{fmt(ring_w)}"'
    return ring, plug


def mark_svg(color: str, *, small: bool = False, size: int = 64, title: str = "phragmosis") -> str:
    ring, plug = mark_paths(small)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 64 64">\n'
        f"  <title>{title}</title>\n"
        f'  <circle {ring} fill="none" stroke="{color}"/>\n'
        f'  <path d="{plug}" fill="{color}"/>\n'
        f"</svg>\n"
    )


def app_icon_svg(tile: str, color: str, *, small: bool = False, size: int = 64) -> str:
    """The mark on a rounded square tile (application icon)."""
    ring, plug = mark_paths(small)
    # the mark is scaled into the tile with a margin
    s = 0.80 if not small else 0.86
    off = 32 * (1 - s)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 64 64">\n'
        f"  <title>phragmosis</title>\n"
        f'  <rect x="0" y="0" width="64" height="64" rx="{12 if not small else 10}" fill="{tile}"/>\n'
        f'  <g transform="translate({fmt(off)} {fmt(off)}) scale({s})">\n'
        f'    <circle {ring} fill="none" stroke="{color}"/>\n'
        f'    <path d="{plug}" fill="{color}"/>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


# ------------------------------------------------------------------ wordmark
# Monoline geometric letters, stroke 4, x-height 20 (y 20..40), ascender to 4,
# descender to 54. Each entry: (advance width, path data with "{x}" offsets).
def _glyphs() -> dict[str, tuple[float, callable]]:
    def p(x):
        return f"M{x} 54 V20 M{x + 10} 20 A10 10 0 1 1 {x + 10} 40 A10 10 0 1 1 {x + 10} 20 Z"

    def h(x):
        return f"M{x} 4 V40 M{x} 30 A10 10 0 0 1 {x + 20} 30 V40"

    def r(x):
        return f"M{x} 20 V40 M{x} 30 A10 10 0 0 1 {x + 10} 20 H{x + 12}"

    def a(x):
        return f"M{x + 10} 20 A10 10 0 1 0 {x + 10} 40 A10 10 0 1 0 {x + 10} 20 Z M{x + 20} 20 V40"

    def g(x):
        return (f"M{x + 10} 20 A10 10 0 1 0 {x + 10} 40 A10 10 0 1 0 {x + 10} 20 Z "
                f"M{x + 20} 20 V46 A8 8 0 0 1 {x + 12} 54 H{x + 3}")

    def m(x):
        return f"M{x} 20 V40 M{x} 28 A8 8 0 0 1 {x + 16} 28 V40 M{x + 16} 28 A8 8 0 0 1 {x + 32} 28 V40"

    def o(x):
        return f"M{x + 10} 20 A10 10 0 1 0 {x + 10} 40 A10 10 0 1 0 {x + 10} 20 Z"

    def s(x):
        # two stacked half-ellipses (rx 7, ry 5) with angled terminals
        t1 = (x + 8 + 7 * math.cos(math.radians(35)), 25 - 5 * math.sin(math.radians(35)))
        t2 = (x + 8 + 7 * math.cos(math.radians(215)), 35 - 5 * math.sin(math.radians(215)))
        return (f"M{fmt(t1[0])} {fmt(t1[1])} A7 5 0 0 0 {x + 1} 25 A7 5 0 0 0 {x + 8} 30 "
                f"A7 5 0 0 1 {x + 15} 35 A7 5 0 0 1 {x + 8} 40 A7 5 0 0 1 {fmt(t2[0])} {fmt(t2[1])}")

    def i(x):
        return f"M{x} 20 V40"

    return {
        "p": (20, p), "h": (20, h), "r": (12, r), "a": (20, a), "g": (20, g),
        "m": (32, m), "o": (20, o), "s": (15, s), "i": (0, i),
    }


def wordmark_paths(text: str = "phragmosis", x0: float = 4.0, gap: float = 10.0) -> tuple[str, list[tuple[float, float]], float]:
    glyphs = _glyphs()
    x = x0
    d, dots = [], []
    for ch in text:
        w, fn = glyphs[ch]
        d.append(fn(x))
        if ch == "i":
            dots.append((x, 12.5))
        x += w + gap
    return " ".join(d), dots, x - gap


def wordmark_svg(color: str, *, height: int = 58) -> str:
    d, dots, right = wordmark_paths()
    width = right + 4
    dot_svg = "".join(f'  <circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="2.6" fill="{color}"/>\n' for cx, cy in dots)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{fmt(width * height / 58)}" height="{height}" '
        f'viewBox="0 0 {fmt(width)} 58">\n'
        f"  <title>phragmosis</title>\n"
        f'  <path d="{d}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f"{dot_svg}</svg>\n"
    )


def lockup_svg(color: str) -> str:
    """Mark + wordmark side by side; the mark is as tall as ascender-to-descender."""
    d, dots, right = wordmark_paths(x0=72.0)
    ring, plug = mark_paths()
    width = right + 4
    dot_svg = "".join(f'  <circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="2.6" fill="{color}"/>\n' for cx, cy in dots)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{fmt(width * 2)}" height="116" viewBox="0 0 {fmt(width)} 58">\n'
        f"  <title>phragmosis</title>\n"
        f'  <g transform="translate(0 1) scale(0.875)">\n'
        f'    <circle {ring} fill="none" stroke="{color}"/>\n'
        f'    <path d="{plug}" fill="{color}"/>\n'
        f"  </g>\n"
        f'  <path d="{d}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f"{dot_svg}</svg>\n"
    )


# ------------------------------------------------------------------ pieces
# 45x45 grid. Light pieces: light fill, dark outline and details. Dark pieces:
# dark fill, near-black outline, light details.
LIGHT = {"fill": "#F7F5F0", "stroke": "#1B1B1B", "detail": "#1B1B1B"}
DARK = {"fill": "#262626", "stroke": "#0B0B0B", "detail": "#E9E6DF"}


def _base(x: float, w: float) -> str:
    return f'<rect x="{x}" y="35" width="{w}" height="4.5" rx="1.5"/>'


def piece_svg(kind: str, colors: dict) -> str:
    body: list[str] = []
    details: list[str] = []
    if kind == "P":
        body += [
            '<path d="M19.6 21.5 H25.4 Q26.4 29 29.2 34.6 H15.8 Q18.6 29 19.6 21.5 Z"/>',
            '<rect x="17.6" y="19.2" width="9.8" height="2.8" rx="1.2"/>',
            '<circle cx="22.5" cy="13.8" r="5.4"/>',
            _base(12.5, 20),
        ]
    elif kind == "R":
        body += [
            '<path d="M14.6 34.6 L16.2 18.6 H28.8 L30.4 34.6 Z"/>',
            '<path d="M12.5 9.5 H17 V12.8 H20.3 V9.5 H24.7 V12.8 H28 V9.5 H32.5 V18.6 H12.5 Z"/>',
            _base(10.5, 24),
        ]
        details += ['<path d="M15.4 30.5 H29.6" fill="none"/>']
    elif kind == "B":
        body += [
            '<path d="M22.5 8.6 C29.4 14 31 21.6 28.4 30.6 H16.6 C14 21.6 15.6 14 22.5 8.6 Z"/>',
            '<rect x="15.2" y="30.6" width="14.6" height="4" rx="1.2"/>',
            '<circle cx="22.5" cy="6.4" r="2.3"/>',
            _base(11.5, 22),
        ]
        details += ['<path d="M25.4 14.6 L19.8 20.6" fill="none"/>']
    elif kind == "N":
        body += [
            '<path d="M31.2 34.6 L31.6 21.6 Q31.2 14.6 27.6 10.8 L26.4 5.8 L23.4 9.8 '
            'Q18.2 11.2 14.2 16.8 L10.8 22.8 Q11.8 26.2 14.6 26.6 L20.6 23.6 Q18 29 16.4 34.6 Z"/>',
            _base(11, 23),
        ]
        details += [
            '<circle cx="21.4" cy="15.2" r="1.3" stroke="none" fill="{detail}"/>',
            '<circle cx="13.6" cy="22.3" r="0.8" stroke="none" fill="{detail}"/>',
        ]
    elif kind == "Q":
        body += [
            '<path d="M13.6 33.6 L10.6 14.6 L14.2 24.2 L16.6 12 L19.8 23.6 L22.5 10.4 L25.2 23.6 '
            'L28.4 12 L30.8 24.2 L34.4 14.6 L31.4 33.6 Z"/>',
            '<circle cx="10.6" cy="12.6" r="1.9"/>',
            '<circle cx="16.6" cy="10" r="1.9"/>',
            '<circle cx="22.5" cy="8.3" r="1.9"/>',
            '<circle cx="28.4" cy="10" r="1.9"/>',
            '<circle cx="34.4" cy="12.6" r="1.9"/>',
            _base(10.5, 24),
        ]
        details += ['<path d="M13.4 29.6 H31.6" fill="none"/>']
    elif kind == "K":
        body += [
            '<path d="M13.6 33.6 Q12 24.4 15.2 18.6 H29.8 Q33 24.4 31.4 33.6 Z"/>',
            '<rect x="14" y="15.8" width="17" height="3.2" rx="1.2"/>',
            '<path d="M21.2 3.8 H23.8 V7.4 H27.2 V10 H23.8 V15.8 H21.2 V10 H17.8 V7.4 H21.2 Z"/>',
            _base(10.5, 24),
        ]
        details += ['<path d="M13.6 29.6 H31.4" fill="none"/>']
    else:
        raise ValueError(kind)
    det = "\n    ".join(x.replace("{detail}", colors["detail"]) for x in details)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="45" height="45" viewBox="0 0 45 45">\n'
        f'  <g fill="{colors["fill"]}" stroke="{colors["stroke"]}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round">\n'
        "    " + "\n    ".join(body) + "\n"
        "  </g>\n"
        + (f'  <g stroke="{colors["detail"]}" stroke-width="1.5" stroke-linecap="round" fill="none">\n    {det}\n  </g>\n' if details else "")
        + "</svg>\n"
    )


# ------------------------------------------------------------------ output
def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def generate_svgs() -> list[Path]:
    out = []

    def w(name: str, text: str) -> None:
        p = BRAND / name
        write(p, text)
        out.append(p)

    w("mark-light.svg", mark_svg(INK))  # for light backgrounds
    w("mark-dark.svg", mark_svg(PAPER))  # for dark backgrounds
    w("mark-mono.svg", mark_svg("#000000"))  # one colour (print)
    w("mark-mono-white.svg", mark_svg("#FFFFFF"))
    w("mark-small-light.svg", mark_svg(INK, small=True))  # 16-24 px
    w("mark-small-dark.svg", mark_svg(PAPER, small=True))
    w("app-icon.svg", app_icon_svg(INK, PAPER))
    w("app-icon-small.svg", app_icon_svg(INK, PAPER, small=True))
    w("app-icon-light.svg", app_icon_svg(PAPER, INK))
    w("wordmark-light.svg", wordmark_svg(INK))
    w("wordmark-dark.svg", wordmark_svg(PAPER))
    w("wordmark-mono.svg", wordmark_svg("#000000"))
    w("lockup-light.svg", lockup_svg(INK))
    w("lockup-dark.svg", lockup_svg(PAPER))
    for color, prefix in ((LIGHT, "w"), (DARK, "b")):
        for kind in "KQRBNP":
            p = PIECES / f"{prefix}{kind}.svg"
            write(p, piece_svg(kind, color))
            out.append(p)
    return out


def render_pngs() -> list[Path]:
    """Renders PNG/ICO/ICNS with Qt's SVG renderer (no other tools needed)."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QByteArray, QRectF, Qt
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    out = []

    def render(svg: Path, png: Path, width: int, height: int | None = None) -> QImage:
        r = QSvgRenderer(QByteArray(svg.read_bytes()))
        vb = r.viewBoxF()
        if height is None:
            height = round(width * vb.height() / vb.width())
        img = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        r.render(p, QRectF(0, 0, width, height))
        p.end()
        png.parent.mkdir(parents=True, exist_ok=True)
        if not img.save(str(png)):
            raise RuntimeError(f"could not write {png}")
        out.append(png)
        return img

    png = BRAND / "png"
    icons = []
    for size in (16, 24, 32, 48, 64, 128, 256, 512, 1024):
        src = BRAND / ("app-icon-small.svg" if size <= 24 else "app-icon.svg")
        icons.append((size, render(src, png / f"app-icon-{size}.png", size)))
    for variant in ("light", "dark"):
        render(BRAND / f"mark-small-{variant}.svg", png / f"mark-{variant}-16.png", 16)
        render(BRAND / f"mark-small-{variant}.svg", png / f"mark-{variant}-24.png", 24)
        for size in (32, 64, 128, 256, 512):
            render(BRAND / f"mark-{variant}.svg", png / f"mark-{variant}-{size}.png", size)
        render(BRAND / f"wordmark-{variant}.svg", png / f"wordmark-{variant}-1200.png", 1200)
        render(BRAND / f"lockup-{variant}.svg", png / f"lockup-{variant}-1200.png", 1200)
    render(BRAND / "mark-mono.svg", png / "mark-mono-512.png", 512)
    # Windows .ico and macOS .icns
    from PySide6.QtGui import QImageWriter

    try:  # Pillow writes a multi-resolution .ico with the exact small-size images
        from PIL import Image

        imgs = {size: Image.open(png / f"app-icon-{size}.png").convert("RGBA") for size in (16, 24, 32, 48, 64, 128, 256)}
        target = BRAND / "phragmosis.ico"
        imgs[256].save(target, format="ICO", sizes=[(k, k) for k in imgs], append_images=[imgs[k] for k in imgs if k != 256])
        out.append(target)
        done_ico = True
    except ImportError:
        done_ico = False
    for ext in ("icns",) if done_ico else ("ico", "icns"):
        target = BRAND / f"phragmosis.{ext}"
        writer = QImageWriter(str(target), ext.encode())
        if not writer.canWrite():
            print(f"skipping {target.name}: no {ext} writer in this Qt build")
            continue
        sizes = [img for size, img in icons if size in ((16, 24, 32, 48, 64, 128, 256) if ext == "ico" else (16, 32, 64, 128, 256, 512, 1024))]
        # QImageWriter writes a single image; the largest is stored, platforms scale it.
        # For .ico the 256 px image is used (Windows' maximum).
        img = sizes[-1]
        if not writer.write(img):
            print(f"could not write {target}: {writer.errorString()}")
        else:
            out.append(target)
    for prefix in "wb":
        for kind in "KQRBNP":
            render(PIECES / f"{prefix}{kind}.svg", PIECES / "png" / f"{prefix}{kind}-128.png", 128)
    del app  # the application object had to exist while rendering
    return out


def main() -> int:
    svgs = generate_svgs()
    print(f"wrote {len(svgs)} SVG files")
    if "--svg-only" not in sys.argv:
        pngs = render_pngs()
        print(f"wrote {len(pngs)} raster files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate the rusty logo: one geometry source, SVG and PNG out.

The repo has no SVG rasteriser and no imaging library, so the PNGs are produced
here by scanline-filling the same polygons that go into the SVG. Everything is
pure standard library, which keeps the logo reproducible from a clean checkout.

    python3 tools/make_logo.py

Writes assets/logo/rusty-mark.svg, rusty-logo.svg, rusty-icon.svg and
rusty-mark-{512,256,128,64,32}.png.
"""

import math
import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "assets" / "logo"

# --- palette -----------------------------------------------------------------
# Rust orange for the body, the three gizmo primaries for the axis edges. The
# primaries are pulled slightly toward the rust so the mark reads as one object
# rather than a cube with stickers on it.
RUST_TOP = (226, 112, 58)
RUST_RIGHT = (196, 83, 26)
RUST_LEFT = (150, 60, 14)
RUST_EDGE = (92, 34, 8)
AXIS_X = (229, 72, 77)
AXIS_Y = (70, 167, 88)
AXIS_Z = (76, 195, 255)
INK = (24, 18, 16)

# --- geometry ----------------------------------------------------------------
# An isometric cube in a 128x128 box. The front vertex is where the three
# visible faces meet, and the three edges leaving it are the axis triad.
S = 40.0  # horizontal half-span; the iso ratio is 2:1 so dy = S/2
# The silhouette spans x 24..104 and y 24..104, so its bounding box is centred
# on (64, 64) — the middle of the 128 box. An earlier layout put the box at
# y 22..102, which sat two units high and read as off-centre.
TOP = (64.0, 24.0)
RU = (64.0 + S, 44.0)
LU = (64.0 - S, 44.0)
C = (64.0, 64.0)
RL = (64.0 + S, 84.0)
LL = (64.0 - S, 84.0)
B = (64.0, 104.0)

TOP_FACE = [TOP, RU, C, LU]
RIGHT_FACE = [RU, RL, B, C]
LEFT_FACE = [LU, C, B, LL]

# The three edges at the front vertex, coloured as the gizmo axes.
AXIS_EDGES = [(C, RU, AXIS_X), (C, B, AXIS_Y), (C, LU, AXIS_Z)]

# The silhouette, stroked once so the cube has a hard outer edge.
SILHOUETTE = [TOP, RU, RL, B, LL, LU]

EDGE_W = 3.0
AXIS_W = 4.5


def fmt(points):
    return " ".join(f"{x:g},{y:g}" for x, y in points)


def hexc(c):
    return "#{:02X}{:02X}{:02X}".format(*c)


# --- SVG ---------------------------------------------------------------------
def mark_svg(background=None, pad=0):
    """The mark alone. `background` paints a rounded square behind it."""
    body = []
    if background is not None:
        body.append(
            f'  <rect x="{pad}" y="{pad}" width="{128 - 2 * pad}" '
            f'height="{128 - 2 * pad}" rx="{(128 - 2 * pad) * 0.22:.1f}" '
            f'fill="{hexc(background)}"/>'
        )
    body.append(f'  <polygon points="{fmt(TOP_FACE)}" fill="{hexc(RUST_TOP)}"/>')
    body.append(f'  <polygon points="{fmt(RIGHT_FACE)}" fill="{hexc(RUST_RIGHT)}"/>')
    body.append(f'  <polygon points="{fmt(LEFT_FACE)}" fill="{hexc(RUST_LEFT)}"/>')
    body.append(
        f'  <polygon points="{fmt(SILHOUETTE)}" fill="none" '
        f'stroke="{hexc(RUST_EDGE)}" stroke-width="{EDGE_W}" '
        f'stroke-linejoin="round"/>'
    )
    for a, b, col in AXIS_EDGES:
        body.append(
            f'  <line x1="{a[0]:g}" y1="{a[1]:g}" x2="{b[0]:g}" y2="{b[1]:g}" '
            f'stroke="{hexc(col)}" stroke-width="{AXIS_W}" stroke-linecap="round"/>'
        )
    # A vertex cap where the three axes meet, so the triad has a origin.
    body.append(f'  <circle cx="{C[0]:g}" cy="{C[1]:g}" r="3.4" fill="{hexc(INK)}"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" '
        'width="128" height="128" role="img" '
        'aria-label="rusty — an isometric cube with a red, green and blue axis triad at its front vertex">\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def logo_svg():
    """Mark plus wordmark, horizontal, for headers and the repository social card."""
    mark = mark_svg().split(">\n", 1)[1].rsplit("</svg>", 1)[0]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 128" '
        'width="460" height="128" role="img" aria-label="rusty">\n'
        + mark
        + '\n  <text x="150" y="86" font-family="Inter, Segoe UI, Helvetica Neue, '
        'DejaVu Sans, Arial, sans-serif" font-size="62" font-weight="700" '
        'letter-spacing="-1.5" fill="#181210">rusty</text>\n'
        '</svg>\n'
    )


# --- raster ------------------------------------------------------------------
class Canvas:
    """An RGBA raster with scanline polygon fill and thick-line strokes.

    Coordinates come in two flavours and the difference is the whole bug this
    class exists to avoid: `polygon` takes viewBox units and scales them, while
    `line` and `disc` already work in device pixels. Scaling a device-space quad
    again would shrink every stroke by the supersample factor.
    """

    def __init__(self, size, supersample=4):
        self.size = size
        self.supersample = supersample
        self.w = size * supersample
        self.h = size * supersample
        # The geometry is authored in a 128x128 viewBox. Mapping it by the
        # supersample factor alone would draw it into the top-left quarter of
        # any buffer larger than 128, so the factor converts viewBox units to
        # device pixels for the requested output size.
        self.scale = self.w / 128.0
        self.px = bytearray(self.w * self.h * 4)

    def _set(self, x, y, colour, alpha=255):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 4
            self.px[i] = colour[0]
            self.px[i + 1] = colour[1]
            self.px[i + 2] = colour[2]
            self.px[i + 3] = alpha

    def polygon_dev(self, pts, colour, alpha=255):
        """Fill a polygon whose points are already in device pixels."""
        ys = [p[1] for p in pts]
        y0, y1 = max(0, int(math.floor(min(ys)))), min(self.h - 1, int(math.ceil(max(ys))))
        for y in range(y0, y1 + 1):
            yc = y + 0.5
            xs = []
            for i in range(len(pts)):
                ax, ay = pts[i]
                bx, by = pts[(i + 1) % len(pts)]
                if (ay <= yc < by) or (by <= yc < ay):
                    t = (yc - ay) / (by - ay)
                    xs.append(ax + t * (bx - ax))
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                xa, xb = xs[k], xs[k + 1]
                for x in range(max(0, int(math.floor(xa))), min(self.w, int(math.ceil(xb)))):
                    self._set(x, y, colour, alpha)

    def polygon(self, points, colour, alpha=255):
        self.polygon_dev(
            [(x * self.scale, y * self.scale) for x, y in points], colour, alpha
        )

    def line(self, a, b, colour, width):
        ax, ay = a[0] * self.scale, a[1] * self.scale
        bx, by = b[0] * self.scale, b[1] * self.scale
        r = width * self.scale / 2.0
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length < 1e-9:
            self.disc(ax, ay, r, colour)
            return
        nx, ny = -dy / length * r, dx / length * r
        self.polygon_dev(
            [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)],
            colour,
        )
        self.disc(ax, ay, r, colour)
        self.disc(bx, by, r, colour)

    def disc(self, cx, cy, r, colour):
        x0, x1 = int(cx - r), int(cx + r) + 1
        y0, y1 = int(cy - r), int(cy + r) + 1
        for y in range(max(0, y0), min(self.h, y1)):
            for x in range(max(0, x0), min(self.w, x1)):
                if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r * r:
                    self._set(x, y, colour)

    def downsample(self, size):
        """Box-filter the supersampled buffer down to `size` square pixels.

        Alpha is averaged too, so the supersampled edges stay smooth instead of
        snapping to a hard boundary.
        """
        scale = self.supersample
        out = bytearray(size * size * 4)
        for y in range(size):
            for x in range(size):
                r = g = b = a = 0
                for sy in range(y * scale, (y + 1) * scale):
                    base = sy * self.w
                    for sx in range(x * scale, (x + 1) * scale):
                        i = (base + sx) * 4
                        r += self.px[i]
                        g += self.px[i + 1]
                        b += self.px[i + 2]
                        a += self.px[i + 3]
                n = scale * scale
                o = (y * size + x) * 4
                out[o] = r // n
                out[o + 1] = g // n
                out[o + 2] = b // n
                out[o + 3] = a // n
        return size, out

    def render(self, size, background=None):
        if background is not None:
            self.polygon_dev(
                [(0, 0), (self.w, 0), (self.w, self.h), (0, self.h)], background
            )
        self.polygon(TOP_FACE, RUST_TOP)
        self.polygon(RIGHT_FACE, RUST_RIGHT)
        self.polygon(LEFT_FACE, RUST_LEFT)
        for a, b in zip(SILHOUETTE, SILHOUETTE[1:] + SILHOUETTE[:1]):
            self.line(a, b, RUST_EDGE, EDGE_W)
        for a, b, col in AXIS_EDGES:
            self.line(a, b, col, AXIS_W)
        self.disc(C[0] * self.scale, C[1] * self.scale, 3.4 * self.scale, INK)
        return self.downsample(size)


def write_png(path, size, rgba):
    """A minimal RGBA PNG: header, IDAT, IEND."""
    raw = bytearray()
    stride = size * 4
    for y in range(size):
        raw.append(0)  # filter type none
        raw += rgba[y * stride : (y + 1) * stride]
    comp = zlib.compress(bytes(raw), 9)

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    # colour type 6 is truecolour with alpha.
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rusty-mark.svg").write_text(mark_svg())
    (OUT / "rusty-icon.svg").write_text(mark_svg(background=INK, pad=6))
    (OUT / "rusty-logo.svg").write_text(logo_svg())
    for size in (512, 256, 128, 64, 32):
        _, rgba = Canvas(size).render(size)
        write_png(OUT / f"rusty-mark-{size}.png", size, rgba)
    _, rgba = Canvas(512).render(512, background=INK)
    write_png(OUT / "rusty-icon-512.png", 512, rgba)
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT}")


if __name__ == "__main__":
    main()
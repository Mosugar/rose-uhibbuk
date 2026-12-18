"""A rose made of one sentence: "I love you", in Arabic."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont, features
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token

HERE = Path(__file__).parent
WORD = "أحبك"                      # "I love you"
W, H, FPS, SECONDS = 1080, 1920, 30, 16
VIEW_H = 1200                      # the rose lives up here
SS = 2                             # supersampling
PI = np.pi


# ---------- the equation of a rose ----------
def rose(bloom, n_theta=1500, n_x=44):
    """One single surface. Every petal comes from mod()."""
    theta = np.linspace(-2 * PI, 15 * PI, n_theta)[:, None]
    x = np.linspace(0, 1, n_x)[None, :]

    # how far each petal opens
    phi = (PI / 2) * np.exp(-theta / (8 * PI)) * bloom

    # cut the spiral into petals
    cut = 1 - np.mod(3.6 * theta, 2 * PI) / PI
    petal = 1 - 0.5 * (1.25 * cut**2 - 0.25) ** 2

    # curl the edge of each petal
    curl = 1.95653 * x**2 * (1.27689 * x - 1) ** 2 * np.sin(phi)

    r = petal * (x * np.sin(phi) + curl * np.cos(phi))
    y = petal * (x * np.cos(phi) - curl * np.sin(phi))
    return np.stack([r * np.sin(theta), y, r * np.cos(theta)], -1)


def rose_words(n_theta=1500, n_x=44):
    """Wrap the words around the petals, same size everywhere."""
    theta = np.linspace(-2 * PI, 15 * PI, n_theta)
    phi = (PI / 2) * np.exp(-theta / (8 * PI))
    arc = np.cumsum(np.sin(phi)) * (theta[1] - theta[0])
    u = np.repeat(arc[:, None] * 5.2, n_x, 1)
    v = np.repeat(np.linspace(0, 12, n_x)[None], n_theta, 0)
    return np.stack([u, v], -1)


# ---------- stem and leaves ----------
def stem_center(s):
    """s = 0 under the flower, s = 1 at the bottom."""
    bend = 0.16 * np.sin(s * 2.6)
    return np.stack([bend, -0.02 - 1.75 * s, 0 * s], -1)


def stem(grow, n=90, m=22):
    s = np.linspace(1, 1 - grow, n)
    a = np.linspace(0, 2 * PI, m)
    ring = np.stack([np.cos(a), 0 * a, np.sin(a)], -1)
    points = stem_center(s)[:, None] + 0.042 * ring[None]
    grid = np.meshgrid(s * 22, a / PI, indexing="ij")
    uv = np.stack(grid, -1)
    return points, uv


def leaf(at, turn, size, n=50, m=24):
    t = np.linspace(0, 1, n)[:, None]
    w = np.linspace(-1, 1, m)[None, :]
    width = 0.30 * np.sin(PI * t**0.8) * (1 - 0.25 * t)
    out = t * np.ones_like(w)
    up = 0.75 * t - 0.62 * t**2 + 0.10 * np.abs(w) * np.sin(PI * t)
    side = w * width
    c, s = np.cos(turn), np.sin(turn)
    p = np.stack([out * c - side * s, up * np.ones_like(w),
                  out * s + side * c], -1)
    uv = np.stack([t * 5.5 * np.ones_like(w),
                   (w * 2.5 + 2.5) * np.ones_like(t)], -1)
    return stem_center(np.array(at)) + size * p, uv


# ---------- the word, as a texture ----------
def word_texture(tw=320, th=188):
    if not features.check("raqm"):     # no Arabic shaping here
        img = Image.open(HERE / "word.png")
        return np.asarray(img, np.float32) / 255
    path = HERE / "fonts/Cairo-ExtraBold.ttf"
    font = ImageFont.truetype(path, 200)
    box = font.getbbox(WORD, direction="rtl")
    size = (box[2] - box[0], box[3] - box[1])
    img = Image.new("L", size)
    pen = ImageDraw.Draw(img)
    pen.text((-box[0], -box[1]), WORD, 255, font, direction="rtl")
    tile = Image.new("L", (tw, th))
    tile.paste(img.resize((tw - 36, th - 24), Image.LANCZOS), (18, 12))
    tile.save(HERE / "word.png")
    return np.asarray(tile, np.float32) / 255


# ---------- a tiny 3D renderer ----------
@njit(fastmath=True, cache=True)
def draw(img, zbuf, P, N, UV, tex, rgb, light, half):
    """Fill every triangle, but only paint where the word is."""
    h, w = zbuf.shape
    th, tw = tex.shape
    n, m = P.shape[:2]
    for i in range(n - 1):
        for j in range(m - 1):
            for k in range(2):
                a = (i, j)
                b = (i + 1, j) if k == 0 else (i + 1, j + 1)
                c = (i + 1, j + 1) if k == 0 else (i, j + 1)
                ax, ay, az = P[a]
                bx, by, bz = P[b]
                cx, cy, cz = P[c]
                area = ((bx - ax) * (cy - ay)
                        - (cx - ax) * (by - ay))
                if abs(area) < 1e-6:
                    continue
                x0 = max(int(min(ax, bx, cx)), 0)
                x1 = min(int(max(ax, bx, cx)) + 1, w - 1)
                y0 = max(int(min(ay, by, cy)), 0)
                y1 = min(int(max(ay, by, cy)) + 1, h - 1)
                # on the back of a petal, un-mirror the word
                du = P[i + 1, j, 0] - P[i, j, 0]
                dv = P[i, j + 1, 1] - P[i, j, 1]
                flip_v = dv < 0
                flip_u = (area < 0) != flip_v
                if half:
                    flip_u = False
                    flip_v = False
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        wb = ((x - ax) * (cy - ay)
                              - (cx - ax) * (y - ay)) / area
                        wc = ((bx - ax) * (y - ay)
                              - (x - ax) * (by - ay)) / area
                        wa = 1 - wb - wc
                        if wa < -1e-4 or wb < -1e-4 or wc < -1e-4:
                            continue
                        z = wa * az + wb * bz + wc * cz
                        if z <= zbuf[y, x]:
                            continue
                        zbuf[y, x] = z
                        u = (wa * UV[a][0] + wb * UV[b][0]
                             + wc * UV[c][0])
                        v = (wa * UV[a][1] + wb * UV[b][1]
                             + wc * UV[c][1])
                        row = np.floor(v)
                        u += 0.5 * (row % 2)   # brick pattern
                        u -= np.floor(u)
                        v -= row
                        if flip_u:
                            u = 1 - u
                        if flip_v:
                            v = 1 - v
                        ink = tex[min(int(v * th), th - 1),
                                  min(int(u * tw), tw - 1)]
                        nx = wa * N[a][0] + wb * N[b][0] + wc * N[c][0]
                        ny = wa * N[a][1] + wb * N[b][1] + wc * N[c][1]
                        nz = wa * N[a][2] + wb * N[b][2] + wc * N[c][2]
                        if nz < 0:
                            nx, ny, nz = -nx, -ny, -nz
                        lit = max(nx * light[0] + ny * light[1]
                                  + nz * light[2], 0.0)
                        shine = lit ** 14 * 0.55
                        edge = row / 11.0
                        shade = 0.40 + 0.75 * lit
                        glow = ink + 0.13 * (1 - ink)
                        for q in range(3):
                            col = (rgb[0, q] * (1 - edge)
                                   + rgb[1, q] * edge)
                            img[y, x, q] = min(
                                (col * shade + shine) * glow * 255, 255)


def normals(P):
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def camera(P, spin, tilt, zoom, look):
    c, s = np.cos(spin), np.sin(spin)
    x = P[..., 0] * c + P[..., 2] * s
    z = -P[..., 0] * s + P[..., 2] * c
    y = P[..., 1] - look
    c, s = np.cos(tilt), np.sin(tilt)
    y, z = y * c - z * s, y * s + z * c
    k = zoom * SS * 5.0 / (5.0 - z)    # perspective
    sx = W * SS / 2 + x * k
    sy = VIEW_H * SS / 2 - y * k
    return np.stack([sx, sy, z], -1), np.stack([x, y, z], -1)


# ---------- the story ----------
PETAL = np.array([[0.62, 0.02, 0.10], [1.00, 0.30, 0.42]])
GREEN = np.array([[0.16, 0.50, 0.24], [0.30, 0.72, 0.36]])
LIGHT = np.array([-0.42, 0.62, 0.66])


def ease(t, a, b):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def scene(t, tex, uv_rose):
    grow = ease(t, -2.2, 0.9)
    bloom = 0.16 + 0.84 * ease(t, 0.1, 4.2)
    size = 0.42 + 0.58 * ease(t, -0.4, 3.0)
    close = ease(t, 6.0, 8.0) - ease(t, 11.0, 13.2)
    spin = 0.75 * t
    tilt = 0.42 + 0.30 * close
    zoom = 345 + 440 * close
    look = -0.36 + 0.72 * close

    img = np.zeros((VIEW_H * SS, W * SS, 3), np.uint8)
    zbuf = np.full(img.shape[:2], -1e9, np.float32)

    def put(P, uv, rgb, half=False):
        screen, world = camera(P, spin, tilt, zoom, look)
        draw(img, zbuf, screen, normals(world), uv, tex, rgb,
             LIGHT / np.linalg.norm(LIGHT), half)

    put(*stem(max(grow, 0.02)), GREEN)
    for at, turn, start in ((0.50, 0.3, -1.0), (0.68, 3.3, -0.5)):
        g = ease(t, start, start + 1.6)
        if g > 0:
            put(*leaf(at, turn, 0.80 * g), GREEN)
    head = rose(bloom) * size
    put(head + stem_center(np.array(1 - grow)), uv_rose, PETAL)
    return cv2.resize(img, (W, VIEW_H), interpolation=cv2.INTER_AREA)


def dust(img, empty, t, tex, seed=7, n=60):
    """Loose words floating up around the flower."""
    rng = np.random.default_rng(seed)
    fade_in = ease(t, 2.5, 5.0)
    for _ in range(n):
        x, y, speed, size, phase = rng.random(5)
        y = (y - t * (0.02 + 0.05 * speed)) % 1
        x = x + 0.02 * np.sin(t * 1.3 + phase * 9)
        w = int(18 + 26 * size)
        h = int(w * 0.58)
        px, py = int(x * (W - w)), int(y * (VIEW_H - h))
        px = min(max(px, 0), W - w)
        twinkle = 0.5 + 0.5 * np.sin(t * 2.2 + phase * 6.28)
        a = fade_in * np.sin(PI * y) * (0.10 + 0.40 * twinkle)
        s = cv2.resize(tex, (w, h), interpolation=cv2.INTER_AREA)
        glow = (s[..., None] * a * np.array([255, 120, 140]))
        spot = img[py:py + h, px:px + w]
        glow *= empty[py:py + h, px:px + w, None]
        spot[:] = cv2.add(spot, glow.astype(np.uint8))


# ---------- the code panel: this very file ----------
COLORS = {
    Token.Keyword: (255, 121, 148), Token.Comment: (112, 120, 138),
    Token.Literal.String: (166, 218, 149),
    Token.Literal.Number: (245, 190, 120),
    Token.Name.Function: (130, 190, 255),
    Token.Name.Decorator: (130, 190, 255),
    Token.Operator: (150, 205, 225),
}
LINE = 37


def code_image(first="# ---------- the equation"):
    lines = Path(__file__).read_text("utf-8").split("\n")
    start = next(i for i, s in enumerate(lines) if s.startswith(first))
    lines = lines[start:start + 112]
    font = ImageFont.truetype(HERE / "fonts/JetBrainsMono-Regular.ttf", 24)
    adv = font.getlength("0")
    img = Image.new("RGB", (W, LINE * (len(lines) + 1)))
    pen = ImageDraw.Draw(img)
    for i in range(len(lines)):
        pen.text((44, i * LINE), f"{start + i + 1:>3}", (70, 76, 92), font)
    row = col = 0
    for kind, text in lex("\n".join(lines), PythonLexer(stripnl=False)):
        color = next((c for k, c in COLORS.items() if kind in k),
                     (222, 226, 235))
        for part in text.splitlines(keepends=True):
            body = part.rstrip("\n")
            pen.text((112 + col * adv, row * LINE), body, color, font)
            col += len(body)
            if part.endswith("\n"):
                row, col = row + 1, 0
    return np.asarray(img)


def main():
    out = HERE / "rose.mp4"
    only = [float(a) for a in sys.argv[1:]]
    tex, uv_rose, code = word_texture(), rose_words(), code_image()
    top, height = 1250, 560            # code window
    fade = np.ones(height)
    fade[:50] = np.linspace(0, 1, 50)
    fade[-170:] = np.linspace(1, 0, 170)
    fade = fade[:, None, None]
    floor = np.clip((VIEW_H - np.arange(VIEW_H)) / 130, 0, 1)
    floor = floor[:, None, None]
    title = Image.new("RGB", (W, 40))
    bold = ImageFont.truetype(HERE / "fonts/JetBrainsMono-Bold.ttf", 25)
    ImageDraw.Draw(title).text((44, 2), "rose.py", (255, 121, 148), bold)

    def frame(t):
        page = np.zeros((H, W, 3), np.uint8)
        view = scene(t, tex, uv_rose)
        empty = view.max(2) < 4
        small = cv2.resize(view, None, fx=0.25, fy=0.25,
                           interpolation=cv2.INTER_AREA)
        halo = cv2.GaussianBlur(small, (0, 0), 9)
        halo = cv2.resize(halo, (W, VIEW_H))
        view = cv2.addWeighted(view, 1.0, halo, 0.55, 0)
        dust(view, empty, t, tex)
        page[:VIEW_H] = (view * floor).astype(np.uint8)
        page[1200:1240] = np.asarray(title)
        y = t / SECONDS * (len(code) - height - 2)
        shift = np.float32([[1, 0, 0], [0, 1, -(y % 1)]])
        crop = code[int(y):int(y) + height + 1]
        crop = cv2.warpAffine(crop, shift, (W, height + 1))[:height]
        page[top:top + height] = (crop * fade).astype(np.uint8)
        return page

    if only:                           # python rose.py 3 8  -> stills
        for t in only:
            Image.fromarray(frame(t)).save(HERE / f"still_{t:g}.png")
        return
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-crf", "17", "-preset", "medium",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    for i in range(FPS * SECONDS):
        ffmpeg.stdin.write(frame(i / FPS).tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print("saved", out)


if __name__ == "__main__":
    main()

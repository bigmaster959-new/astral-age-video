#!/usr/bin/env python3
"""Astral Age: One Minute of Star Magic -- video generator.

Everything in the video is generated here, from scratch, with no
borrowed footage, art, music or characters:

  * visuals: procedural nebula skies, starfields, chrome wireframe
    geometry, glowing rune rings and one original hooded traveller,
    all drawn with numpy + Pillow, frame by frame;
  * audio: a synthesized New Age pad (sine chord stacks, detuned,
    with a soft sparkle arpeggio), written as a WAV with the stdlib.

The program renders 60 seconds of vertical video (1080x1920,
24 fps) and pipes raw frames to ffmpeg, which encodes H.264 and
muxes the pad as AAC. It then builds keyframes.jpg with the exact
commands from the competition RULES.txt.

Run:  python3 generate_video.py [--seconds 60] [--fps 24] [--out DIR]
Requires: numpy, Pillow, ffmpeg on PATH.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw

SEED = 1985
W, H = 540, 960          # render resolution; ffmpeg upscales to 1080x1920
FPS = 24
DURATION = 60
N_SHOTS = 8
SHOT_LEN = DURATION / N_SHOTS   # 7.5 s per shot

# ---------------------------------------------------------------- palettes
# Each shot: (top rgb, bottom rgb, [(nebula rgb, noise scale, strength)],
#             accent rgb, accent2 rgb, glow centre (x, y, rgb, radius, strength))
SHOTS = [
    # 1 Arrival: violet / magenta, chrome ring, traveller on a ridge
    ((10, 4, 26), (38, 10, 48),
     [((150, 60, 200), 22, 0.85), ((255, 90, 160), 34, 0.55), ((80, 40, 160), 16, 0.5)],
     (125, 249, 255), (255, 120, 200), (0.50, 0.30, (190, 110, 255), 420, 0.55)),
    # 2 Chrome: teal / cyan, rotating octahedron
    ((6, 24, 38), (12, 54, 70),
     [((40, 200, 220), 22, 0.8), ((120, 90, 255), 34, 0.5), ((20, 140, 180), 16, 0.5)],
     (90, 240, 255), (180, 120, 255), (0.50, 0.42, (60, 200, 255), 380, 0.5)),
    # 3 Runes: deep indigo, rotating rune ring
    ((12, 10, 40), (40, 18, 74),
     [((90, 80, 255), 22, 0.8), ((200, 60, 220), 34, 0.5), ((60, 220, 255), 18, 0.35)],
     (150, 220, 255), (255, 110, 220), (0.50, 0.45, (120, 100, 255), 400, 0.55)),
    # 4 Gateway: magenta / gold portal
    ((26, 6, 20), (58, 18, 40),
     [((255, 90, 120), 22, 0.8), ((255, 190, 80), 34, 0.55), ((160, 60, 220), 16, 0.45)],
     (255, 210, 120), (255, 110, 170), (0.50, 0.45, (255, 150, 120), 360, 0.6)),
    # 5 Shards: blue / violet, traveller walking through chrome shards
    ((6, 10, 30), (24, 18, 58),
     [((70, 110, 255), 22, 0.8), ((180, 80, 255), 34, 0.5), ((60, 200, 230), 18, 0.4)],
     (140, 220, 255), (200, 130, 255), (0.50, 0.35, (110, 130, 255), 420, 0.5)),
    # 6 Circle: green-teal, rune circle on the ground, light pillar
    ((6, 22, 22), (14, 48, 40),
     [((60, 255, 200), 22, 0.75), ((120, 140, 255), 34, 0.5), ((255, 220, 120), 18, 0.3)],
     (110, 255, 210), (160, 220, 255), (0.50, 0.55, (80, 255, 200), 380, 0.5)),
    # 7 Vista: orange / pink, ringed planet, traveller small on a ridge
    ((30, 10, 24), (64, 26, 40),
     [((255, 130, 90), 22, 0.8), ((255, 80, 160), 34, 0.5), ((255, 210, 130), 18, 0.4)],
     (255, 200, 130), (255, 120, 180), (0.62, 0.28, (255, 170, 120), 380, 0.55)),
    # 8 Return: same violet / magenta as shot 1, traveller faces camera
    ((10, 4, 26), (38, 10, 48),
     [((150, 60, 200), 22, 0.85), ((255, 90, 160), 34, 0.55), ((80, 40, 160), 16, 0.5)],
     (125, 249, 255), (255, 120, 200), (0.50, 0.30, (190, 110, 255), 420, 0.55)),
]

CLOAK = (60, 40, 104)        # deep violet cloak, identical in every shot
CLOAK_EDGE = (96, 70, 150)
TRIM_GOLD = (232, 196, 110)
ORB = (140, 245, 255)
EYE = (160, 250, 255)


def make_rng():
    return np.random.default_rng(SEED)


# ------------------------------------------------------------------- nebula
def nebula(rng, shot):
    """One precomputed background (H, W, 3) uint8 for a shot.
    Soft airbrushed clouds: very low-res noise, bicubic upscaled and
    blurred, so the sky reads as smooth 80s airbrush, not gravel."""
    from PIL import ImageFilter
    top, bot, layers, _a, _b, glow = shot
    img = np.zeros((H, W, 3), dtype=np.float32)
    t = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    top_a = np.array(top, dtype=np.float32)
    bot_a = np.array(bot, dtype=np.float32)
    img += top_a[None, None, :] * (1.0 - t) + bot_a[None, None, :] * t
    for color, scale, strength in layers:
        lw, lh = max(3, W // scale), max(3, H // scale)
        n = rng.random((lh, lw)).astype(np.float32)
        n_img = Image.fromarray((n * 255).astype(np.uint8)).resize(
            (W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(14))
        n = np.asarray(n_img, dtype=np.float32) / 255.0
        n = np.clip((n - 0.38) * 1.7, 0.0, 1.0) ** 1.3
        c = np.array(color, dtype=np.float32)
        img += n[..., None] * c[None, None, :] * strength
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy, gcol, grad, gstr = glow
    d = np.sqrt((xx - gx * W) ** 2 + (yy - gy * H) ** 2) / grad
    g = np.clip(1.0 - d, 0.0, 1.0) ** 2
    img += g[..., None] * np.array(gcol, dtype=np.float32)[None, None, :] * gstr
    # two extra soft colour blobs for an airbrushed wash
    for (bx, by, br, bcol, bstr) in (
            (0.22, 0.62, 300, layers[0][0], 0.35),
            (0.82, 0.22, 260, layers[1][0], 0.30)):
        d2 = np.sqrt((xx - bx * W) ** 2 + (yy - by * H) ** 2) / br
        g2 = np.clip(1.0 - d2, 0.0, 1.0) ** 2
        img += g2[..., None] * np.array(bcol, dtype=np.float32)[None, None, :] * bstr
    return np.clip(img, 0, 255).astype(np.uint8)


def make_stars(rng, count=260):
    """Starfield: positions, size, brightness, twinkle speed/phase."""
    return {
        "x": rng.integers(4, W - 4, size=count),
        "y": rng.integers(4, H - 60, size=count),
        "r": rng.integers(1, 4, size=count),
        "base": rng.uniform(160, 255, size=count),
        "speed": rng.uniform(0.15, 1.2, size=count),
        "phase": rng.uniform(0, 2 * math.pi, size=count),
    }


def add_stars(arr, stars, t):
    """Add twinkling stars into a uint8 (H, W, 3) array, in place."""
    b = stars["base"] * (0.6 + 0.4 * np.sin(
        2 * math.pi * stars["speed"] * t + stars["phase"]))
    b = np.clip(b, 0, 255).astype(np.uint8)
    xs, ys = stars["x"], stars["y"]
    cur = arr[ys, xs]
    arr[ys, xs] = np.maximum(cur, b[:, None])
    big = stars["r"] > 1
    if np.any(big):
        xb, yb, bb = xs[big], ys[big], b[big]
        arr[yb, np.clip(xb + 1, 0, W - 1)] = np.maximum(
            arr[yb, np.clip(xb + 1, 0, W - 1)], (bb * 0.55).astype(np.uint8)[:, None])
        arr[np.clip(yb + 1, 0, H - 1), xb] = np.maximum(
            arr[np.clip(yb + 1, 0, H - 1), xb], (bb * 0.55).astype(np.uint8)[:, None])


def vignette():
    """Radial darkening mask, float32 (H, W) in [0.55, 1]."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W / 2) / (W / 2)
    dy = (yy - H / 2) / (H / 2)
    d = np.sqrt(dx * dx + dy * dy)
    return (1.0 - 0.45 * np.clip(d - 0.55, 0, 1) ** 2).astype(np.float32)


# -------------------------------------------------------------------- audio
CHORDS = [
    [130.81, 164.81, 196.00, 246.94, 293.66],   # Cmaj9
    [110.00, 130.81, 164.81, 196.00, 246.94],   # Am9
    [87.31, 110.00, 130.81, 164.81, 196.00],    # Fmaj9
    [98.00, 123.47, 146.83, 185.00, 220.00],    # Gadd9
]
PENTA = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25]


def make_pad(path, duration=DURATION, sr=44100):
    """Synthesize the New Age pad: detuned sine chord stacks + sparkle."""
    rng = np.random.default_rng(SEED + 7)
    total = int(duration * sr)
    mix = np.zeros(total, dtype=np.float64)
    chord_len = duration / len(CHORDS)
    fade = 2.0  # crossfade seconds
    for ci, freqs in enumerate(CHORDS):
        start = int(max(0, ci * chord_len - fade) * sr)
        end = int(min(duration, (ci + 1) * chord_len + fade) * sr)
        tt = np.arange(end - start, dtype=np.float64) / sr
        seg = np.zeros(end - start, dtype=np.float64)
        for f in freqs:
            for det in (-1.0, 1.0):
                seg += 0.16 * np.sin(2 * math.pi * f * (1 + det * 0.0016) * tt)
            seg += 0.05 * np.sin(2 * math.pi * f * 2.0 * tt)      # octave shimmer
            seg += 0.03 * np.sin(2 * math.pi * f * 3.0 * tt)
        seg += 0.10 * np.sin(2 * math.pi * freqs[0] / 2 * tt)     # sub root
        # attack / release envelope inside the segment
        env = np.ones_like(seg)
        a = int(2.0 * sr)
        env[:a] = np.linspace(0, 1, a) ** 1.5
        env[-a:] = np.linspace(1, 0, a) ** 1.5
        mix[start:end] += seg * env
    # slow breathing LFO over the whole pad
    t_all = np.arange(total, dtype=np.float64) / sr
    mix *= 0.92 + 0.08 * np.sin(2 * math.pi * 0.05 * t_all)
    # sparse sparkle arpeggio, pentatonic, exponential decay
    n_notes = 46
    for _ in range(n_notes):
        at = rng.uniform(1.0, duration - 3.0)
        f = rng.choice(PENTA) * rng.choice([1.0, 2.0])
        s0 = int(at * sr)
        ln = int(1.8 * sr)
        if s0 + ln > total:
            continue
        tt = np.arange(ln, dtype=np.float64) / sr
        note = 0.10 * np.sin(2 * math.pi * f * tt) * np.exp(-tt * 2.2)
        mix[s0:s0 + ln] += note
    peak = np.max(np.abs(mix))
    mix = (mix / peak * 0.85) if peak > 0 else mix
    pcm = (mix * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.repeat(pcm[:, None], 2, axis=1).tobytes())
    return path

# ------------------------------------------------------- chrome wireframes
OCT_VERTS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
OCT_EDGES = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4), (1, 5),
             (2, 4), (2, 5), (3, 4), (3, 5)]
TET_VERTS = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
TET_EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def project(verts, ax, ay, focal, cx, cy, scale):
    """Rotate (Y then X), perspective-project to 2D points."""
    ca, sa = math.cos(ay), math.sin(ay)
    cb, sb = math.cos(ax), math.sin(ax)
    out = []
    for x, y, z in verts:
        x1 = x * ca + z * sa
        z1 = -x * sa + z * ca
        y1 = y * cb - z1 * sb
        z2 = y * sb + z1 * cb
        f = focal / (focal + z2)
        out.append((cx + x1 * f * scale, cy + y1 * f * scale))
    return out


def draw_wire(d, verts, edges, ax, ay, cx, cy, scale, glow, core):
    pts = project(verts, ax, ay, 3.0, cx, cy, scale)
    for a, b in edges:
        x0, y0 = pts[a]
        x1, y1 = pts[b]
        d.line([x0, y0, x1, y1], fill=glow, width=7)
    for a, b in edges:
        x0, y0 = pts[a]
        x1, y1 = pts[b]
        d.line([x0, y0, x1, y1], fill=core, width=3)
    for x, y in pts:
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=core)


# -------------------------------------------------------------------- runes
# Eight original glyphs, each a list of segments in a 0..1 box.
RUNES = [
    [((0.5, 0.08), (0.5, 0.92)), ((0.5, 0.32), (0.88, 0.12)), ((0.5, 0.52), (0.88, 0.72))],
    [((0.15, 0.15), (0.85, 0.15)), ((0.5, 0.15), (0.5, 0.85)), ((0.15, 0.85), (0.85, 0.85))],
    [((0.5, 0.08), (0.5, 0.92)), ((0.5, 0.30), (0.15, 0.55)), ((0.5, 0.30), (0.85, 0.55))],
    [((0.2, 0.12), (0.8, 0.88)), ((0.8, 0.12), (0.2, 0.88)), ((0.5, 0.38), (0.5, 0.62))],
    [((0.5, 0.08), (0.85, 0.5)), ((0.85, 0.5), (0.5, 0.92)), ((0.5, 0.92), (0.15, 0.5)),
     ((0.15, 0.5), (0.5, 0.08))],
    [((0.2, 0.85), (0.5, 0.15)), ((0.5, 0.15), (0.8, 0.85)), ((0.32, 0.5), (0.68, 0.5))],
    [((0.5, 0.1), (0.5, 0.9)), ((0.15, 0.35), (0.85, 0.35)), ((0.15, 0.65), (0.85, 0.65))],
    [((0.15, 0.2), (0.85, 0.2)), ((0.85, 0.2), (0.5, 0.9)), ((0.5, 0.9), (0.15, 0.2)),
     ((0.32, 0.5), (0.68, 0.5))],
]


def draw_rune(d, glyph, cx, cy, size, angle, glow, core):
    """Draw one glyph centred at (cx, cy), rotated by angle (radians)."""
    ca, sa = math.cos(angle), math.sin(angle)
    for (x0, y0), (x1, y1) in glyph:
        pts = []
        for x, y in ((x0, y0), (x1, y1)):
            dx, dy = (x - 0.5) * size, (y - 0.5) * size
            pts.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
        d.line(pts, fill=glow, width=5)
    for (x0, y0), (x1, y1) in glyph:
        pts = []
        for x, y in ((x0, y0), (x1, y1)):
            dx, dy = (x - 0.5) * size, (y - 0.5) * size
            pts.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
        d.line(pts, fill=core, width=2)


def draw_rune_ring(d, t, cx, cy, rx, ry, count, size, glow, core, spin=0.12):
    for i in range(count):
        a = 2 * math.pi * i / count + t * spin
        x = cx + rx * math.cos(a)
        y = cy + ry * math.sin(a)
        draw_rune(d, RUNES[i % len(RUNES)], x, y, size, a + math.pi / 2, glow, core)


# -------------------------------------------------------------- the traveller
def draw_traveller(d, cx, base_y, h, facing="back", eyes=False):
    """One original hooded traveller. Same cloak, staff and proportions
    in every shot, so the first shot and the last are recognisably the
    same person. facing: 'back' (hood solid) or 'front' (face shadow
    with glowing eyes)."""
    u = h / 100.0
    # soft halo behind the traveller so the silhouette separates from the sky
    for r, a in ((40, 18), (30, 30), (20, 45)):
        d.ellipse([cx - r * u, base_y - 62 * u - r * u,
                   cx + r * u, base_y - 62 * u + r * u], fill=ORB + (a,))
    # cloak: softly rounded hood, shoulders, flowing hem
    poly = [
        (cx, base_y - 96 * u),
        (cx + 7 * u, base_y - 93 * u),
        (cx + 13 * u, base_y - 84 * u),
        (cx + 17 * u, base_y - 72 * u),
        (cx + 20 * u, base_y - 45 * u),
        (cx + 22 * u, base_y),
        (cx + 11 * u, base_y - 3 * u),
        (cx, base_y),
        (cx - 11 * u, base_y - 3 * u),
        (cx - 22 * u, base_y - 4 * u),
        (cx - 20 * u, base_y - 45 * u),
        (cx - 17 * u, base_y - 72 * u),
        (cx - 13 * u, base_y - 84 * u),
        (cx - 7 * u, base_y - 93 * u),
    ]
    d.polygon(poly, fill=CLOAK + (255,))
    # shading: light wash down the left, shadow down the right
    d.polygon([(cx - 2 * u, base_y - 96 * u), (cx - 12 * u, base_y - 80 * u),
               (cx - 17 * u, base_y - 40 * u), (cx - 18 * u, base_y),
               (cx - 8 * u, base_y - 2 * u), (cx - 6 * u, base_y - 40 * u)],
              fill=(150, 115, 210, 46))
    d.polygon([(cx + 4 * u, base_y - 94 * u), (cx + 14 * u, base_y - 78 * u),
               (cx + 19 * u, base_y - 40 * u), (cx + 20 * u, base_y),
               (cx + 9 * u, base_y - 2 * u), (cx + 7 * u, base_y - 40 * u)],
              fill=(18, 8, 38, 70))
    d.line(poly + [poly[0]], fill=CLOAK_EDGE + (255,), width=2)
    # gold trim across the cloak
    d.line([(cx - 19 * u, base_y - 34 * u), (cx + 19 * u, base_y - 34 * u)],
           fill=TRIM_GOLD + (220,), width=2)
    # hood shadow / face
    if facing == "front":
        d.ellipse([cx - 6 * u, base_y - 94 * u, cx + 6 * u, base_y - 78 * u],
                  fill=(4, 2, 10, 255))
        d.arc([cx - 6 * u, base_y - 94 * u, cx + 6 * u, base_y - 78 * u],
              start=200, end=340, fill=CLOAK_EDGE + (200,), width=2)
        if eyes:
            for ex in (cx - 2.4 * u, cx + 2.4 * u):
                d.ellipse([ex - 1.1 * u, base_y - 87.5 * u,
                           ex + 1.1 * u, base_y - 85.3 * u], fill=EYE + (255,))
    else:
        d.ellipse([cx - 5 * u, base_y - 92 * u, cx + 5 * u, base_y - 80 * u],
                  fill=(12, 6, 24, 255))
        d.arc([cx - 5 * u, base_y - 92 * u, cx + 5 * u, base_y - 80 * u],
              start=200, end=340, fill=CLOAK_EDGE + (170,), width=2)
    # staff with glowing orb, held at the right side
    sx = cx + 30 * u
    d.line([(sx, base_y), (sx, base_y - 98 * u)], fill=(196, 152, 62, 255), width=3)
    for r, a in ((17, 55), (12, 105), (8, 165)):
        d.ellipse([sx - r * u, base_y - 104 * u - r * u,
                   sx + r * u, base_y - 104 * u + r * u], fill=ORB + (a,))
    d.ellipse([sx - 4.5 * u, base_y - 108.5 * u, sx + 4.5 * u, base_y - 99.5 * u],
              fill=(235, 255, 255, 255))
    # rim light on the light side
    d.line([(cx, base_y - 96 * u), (cx - 7 * u, base_y - 93 * u),
            (cx - 13 * u, base_y - 84 * u), (cx - 17 * u, base_y - 72 * u),
            (cx - 20 * u, base_y - 45 * u), (cx - 22 * u, base_y)],
           fill=(125, 249, 255, 200), width=2)


def draw_ridge(d, rng, y_base, amp=16):
    """Dark jagged ridge along the bottom of the frame."""
    pts = [(0, H)]
    x = 0
    while x < W:
        pts.append((x, y_base + rng.uniform(-amp, amp)))
        x += rng.uniform(30, 70)
    pts.append((W, y_base + rng.uniform(-amp, amp)))
    pts.append((W, H))
    d.polygon(pts, fill=(6, 4, 14, 255))


def ring_glow(d, cx, cy, rx, ry, color, width=3, alpha=200):
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
              outline=color + (alpha,), width=width)

# -------------------------------------------------------------------- shots
def tilted_ellipse_points(cx, cy, rx, ry, tilt, n=72):
    pts = []
    for i in range(n + 1):
        a = 2 * math.pi * i / n
        x = rx * math.cos(a)
        y = ry * math.sin(a)
        pts.append((cx + x * math.cos(tilt) - y * math.sin(tilt),
                    cy + x * math.sin(tilt) + y * math.cos(tilt)))
    return pts


def draw_tilted_ring(d, cx, cy, rx, ry, tilt, glow, core):
    pts = tilted_ellipse_points(cx, cy, rx, ry, tilt)
    d.line(pts, fill=glow, width=6, joint="curve")
    d.line(pts, fill=core, width=2, joint="curve")


def make_ridge_points(rng, y_base, amp=16):
    pts = [(0, H)]
    x = 0
    while x < W:
        pts.append((x, y_base + rng.uniform(-amp, amp)))
        x += rng.uniform(30, 70)
    pts.append((W, y_base + rng.uniform(-amp, amp)))
    pts.append((W, H))
    return pts


def particles(d, rng_state, t, cx, cy, spread, count, color, rise=40):
    """Rising sparkle dots, deterministic in t."""
    rng = np.random.default_rng(SEED + 31 + int(cx))
    xs = rng.uniform(cx - spread, cx + spread, size=count)
    y0 = rng.uniform(cy - 40, cy + 160, size=count)
    sp = rng.uniform(15, rise, size=count)
    ph = rng.uniform(0, 2 * math.pi, size=count)
    for i in range(count):
        y = cy + 160 - ((y0[i] - cy - 160 + t * sp[i]) % 220)
        a = int(120 + 100 * math.sin(2 * math.pi * 0.7 * t + ph[i]))
        r = 2 if i % 5 == 0 else 1
        d.ellipse([xs[i] - r, y - r, xs[i] + r, y + r],
                  fill=color + (max(0, min(255, a)),))


def draw_shot(d, shot, lt, props):
    """Draw shot-specific elements onto the RGBA overlay draw `d`.
    lt: seconds inside the shot (0..7.5). props: per-shot precomputed data."""
    accent = SHOTS[shot][3]
    accent2 = SHOTS[shot][4]
    glow = accent + (110,)
    core = (235, 245, 255, 235)
    if shot == 0:
        # Arrival: big tilted chrome ring + traveller on a ridge
        draw_tilted_ring(d, 270, 300, 205 + 4 * math.sin(lt * 0.5), 78, -0.35,
                         glow, core)
        draw_tilted_ring(d, 270, 300, 185, 68, -0.35, accent2 + (50,), core)
        d.polygon(props["ridge"], fill=(6, 4, 14, 255))
        draw_traveller(d, 270, 880, 300, facing="back")
        particles(d, None, lt, 270, 500, 200, 26, accent)
    elif shot == 1:
        # Chrome: rotating octahedron + orbiting tetrahedron + rays
        draw_wire(d, OCT_VERTS, OCT_EDGES, lt * 0.5, lt * 0.7, 270, 430, 130,
                  glow, core)
        ox = 270 + 205 * math.cos(lt * 0.6)
        oy = 430 + 65 * math.sin(lt * 0.6)
        draw_wire(d, TET_VERTS, TET_EDGES, lt * 1.1, lt * 0.9, ox, oy, 40,
                  accent2 + (70,), core)
        for k in range(6):
            a = lt * 0.25 + k * math.pi / 3
            d.polygon([(270, 430),
                       (270 + 420 * math.cos(a - 0.06), 430 + 420 * math.sin(a - 0.06)),
                       (270 + 420 * math.cos(a + 0.06), 430 + 420 * math.sin(a + 0.06))],
                      fill=accent + (14,))
        d.polygon(props["ridge"], fill=(5, 8, 16, 255))
    elif shot == 2:
        # Runes: rotating rune ring + central sigil
        draw_rune_ring(d, lt, 270, 430, 200, 122, 8, 54, glow, core, spin=0.12)
        d.ellipse([270 - 78, 430 - 78, 270 + 78, 430 + 78],
                  outline=accent2 + (150,), width=3)
        for k in range(8):
            a = k * math.pi / 4 + lt * 0.1
            x0 = 270 + 20 * math.cos(a)
            y0 = 430 + 20 * math.sin(a)
            x1 = 270 + 72 * math.cos(a)
            y1 = 430 + 72 * math.sin(a)
            d.line([x0, y0, x1, y1], fill=core, width=2)
        d.ellipse([270 - 14, 430 - 14, 270 + 14, 430 + 14], fill=core)
        particles(d, None, lt, 270, 430, 190, 30, accent2)
        d.polygon(props["ridge"], fill=(6, 4, 16, 255))
    elif shot == 3:
        # Gateway: expanding concentric portal rings + beams
        for k in range(5):
            r = (55 + k * 30 + lt * 14) % 210 + 20
            a = max(20, 200 - k * 35)
            d.ellipse([270 - r, 430 - r * 0.62, 270 + r, 430 + r * 0.62],
                      outline=accent + (a,), width=3)
        d.ellipse([270 - 52, 430 - 32, 270 + 52, 430 + 32],
                  fill=(255, 240, 200, 220))
        d.ellipse([270 - 30, 430 - 18, 270 + 30, 430 + 18],
                  fill=(255, 255, 255, 255))
        for k in range(8):
            a = k * math.pi / 4 + 0.3
            d.polygon([(270, 430),
                       (270 + 460 * math.cos(a - 0.03), 430 + 460 * math.sin(a - 0.03)),
                       (270 + 460 * math.cos(a + 0.03), 430 + 460 * math.sin(a + 0.03))],
                      fill=accent2 + (16,))
        d.polygon(props["ridge"], fill=(10, 4, 10, 255))
    elif shot == 4:
        # Shards: traveller walks through drifting chrome shards + mist
        prog = lt / SHOT_LEN
        cx = W * (0.26 + 0.48 * prog)
        sway = 4 * math.sin(lt * 2.0)
        d.polygon(props["ridge"], fill=(5, 6, 16, 255))
        for k in range(7):
            sx = (60 + k * 68 + lt * (8 + k * 3)) % (W + 80) - 40
            sy = 300 + 90 * math.sin(k * 1.7 + lt * 0.4)
            s = 26 + (k % 3) * 12
            ang = lt * (0.3 + 0.1 * k)
            pts = []
            for vx, vy in ((0, -1), (0.7, 0.3), (-0.4, 0.8)):
                pts.append((sx + (vx * math.cos(ang) - vy * math.sin(ang)) * s,
                            sy + (vx * math.sin(ang) + vy * math.cos(ang)) * s))
            d.polygon(pts, outline=accent + (225,), width=3)
            d.polygon(pts, fill=accent + (48,))
        for my in (820, 860, 900):
            d.ellipse([40, my, W - 40, my + 26], fill=accent + (38,))
        draw_traveller(d, cx + sway, 880, 300, facing="back")
    elif shot == 5:
        # Circle: rune circle on the ground, traveller inside, light pillar
        for k in range(10):
            a = 2 * math.pi * k / 10 + lt * 0.05
            x = 270 + 200 * math.cos(a)
            y = 700 + 68 * math.sin(a)
            draw_rune(d, RUNES[k % len(RUNES)], x, y, 34, a, glow, core)
        pts = tilted_ellipse_points(270, 700, 200, 68, 0.0)
        d.line(pts, fill=accent + (160,), width=3, joint="curve")
        for yy in range(200, 700, 14):
            a = int(70 * (1 - (700 - yy) / 500))
            d.rectangle([270 - 34, yy, 270 + 34, yy + 14],
                        fill=accent + (max(0, a),))
        d.polygon(props["ridge"], fill=(5, 10, 10, 255))
        draw_traveller(d, 270, 700, 260, facing="back")
    elif shot == 6:
        # Vista: ringed planet + traveller small on a ridge + shooting star
        d.ellipse([330 - 92, 260 - 92, 330 + 92, 260 + 92],
                  fill=(255, 175, 120, 255))
        d.ellipse([330 - 60, 260 - 92, 330 + 92, 260 + 40],
                  fill=(255, 140, 90, 90))
        draw_tilted_ring(d, 330, 260, 150, 34, -0.30, glow, core)
        sp = lt / SHOT_LEN
        hx = 60 + sp * 380
        hy = 110 + sp * 150
        for k in range(8):
            a = max(0, 220 - k * 26)
            d.line([hx - k * 12, hy - k * 5, hx - (k + 1) * 12, hy - (k + 1) * 5],
                   fill=(255, 255, 255, a), width=2)
        d.polygon(props["ridge"], fill=(8, 5, 12, 255))
        draw_traveller(d, 140, 880, 170, facing="back")
    else:
        # Return: traveller faces camera, glowing eyes, halo ring
        pulse = 150 + 8 * math.sin(lt * 1.2)
        draw_tilted_ring(d, 270, 400, pulse, 52, -0.18, glow, core)
        d.polygon(props["ridge"], fill=(6, 4, 14, 255))
        draw_traveller(d, 270, 860, 420, facing="front", eyes=True)
        particles(d, None, lt, 270, 420, 210, 30, accent)


# ------------------------------------------------------------------ envelope
def envelope(t, duration):
    env = 1.0
    if t < 0.5:
        env = min(env, t / 0.5)
    if t > duration - 0.5:
        env = min(env, (duration - t) / 0.5)
    for b in range(1, N_SHOTS):
        bd = b * SHOT_LEN
        dd = abs(t - bd)
        if dd < 0.3:
            env = min(env, 0.3 + 0.7 * (0.5 - 0.5 * math.cos(math.pi * dd / 0.3)))
    return max(0.0, env)


# ---------------------------------------------------------------------- main
def render(out_dir, seconds=DURATION, fps=FPS):
    if shutil.which("ffmpeg") is None:
        print("error: ffmpeg is required on PATH to encode video.mp4",
              file=sys.stderr)
        sys.exit(2)
    os.makedirs(out_dir, exist_ok=True)
    rng = make_rng()
    print(f"rendering {seconds}s at {fps} fps ({W}x{H} -> 1080x1920) ...")
    backgrounds = [nebula(rng, SHOTS[s]) for s in range(N_SHOTS)]
    starfields = [make_stars(rng) for _ in range(N_SHOTS)]
    props = []
    for s in range(N_SHOTS):
        props.append({"ridge": make_ridge_points(rng, 880 if s != 5 else 700)})
    vig = vignette()
    tmp = tempfile.mkdtemp(prefix="astral-age-")
    wav_path = os.path.join(tmp, "pad.wav")
    make_pad(wav_path, duration=seconds)
    video_path = os.path.join(out_dir, "video.mp4")

    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "pipe:0",
           "-i", wav_path,
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium",
           "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", "-shortest", video_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = int(seconds * fps)
    try:
        for i in range(total):
            t = i / fps
            shot = min(int(t // SHOT_LEN), N_SHOTS - 1)
            lt = t - shot * SHOT_LEN
            arr = backgrounds[shot].copy()
            add_stars(arr, starfields[shot], t)
            img = Image.fromarray(arr)
            overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(overlay)
            draw_shot(d, shot, lt, props[shot])
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
            frame = np.asarray(img, dtype=np.float32)
            frame *= vig[..., None] * envelope(t, seconds)
            proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
            if i % 240 == 0:
                print(f"  frame {i}/{total} ({t:.1f}s, shot {shot + 1})")
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        print("error: ffmpeg failed", file=sys.stderr)
        sys.exit(3)
    print(f"wrote {video_path}")

    # keyframes.jpg with the exact commands from RULES.txt
    work = os.path.join(tmp, "sheet")
    os.makedirs(work)
    shutil.copyfile(video_path, os.path.join(work, "video.mp4"))
    dur = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", os.path.join(work, "video.mp4")],
        text=True).strip()
    dsec = float(dur)
    for i in range(8):
        tt = (i + 0.5) * dsec / 8
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{tt:.3f}",
             "-i", os.path.join(work, "video.mp4"), "-frames:v", "1",
             "-vf", "scale=248:441:force_original_aspect_ratio=decrease,"
                    "pad=248:441:(ow-iw)/2:(oh-ih)/2:black",
             os.path.join(work, f"still-{i}.png")], check=True)
    sheet = os.path.join(out_dir, "keyframes.jpg")
    q = "3"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", os.path.join(work, "still-%d.png"),
         "-vf", "tile=4x2:padding=4:color=black", "-frames:v", "1",
         "-q:v", q, sheet], check=True)
    if os.path.getsize(sheet) > 1_048_576:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", os.path.join(work, "still-%d.png"),
             "-vf", "tile=4x2:padding=4:color=black", "-frames:v", "1",
             "-q:v", "8", sheet], check=True)
    print(f"wrote {sheet} ({os.path.getsize(sheet)} bytes)")
    shutil.rmtree(tmp, ignore_errors=True)
    print("done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=DURATION)
    ap.add_argument("--fps", type=int, default=FPS)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    render(args.out, seconds=args.seconds, fps=args.fps)

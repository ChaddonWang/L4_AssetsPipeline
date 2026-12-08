"""Procedural example assets. These are labelled samples, never AI results."""
from pathlib import Path
import math
import numpy as np


def cloth_mesh(steps=32, variation=0):
    vertices, faces = [], []
    for i in range(steps + 1):
        for j in range(steps + 1):
            x, z = (i / steps - .5) * 2.6, (j / steps - .5) * 2.6
            r = max(abs(x), abs(z))
            drop = max(0, r - .48)
            y = .75 - drop * .9 + .065 * math.sin(x * 16 + variation) * math.sin(z * 11) * min(1, drop * 4 + .1)
            xx = x + .04 * math.sin(z * 15) * drop
            zz = z + .05 * math.sin(x * 12) * drop
            vertices.append((xx, y, zz))
    for i in range(steps):
        for j in range(steps):
            a = i * (steps + 1) + j
            b = a + steps + 1
            faces.extend([(a, b, a + 1), (a + 1, b, b + 1)])
    return np.array(vertices), np.array(faces)


def write_obj(path, variation=0):
    v, f = cloth_mesh(40, variation)
    lines = ["# 1011USD procedural demo cloth. Units: meters."]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in f]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def draw_sample(path, variation=0):
    from PIL import Image, ImageDraw, ImageFont
    size = 600
    im = Image.new("RGB", (size, size), "#292b2d")
    d = ImageDraw.Draw(im)
    for y in range(size):
        t = y / size
        c = int(46 - 14 * t)
        d.line([(0, y), (size, y)], fill=(c, c + 2, c + 3))
    d.ellipse((95, 375, 525, 480), fill="#232426")
    v, f = cloth_mesh(50, variation)
    yaw, pitch = -.62 + variation * .14, .48
    rotation = np.array([[math.cos(yaw), 0, -math.sin(yaw)], [0, 1, 0], [math.sin(yaw), 0, math.cos(yaw)]])
    v = v @ rotation.T
    projected = np.column_stack((v[:, 0] * 140 + 300, (-v[:, 1] * math.cos(pitch) + v[:, 2] * math.sin(pitch)) * 140 + 315))
    depths = v[:, 2] * math.cos(pitch) + v[:, 1] * math.sin(pitch)
    for index in np.argsort(depths[f].mean(axis=1))[::-1]:
        face = f[index]
        norm = np.cross(v[face[1]] - v[face[0]], v[face[2]] - v[face[0]])
        norm = norm / (np.linalg.norm(norm) + 1e-9)
        light = .58 + .35 * abs(float(norm @ np.array([-.4, .85, -.3])))
        base = (194, 122, 83) if variation == 0 else (166, 133, 99)
        color = tuple(int(c * light) for c in base)
        d.polygon([tuple(p) for p in projected[face]], fill=color)
    # Sparse weave lines make the sample's material legible.
    for i in range(0, 51, 2):
        pts = projected[i * 51:(i + 1) * 51]
        d.line([tuple(p) for p in pts], fill=(135, 89, 65), width=1)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 12) if Path(font_path).exists() else ImageFont.load_default()
    d.text((24, 25), "1011USD / MATERIAL STUDY", fill="#9b9b97", font=font)
    d.text((24, 557), "PROCEDURAL SAMPLE  /  LINEN", fill="#b6a395", font=font)
    im.save(path)


def ensure_samples():
    import os
    bundled = Path(__file__).parent / "resources"
    names = ("linen_front.png", "linen_angle.jpg", "linen_sample.obj")
    if all((bundled / name).is_file() for name in names):
        return [bundled / name for name in names[:2]], bundled / names[2]
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "1011usd" / "samples-v1"
    root.mkdir(parents=True, exist_ok=True)
    images = [root / "linen_front.png", root / "linen_angle.jpg"]
    model = root / "linen_sample.obj"
    for i, path in enumerate(images):
        if not path.exists():
            draw_sample(path, i)
    if not model.exists():
        write_obj(model)
    return images, model

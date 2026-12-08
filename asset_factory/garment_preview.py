"""Four views of the exported garment including the inside of the cloth openings."""
import numpy as np
from PIL import Image, ImageDraw
import trimesh


def render(path, points, faces, face_colors, pockets):
    mesh = trimesh.Trimesh(points, faces, process=False)
    normals = mesh.vertex_normals[faces].mean(axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-9)
    canvas = Image.new("RGB", (1024, 960), "#e7e4df")
    for i, (title, eye) in enumerate((("FRONT", [0, 0, 1]), ("BACK", [0, 0, -1]),
                                      ("SIDE", [1, 0, 0]), ("THREE QUARTER", [.72, .28, 1]))):
        front = np.asarray(eye) / np.linalg.norm(eye)
        right = np.cross([0., 1., 0.], front)
        right /= np.linalg.norm(right)
        up = np.cross(front, right)
        projection = points @ np.array([right, -up, front]).T
        xy = projection[:, :2]
        span = np.ptp(xy, axis=0)
        xy = ((xy - (xy.max(0) + xy.min(0)) / 2) * min(456/span[0], 404/span[1]) + [256, 247]) * 2
        tri = xy[faces].round().astype(int)
        light = front*.65 + up*.65 - right*.4
        light /= np.linalg.norm(light)
        inside = mesh.face_normals @ front < 0
        diffuse = np.maximum(0, (normals @ light) * np.where(inside, -1, 1))
        shade = (.52 + .46*diffuse) * np.where(inside, .68, 1.) * np.where(pockets, .94, 1.)
        colors = (face_colors * shade[:, None]).clip(0, 255).astype('uint8')
        tile = Image.new("RGB", (1024, 960), "#e7e4df")
        draw = ImageDraw.Draw(tile)
        for f in np.argsort(projection[faces, 2].mean(axis=1)):
            draw.polygon(tri[f].ravel().tolist(), fill=tuple(colors[f]))
        tile = tile.resize((512, 480), Image.Resampling.LANCZOS)
        ImageDraw.Draw(tile).text((18, 12), title, fill="#373936")
        canvas.paste(tile, ((i % 2)*512, (i // 2)*480))
    canvas.save(path)

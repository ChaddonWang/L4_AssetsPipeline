"""Depth-tested orthographic sheets from the same triangles and tiled colors as the USD."""
import numpy as np
from PIL import Image, ImageDraw
from trimesh.transformations import euler_matrix


def rgb(mat):
    return np.frombuffer(bytes.fromhex(mat["color"][1:]), dtype=np.uint8)


def color_map(mat):
    if mat["finish"] in ("plain", "stone", "lacquer"):
        return None
    y, x = np.mgrid[:256, :256] * (2 * np.pi / 256)
    if mat["finish"] == "wood":
        grain = .94 + .08 * np.sin(11*x + 1.8*np.sin(y) + .7*np.sin(2*y)) + .025*np.sin(65*x + 3*np.cos(y))
    elif mat["finish"] == "woven":
        grain = .85 + .12 * np.sin(16*x) * np.sin(16*y)
    else:
        grain = .96 + .035*np.sin(92*x + np.sin(y)) + .018*np.sin(117*x + np.cos(3*y))
    return np.clip(rgb(mat) * grain[..., None], 0, 255).astype(np.uint8)


def face_uv(local, faces, normals, part):
    corners = local[faces]
    uv = np.empty((len(corners), 3, 2))
    axis = np.abs(normals).argmax(axis=1)
    for i, plane in enumerate(([1, 2], [0, 2], [0, 1])):
        uv[axis == i] = corners[axis == i][:, :, plane] / part.get("uv_tile_m", .32)
    angle = np.radians(part.get("uv_rotation_deg", 0))
    return uv @ [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]


def mip_chain(pixels):
    if pixels is None:
        return None
    image = Image.fromarray(pixels)
    levels = [pixels]
    while min(image.size) > 1:
        image = image.resize((max(1, image.width//2), max(1, image.height//2)), Image.Resampling.BOX)
        levels.append(np.asarray(image))
    return levels


def draw_faces(pixels, depth, xyz, normals, uv, mat, texture, front, light):
    diffuse = np.maximum(0, normals @ light)
    half = (front + light) / np.linalg.norm(front + light)
    specular = np.maximum(0, normals @ half) ** (5 + 90 * (1 - mat["roughness"])**2)
    flat = rgb(mat)
    for i in np.flatnonzero(normals @ front > 1e-8):
        tri = xyz[i]
        x0, y0 = np.maximum(0, np.floor(tri[:, :2].min(axis=0)).astype(int))
        x1, y1 = np.minimum([pixels.shape[1], pixels.shape[0]], np.ceil(tri[:, :2].max(axis=0)).astype(int))
        if x1 <= x0 or y1 <= y0:
            continue
        a, b, c = tri
        ab, ac = b - a, c - a
        area = ab[0]*ac[1] - ab[1]*ac[0]
        if abs(area) < 1e-8:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        dx, dy = x + .5 - a[0], y + .5 - a[1]
        s = (dx*ac[1] - dy*ac[0]) / area
        t = (ab[0]*dy - ab[1]*dx) / area
        z = a[2] + s*ab[2] + t*ac[2]
        previous = depth[y0:y1, x0:x1]
        mask = (s >= -1e-8) & (t >= -1e-8) & (s+t <= 1+1e-8) & (z > previous)
        if not mask.any():
            continue
        previous[mask] = z[mask]
        color = flat
        if texture is not None:
            ta, tb, tc = uv[i]
            coords = ta + s[mask, None]*(tb-ta) + t[mask, None]*(tc-ta)
            scale = np.array(texture[0].shape[1::-1])
            grad_x = ((tb-ta)*ac[1] - (tc-ta)*ab[1]) * scale / area
            grad_y = ((tc-ta)*ab[0] - (tb-ta)*ac[0]) * scale / area
            footprint = max(np.linalg.norm(grad_x), np.linalg.norm(grad_y), 1)
            level = min(len(texture)-1, round(np.log2(footprint)))
            texels = texture[level]
            height, width = texels.shape[:2]
            ij = np.floor(coords * [width, height]).astype(int) % [width, height]
            color = texels[height-1 - ij[:, 1], ij[:, 0]]
        shade = color * (.61 + .38*diffuse[i]) + (12 + 52*mat["metallic"])*specular[i]
        pixels[y0:y1, x0:x1][mask] = shade.clip(0, 255).astype(np.uint8)


def views(path, meshes, design, *, clay, baked=None):
    motions = design.get("sweeps") or []
    service = motions[-1] if design.get("mechanism") else (motions[0] if motions else {})
    posed = {m["owner"]:m for m in motions if m["owner"] in service.get("released_owners",[])}
    if service:
        posed[service["owner"]] = service
    rows = [("FRONT", [0, -1, 0], [0, 0, 1]), ("RIGHT", [1, 0, 0], [0, 0, 1]),
            ("TOP", [0, 0, 1], [0, 1, 0]), ("ASSEMBLY", [1.2, -2, 1], [0, 0, 1])]
    if motions:
        rows += [("REAR", [-1, 2, .7], [0, 0, 1]), ("SERVICE POSE", [1, -2, .85], [0, 0, 1])]
    canvas = Image.new("RGB", (1024, len(rows)//2 * 448))
    clay_mat = {"color": "#d3ccc1", "finish": "plain", "roughness": .82, "metallic": 0.}
    textures = {key: mip_chain(color_map(mat)) for key, mat in design["materials"].items()} if not clay and not baked else {}
    if baked:
        baked = {key: (uv, mip_chain(pixels)) for key, (uv, pixels) in baked.items()}
    for idx, (title, eye, up) in enumerate(rows):
        front = eye / np.linalg.norm(eye)
        right = np.cross(up, front)
        right /= np.linalg.norm(right)
        vertical = np.cross(front, right)
        light = front + vertical - .7*right
        light /= np.linalg.norm(light)
        basis = np.stack((right, -vertical, front), axis=1)
        pieces = []
        for part in design["parts"]:
            mesh = meshes[part["id"]]
            uv = face_uv(mesh.vertices - part["origin_m"], mesh.faces, mesh.face_normals, part)
            texture = textures.get(part["material"])
            if baked:
                uv, texture = baked[part["id"]]
            if title == "SERVICE POSE" and part["owner"] in posed:
                motion = posed[part["owner"]]
                mesh = mesh.copy()
                mesh.apply_translation(-np.array(motion["pivot_m"]))
                mesh.apply_transform(euler_matrix(*np.radians(motion["turn_deg"])))
                mesh.apply_translation(np.array(motion["pivot_m"]) + motion.get("slide_m", [0, 0, 0]))
            pieces.append((mesh.triangles @ basis, mesh.face_normals, uv, part["material"], texture))
        coords = np.concatenate([piece[0] for piece in pieces])
        lo, hi = coords.min(axis=(0, 1)), coords.max(axis=(0, 1))
        scale = min(464/max(.0001, hi[0]-lo[0]), 374/max(.0001, hi[1]-lo[1]))
        if idx < 3:
            scale = 374 / max(design["size_m"])
        pixels = np.full((448, 512, 3), [238, 235, 229], dtype=np.uint8)
        depth = np.full(pixels.shape[:2], -np.inf)
        for triangles, normals, uv, key, texture in pieces:
            triangles[:, :, :2] = (triangles[:, :, :2] - (lo[:2]+hi[:2])/2)*scale + [256, 229]
            mat = clay_mat if clay else design["materials"][key]
            draw_faces(pixels, depth, triangles, normals, uv, mat, texture, front, light)
        tile = Image.fromarray(pixels)
        ImageDraw.Draw(tile).text((16, 12), title, fill="#343634")
        canvas.paste(tile, (idx % 2 * 512, idx // 2 * 448))
    canvas.save(path)

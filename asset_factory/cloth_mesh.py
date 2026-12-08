"""Polygon mesh I/O with stable OBJ control-point and face-corner indexing."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Face:
    points: tuple
    uv: tuple
    normals: tuple
    labels: tuple = ("", "", "", "off")  # object, group, material, smoothing group

    def reversed(self):
        return Face(self.points[::-1], self.uv[::-1], self.normals[::-1], self.labels)


@dataclass
class Mesh:
    points: np.ndarray
    faces: list
    uv: list
    normals: list
    libraries: tuple = ()
    source_lines: list | None = None


def new_face(points, labels=("", "", "", "off")):
    empty = (None,) * len(points)
    return Face(tuple(points), empty, empty, labels)


def read_mesh(path, *, native=False):
    path = Path(path)
    if path.suffix.lower() != ".obj":
        if native:
            raise ValueError("需要保留原生点面索引的操作须输入 OBJ；FBX 可先用导入网格转换")
        import trimesh
        mesh = trimesh.load(path, force="mesh", process=False)
        return check_mesh(Mesh(np.asarray(mesh.vertices), [new_face(face) for face in mesh.faces.tolist()], [], []))
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    points, uv, normals, faces, libraries = [], [], [], [], []
    state = {"o": "", "g": "", "usemtl": "", "s": "off"}

    def index(token, size):
        if not token:
            return None
        value = int(token)
        return value - 1 if value > 0 else size + value if value < 0 else -1

    for line in lines:
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        kind, *args = fields
        if kind in ("v", "vt", "vn"):
            data, minimum = {"v": (points, 3), "vt": (uv, 1), "vn": (normals, 3)}[kind]
            if len(args) < minimum:
                raise ValueError(f"OBJ {kind} 记录缺少坐标")
            coordinates = tuple(map(float, args[:3]))
            data.append((coordinates + (0.,))[:2] if kind == "vt" else coordinates)
        elif kind == "f":
            corners = [part.split("/") for part in args]
            if len(corners) < 3 or any(len(corner) > 3 for corner in corners):
                raise ValueError("OBJ 含无效的多边形面")
            indices = [tuple(index(token, size) for token, size in zip(corner + [""] * 3, (len(points), len(uv), len(normals)))) for corner in corners]
            a, b, c = zip(*indices)
            faces.append(Face(a, b, c, tuple(state.values())))
        elif kind in state:
            state[kind] = " ".join(args)
        elif kind == "mtllib":
            libraries.append(" ".join(args))
    return check_mesh(Mesh(np.asarray(points), faces, uv, normals, tuple(libraries), lines))


def check_mesh(mesh):
    if not mesh.faces or mesh.points.ndim != 2 or mesh.points.shape[1] != 3:
        raise ValueError("输入模型不包含有效表面")
    if not all(np.isfinite(array).all() for array in (mesh.points, mesh.uv, mesh.normals)):
        raise ValueError("模型包含非有限坐标")
    for face in mesh.faces:
        if (any(i is None or not 0 <= i < len(mesh.points) for i in face.points)
                or any(i is not None and not 0 <= i < len(mesh.uv) for i in face.uv)
                or any(i is not None and not 0 <= i < len(mesh.normals) for i in face.normals)):
            raise ValueError("模型含越界点或面角索引")
    return mesh


def write_mesh(path, mesh, *, preserve_records=False):
    check_mesh(mesh)
    if preserve_records and mesh.source_lines is not None:
        points = iter(mesh.points)
        normals = iter(mesh.normals)
        lines = []
        for line in mesh.source_lines:
            fields = line.split()
            if fields and fields[0] == "v":
                line = "v " + " ".join(map(str, next(points))) + (" " + " ".join(fields[4:]) if len(fields) > 4 else "")
            elif fields and fields[0] == "vn":
                line = "vn " + " ".join(map(str, next(normals)))
            lines.append(line)
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    with Path(path).open("w", encoding="utf-8") as output:
        for library in mesh.libraries:
            output.write(f"mtllib {library}\n")
        for keyword, data in (("v", mesh.points), ("vt", mesh.uv), ("vn", mesh.normals)):
            for row in data:
                output.write(keyword + " " + " ".join(map(str, row)) + "\n")
        state = ("", "", "", "off")
        for face in mesh.faces:
            for key, current, previous in zip(("o", "g", "usemtl", "s"), face.labels, state):
                if current != previous:
                    output.write(f"{key} {current}\n")
            state = face.labels
            corners = []
            for p, t, n in zip(face.points, face.uv, face.normals):
                token = str(p + 1)
                if t is not None or n is not None:
                    token += "/" + (str(t + 1) if t is not None else "")
                if n is not None:
                    token += f"/{n + 1}"
                corners.append(token)
            output.write("f " + " ".join(corners) + "\n")


def edges(mesh):
    used = defaultdict(list)
    for i, face in enumerate(mesh.faces):
        for a, b in zip(face.points, (*face.points[1:], face.points[0])):
            used[tuple(sorted((a, b)))].append((i, a, b))
    return used


def normal(points):
    # Centering protects polygon normal estimates far from the origin.
    relative = points - points[0]
    return np.cross(relative, np.roll(relative, -1, axis=0)).sum(axis=0)


def unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(length == 0):
        raise ValueError("存在退化的边或面，无法确定方向")
    return vectors / length


def updated_normals(mesh):
    """Recompute authored normal groups without altering their per-corner IDs."""
    if mesh.normals:
        sums = np.zeros((len(mesh.normals), 3))
        for face in mesh.faces:
            vector = normal(mesh.points[list(face.points)])
            for i in set(face.normals) - {None}:
                sums[i] += vector
        used = np.linalg.norm(sums, axis=1) > 0
        sums[used] = unit(sums[used])
        sums[~used] = np.asarray(mesh.normals)[~used]
        mesh.normals = sums.tolist()


def triangles(mesh, face_ids=None, *, strict=True):
    """Triangulate the surface for distance and collision queries only."""
    from shapely import Polygon, constrained_delaunay_triangles

    indices, owners = [], []
    for i in (range(len(mesh.faces)) if face_ids is None else face_ids):
        face = mesh.faces[i].points
        if len(face) == 3:
            indices.append(face)
            owners.append(i)
            continue
        if len(set(face)) != len(face):
            if strict:
                raise ValueError(f"面 {i} 含重复点，请先修复")
            continue
        points = mesh.points[list(face)]
        surface_normal = normal(points)
        positions = np.delete(points, np.argmax(np.abs(surface_normal)), axis=1)
        poly = Polygon(positions)
        if not poly.is_valid or poly.area == 0:
            if strict:
                raise ValueError(f"面 {i} 无法三角化，请先修复重叠或退化")
            continue
        point_ids = {tuple(xy): k for k, xy in zip(face, positions)}
        for triangle in constrained_delaunay_triangles(poly).geoms:
            a, b, c = (point_ids[xy] for xy in list(triangle.exterior.coords)[:3])
            if np.dot(np.cross(mesh.points[b] - mesh.points[a], mesh.points[c] - mesh.points[a]), surface_normal) < 0:
                b, c = c, b
            indices.append((a, b, c))
            owners.append(i)
    return np.asarray(indices, dtype=np.int64).reshape(-1, 3), np.asarray(owners, dtype=np.int64)

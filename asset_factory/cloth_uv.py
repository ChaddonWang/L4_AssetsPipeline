"""Cut and parameterize polygon corners without changing mesh point or face IDs."""

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import lsqr, spsolve

from .cloth_mesh import edges, triangles
from .cloth_ops import _boundary_loops, _components, checked_pairs
from .uv_packing import enlarge_small_islands


def _charts(mesh, cuts, existing):
    used = edges(mesh)
    offsets = np.r_[0, np.cumsum([len(f.points) for f in mesh.faces])]
    point_corners = [{p: int(offsets[i] + j) for j, p in enumerate(f.points)}
                     for i, f in enumerate(mesh.faces)]
    neighbors = defaultdict(set)
    parent = list(range(offsets[-1]))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge, uses in used.items():
        if len(uses) != 2 or edge in cuts:
            continue
        i, j = (use[0] for use in uses)
        a, b = mesh.faces[i], mesh.faces[j]
        if existing and any(mesh.uv[a.uv[a.points.index(p)]] != mesh.uv[b.uv[b.points.index(p)]]
                            for p in edge):
            continue
        neighbors[i].add(j)
        neighbors[j].add(i)
        for p in edge:
            parent[root(point_corners[j][p])] = root(point_corners[i][p])
    for group in _components(range(len(mesh.faces)), neighbors):
        faces = sorted(group)
        points = {}
        corner_map = {}
        for i in faces:
            for point, corner in point_corners[i].items():
                key = root(corner)
                if key not in points:
                    points[key] = (len(points), point, mesh.faces[i].uv[corner - offsets[i]])
                corner_map[i, point] = points[key][0]
        yield faces, corner_map, list(points.values())


def _conformal(xyz, faces, loop):
    e1 = xyz[faces[:, 1]] - xyz[faces[:, 0]]
    e2 = xyz[faces[:, 2]] - xyz[faces[:, 0]]
    length = np.linalg.norm(e1, axis=1)
    double_area = np.linalg.norm(np.cross(e1, e2), axis=1)
    if np.any(double_area <= 0):
        raise ValueError("UV 版片含退化三角面")
    x, y = np.einsum("ij,ij->i", e1, e2) / length, double_area / length
    zero = np.zeros_like(length)
    scale = np.sqrt(double_area)[:, None]
    gx = np.column_stack((-y, y, zero)) / scale
    gy = np.column_stack((x - length, -x, length)) / scale
    n = len(xyz)
    columns = np.column_stack((faces, faces + n)).ravel()
    rows = np.repeat(np.arange(2 * len(faces)), 6)
    values = np.concatenate((np.column_stack((gx, -gy)).ravel(), np.column_stack((gy, gx)).ravel()))
    matrix = coo_matrix((values, (rows, np.tile(columns, 2))), shape=(2 * len(faces), 2 * n)).tocsr()
    first = loop[0]
    b = np.asarray(loop)[np.argmax(np.linalg.norm(xyz[loop] - xyz[first], axis=1))]
    pinned = [first, b, first + n, b + n]
    coordinates = np.zeros(n * 2)
    coordinates[b] = np.linalg.norm(xyz[b] - xyz[first])
    free = np.setdiff1d(np.arange(2 * n), pinned)
    coordinates[free] = lsqr(matrix[:, free], -(matrix[:, pinned] @ coordinates[pinned]),
                             atol=1e-10, btol=1e-10, iter_lim=min(6000, 4 * n))[0]
    return coordinates.reshape(2, n).T


def _harmonic(xyz, faces, loop):
    lengths = np.linalg.norm(xyz[np.roll(loop, -1)] - xyz[loop], axis=1)
    angle = np.r_[0, np.cumsum(lengths[:-1])] / lengths.sum() * (2 * np.pi)
    coordinates = np.zeros((len(xyz), 2))
    coordinates[loop] = np.column_stack((np.cos(angle), np.sin(angle)))
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    weights = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])),
                         shape=(len(xyz), len(xyz))).tocsr()
    weights.data[:] = 1
    laplacian = diags(np.asarray(weights.sum(axis=1)).ravel()) - weights
    free = np.setdiff1d(np.arange(len(xyz)), loop)
    if len(free):
        coordinates[free] = spsolve(laplacian[free][:, free], -(laplacian[free][:, loop] @ coordinates[loop]))
    return coordinates


def _unwrap(mesh, cuts, method):
    mapped = []
    for faces, corners, vertices in _charts(mesh, cuts, False):
        tri, owners = triangles(mesh, faces)
        cells = np.asarray([[corners[i, v] for v in face] for i, face in zip(owners, tri)], dtype=int)
        xyz = mesh.points[[point for _, point, _ in vertices]]
        border = {}
        for i in faces:
            ring = [corners[i, p] for p in mesh.faces[i].points]
            for a, b in zip(ring, ring[1:] + ring[:1]):
                key = tuple(sorted((a, b)))
                if key in border:
                    del border[key]
                else:
                    border[key] = (a, b)
        loops, branches = _boundary_loops(border)
        if not loops or branches:
            raise ValueError(f"UV 版片 {faces[0]} 需要可展开的开放边界，请检查缝线")
        harmonic = method in ("harmonic", "scp") and len(loops) == 1
        uv = _harmonic(xyz, cells, loops[0]) if harmonic else _conformal(xyz, cells, max(loops, key=len))
        a, b, c = uv[cells].transpose(1, 0, 2)
        cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        area = abs(cross).sum()
        if not np.isfinite(uv).all() or area <= 0:
            raise ValueError(f"UV 版片 {faces[0]} 展开失败")
        if cross.sum() < 0:
            uv[:, 1] *= -1
        a, b, c = xyz[cells].transpose(1, 0, 2)
        uv *= np.sqrt(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / area)
        mapped.append((faces, corners, uv))
    return mapped


def _pack(mesh, charts, resolution, padding):
    islands = []
    for faces, corners, uv in charts:
        uv = uv - uv.min(axis=0)
        w, h = uv.max(axis=0)
        if h < w:
            uv = np.column_stack((uv[:, 1], w - uv[:, 0]))
            w, h = h, w
        islands.append((float(w), float(h), faces, corners, uv))
    islands.sort(key=lambda item: (-item[1], -item[0], item[2][0]))
    bounds = resolution - padding
    if 2 * padding >= resolution or not islands or islands[0][1] <= 0:
        raise ValueError("UV 图集分辨率、岛尺寸或留边无效")

    def place(scale):
        x = y = float(padding)
        row_height = 0.
        origins = []
        for w, h, *_ in islands:
            width, height = w * scale, h * scale
            if x + width > bounds:
                x, y, row_height = float(padding), y + row_height + padding, 0.
            if x + width > bounds or y + height > bounds:
                return None
            origins.append((x, y))
            x += width + padding
            row_height = max(row_height, height)
        return origins

    if place(0.) is None:
        raise ValueError("当前 UV 岛数无法满足贴图分辨率与像素留边")
    lo, hi = 0., (resolution - 2 * padding) / islands[0][1]
    for _ in range(30):
        middle = (lo + hi) / 2
        if place(middle) is None:
            hi = middle
        else:
            lo = middle
    if lo <= 0:
        raise ValueError("UV 图集剩余空间不足")
    mesh.uv = []
    for (_, _, faces, corners, uv), origin in zip(islands, place(lo)):
        offset = len(mesh.uv)
        mesh.uv.extend(map(tuple, (uv * lo + origin) / resolution))
        for i in faces:
            mesh.faces[i].uv = tuple(offset + corners[i, v] for v in mesh.faces[i].points)


def layout(mesh, p):
    if any(len(set(face.points)) != len(face.points) for face in mesh.faces):
        raise ValueError("UV 版片存在重复面角")
    existing = p["mode"] == "pack"
    if existing:
        if any(None in face.uv for face in mesh.faces):
            raise ValueError("重排 UV 需要每个面角已有 UV")
        charts = [(faces, corners, np.asarray([mesh.uv[i] for _, _, i in vertices]))
                  for faces, corners, vertices in _charts(mesh, set(), True)]
    else:
        cuts = {tuple(sorted(pair)) for pair in checked_pairs(p["seam_edges"], len(mesh.points), "UV 缝")}
        if p.get("use_source_charts"):
            from .cloth_repair import chart_seams
            cuts.update(map(tuple, chart_seams(mesh)))
        used = edges(mesh)
        if cuts - used.keys():
            raise ValueError("UV 缝包含不存在的边")
        if any(len(uses) > 2 for uses in used.values()):
            raise ValueError("UV 展开需要先修复非流形边")
        if not cuts and (not p["allow_natural_boundary"] or not any(len(uses) == 1 for uses in used.values())):
            raise ValueError("UV 展开需要显式缝线，或启用有自由边的网格展开")
        charts = _unwrap(mesh, cuts, p["method"])
    resolution, padding = int(p["resolution"]), p["padding"]
    _pack(mesh, charts, resolution, padding)
    report = {"enlarged_islands": [], "island_count": len(charts)}
    if p.get("min_child_uv_area"):
        report.update(enlarge_small_islands(mesh, p["min_child_uv_area"]))
        if report["enlarged_islands"]:
            layout(mesh, {**p, "mode": "pack", "min_child_uv_area": 0})
    return report

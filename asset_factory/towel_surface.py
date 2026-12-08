"""Recover the material midsurface of a flat, closed towel scan in cm / Y-up."""
import numpy as np
import trimesh

from .cloth_mesh import Face, Mesh, triangles


def midsurface(raw):
    faces, _ = triangles(raw)
    surface = trimesh.Trimesh(raw.points, faces, process=True)
    shells = surface.split(only_watertight=False)
    if not shells or not all(shell.is_watertight for shell in shells):
        raise ValueError("毛巾中面需要封闭的原始薄壳")
    outer = max(shells, key=lambda shell: shell.extents[0] * shell.extents[2])
    if any((shell.bounds[0] < outer.bounds[0]).any() or (shell.bounds[1] > outer.bounds[1]).any()
           for shell in shells):
        raise ValueError("发现超出外壳范围的独立面片，无法作为单条平铺毛巾处理")
    length, thickness, width = outer.extents
    if thickness > .1 * min(length, width):
        raise ValueError("毛巾中面仅支持厚度沿 Y 的平铺薄壳")
    # Cross-sections follow the scan's measured outline. Sample just inside each
    # extremum to avoid grazing rays and ambiguous hits at a closed side wall.
    columns = 101
    rows = max(3, round((columns - 1) * width / length) + 1)
    points = []
    for x in np.linspace(*outer.bounds[:, 0] + np.array([1, -1]) * .002 * length, columns):
        segments = trimesh.intersections.mesh_plane(outer, [1, 0, 0], [x, 0, 0])
        z = segments[:, :, 2]
        positions = np.linspace(z.min() + .002 * width, z.max() - .002 * width, rows)
        rays = np.column_stack((np.full(rows, x), np.full(rows, outer.bounds[1, 1] + 1), positions))
        hits, ids, _ = outer.ray.intersects_location(rays, np.tile([0, -1, 0], (rows, 1)))
        lo, hi = np.full(rows, np.inf), np.full(rows, -np.inf)
        np.minimum.at(lo, ids, hits[:, 1])
        np.maximum.at(hi, ids, hits[:, 1])
        if not np.all(hi > lo):
            raise ValueError("扫描截面未形成连续的上下表面，无法按平铺毛巾处理中面")
        rays[:, 1] = (hi + lo) / 2
        points.extend(rays)
    uv = [(i / (columns - 1), j / (rows - 1)) for i in range(columns) for j in range(rows)]
    quads = []
    for i in range(columns - 1):
        for j in range(rows - 1):
            k = i * rows + j
            ring = (k, k + 1, k + rows + 1, k + rows)
            quads.append(Face(ring, ring, (None,) * 4, ("towel", "", "towel_material", "off")))
    return Mesh(np.asarray(points), quads, uv, [])


def equilateral_sim(surface, edge):
    """Resample the measured X cross-sections on staggered triangular rows."""
    vertices = surface.vertices
    ordered = vertices[np.lexsort((vertices[:, 2], vertices[:, 0]))]
    xs, counts = np.unique(ordered[:, 0], return_counts=True)
    if len(xs) < 2 or counts.min() < 2 or counts.min() != counts.max():
        raise ValueError("等边毛巾模式需要从平铺原壳测得的完整中面截面")
    grid = ordered.reshape(len(xs), counts[0], 3)
    if (np.diff(grid[:, :, 2], axis=1) <= 0).any() or len(surface.faces) != 2 * (len(xs) - 1) * (counts[0] - 1):
        raise ValueError("毛巾截面有缺失或重叠，无法生成连续的 Sim")
    widths = grid[:, -1, 2] - grid[:, 0, 2]
    nx = max(1, round(np.ptp(xs) / (edge * np.sqrt(3) / 2)))
    nz = max(1, round(np.median(widths) / edge))
    if nx * (2 * nz + 1) > 2_000_000:
        raise ValueError("目标边长过小，预计超过 200 万面")
    regular = np.linspace(0, 1, nz + 1)
    staggered = np.r_[0., (regular[:-1] + regular[1:]) / 2, 1.]
    columns, faces = [], []
    offset = 0
    for i, x in enumerate(np.linspace(xs[0], xs[-1], nx + 1)):
        right = np.searchsorted(xs, x).clip(1, len(xs) - 1)
        weight = (x - xs[right - 1]) / (xs[right] - xs[right - 1])
        profile = (1 - weight) * grid[right - 1] + weight * grid[right]
        relative_z = staggered if i % 2 else regular
        z = profile[0, 2] + relative_z * (profile[-1, 2] - profile[0, 2])
        y = np.interp(z, profile[:, 2], profile[:, 1])
        columns.append(np.column_stack((np.full(len(z), x), y, z)))
        current = np.arange(offset, offset + len(z))
        if i:
            even, odd = (previous, current) if i % 2 else (current, previous)
            strip = np.vstack((np.column_stack((even[:-1], odd[1:-1], even[1:])),
                               np.column_stack((even, odd[:-1], odd[1:]))))
            faces.append(strip[:, ::-1] if i % 2 else strip)
        previous = current
        offset += len(z)
    return trimesh.Trimesh(np.concatenate(columns), np.concatenate(faces), process=False)

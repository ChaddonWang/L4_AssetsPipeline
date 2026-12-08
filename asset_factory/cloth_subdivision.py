"""Catmull–Clark positions with linear face-varying texture coordinates."""

from collections import defaultdict

import numpy as np

from .cloth_mesh import Face, Mesh, edges


def _positions(points, rings, sides, smooth):
    centers = np.asarray([points[list(ring)].mean(axis=0) for ring in rings])
    pairs = np.asarray(list(sides))
    midpoints = points[pairs].mean(axis=1)
    if not smooth:
        return np.vstack((points, midpoints, centers))

    face_sums = np.zeros_like(points)
    edge_sums = np.zeros_like(points)
    valence = np.bincount(pairs.ravel(), minlength=len(points))
    corner_points = np.concatenate(rings)
    np.add.at(face_sums, corner_points, np.repeat(centers, [len(ring) for ring in rings], axis=0))
    for end in pairs.T:
        np.add.at(edge_sums, end, midpoints)
    result = points.copy()
    interior = valence > 0
    n = valence[interior, None]
    result[interior] = ((face_sums[interior] + 2 * edge_sums[interior]) / n
                        + (n - 3) * points[interior]) / n

    boundary = defaultdict(list)
    for i, ((a, b), uses) in enumerate(sides.items()):
        if len(uses) == 1:
            boundary[a].append(b)
            boundary[b].append(a)
        else:
            midpoint_faces = centers[[entry[0] for entry in uses]]
            midpoints[i] = .5 * midpoints[i] + .25 * midpoint_faces.sum(axis=0)
    for vertex, neighbors in boundary.items():
        if len(neighbors) != 2:
            raise ValueError("Catmull–Clark 需要连续、无分叉的开放边界")
        result[vertex] = .75 * points[vertex] + .125 * points[neighbors].sum(axis=0)
    return np.vstack((result, midpoints, centers))


def subdivide(mesh, iterations, smoothing):
    if sum(len(face.points) for face in mesh.faces) * 4 ** (iterations - 1) > 2_000_000:
        raise ValueError("预计细分后超过 200 万面，请减少细分次数")
    linear = mesh.points
    for _ in range(iterations):
        rings = [face.points for face in mesh.faces]
        sides = edges(mesh)
        if any(len(set(ring)) != len(ring) for ring in rings) or any(len(uses) > 2 for uses in sides.values()):
            raise ValueError("Catmull–Clark 需要无重复点和非流形边的多边形网格")
        index = {pair: len(mesh.points) + i for i, pair in enumerate(sides)}
        center_start = len(mesh.points) + len(sides)
        uv = list(mesh.uv)
        uv_centers = np.asarray(mesh.uv)
        uv_edges = {}

        def average(ids):
            if None in ids:
                return None
            uv.append(tuple(uv_centers[list(ids)].mean(axis=0)))
            return len(uv) - 1

        children = []
        for face_id, face in enumerate(mesh.faces):
            following = face.points[1:] + face.points[:1]
            side_ids = [index[tuple(sorted(pair))] for pair in zip(face.points, following)]
            side_uv = []
            for a, b, u, v in zip(face.points, following, face.uv, face.uv[1:] + face.uv[:1]):
                key = tuple(sorted(zip((a, b), (u, v))))
                if key not in uv_edges:
                    uv_edges[key] = average((u, v))
                side_uv.append(uv_edges[key])
            center_uv = average(face.uv)
            for i, vertex in enumerate(face.points):
                ring = (vertex, side_ids[i], center_start + face_id, side_ids[i - 1])
                coords = (face.uv[i], side_uv[i], center_uv, side_uv[i - 1])
                children.append(Face(ring, coords, (None,) * 4, face.labels))

        if smoothing < 1:
            linear = _positions(linear, rings, sides, smooth=False)
        points = _positions(mesh.points, rings, sides, smooth=True) if smoothing else linear
        mesh = Mesh(points, children, uv, [], mesh.libraries)
    if 0 < smoothing < 1:
        mesh.points = linear + smoothing * (mesh.points - linear)
    return mesh

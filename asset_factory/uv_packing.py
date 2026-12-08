"""Protect tiny UV islands from degeneracy in bilinear child faces."""

from collections import defaultdict

import numpy as np

from .cloth_ops import _components


def enlarge_small_islands(mesh, floor):
    uv = np.asarray(mesh.uv, dtype=float)
    edge_use = defaultdict(list)
    for face_id, face in enumerate(mesh.faces):
        corners = [(vertex, tuple(uv[index, :2])) for vertex, index in zip(face.points, face.uv)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            edge_use[tuple(sorted((a, b)))].append(face_id)
    neighbors = defaultdict(set)
    for incident in edge_use.values():
        for face_id in incident:
            neighbors[face_id].update(set(incident) - {face_id})
    enlarged = []
    for island in _components(range(len(mesh.faces)), neighbors):
        minimum = min(_child_triangle_area(uv[list(mesh.faces[i].uv), :2]) for i in island)
        if minimum >= floor or minimum <= 0:
            continue
        scale = min(8., float(np.sqrt(floor / minimum)))
        indices = sorted({index for i in island for index in mesh.faces[i].uv})
        coordinates = uv[indices].copy()
        coordinates[:, :2] = (coordinates[:, :2] - coordinates[:, :2].mean(axis=0)) * scale
        new_indices = dict(zip(indices, range(len(mesh.uv), len(mesh.uv) + len(indices))))
        mesh.uv.extend(map(tuple, coordinates.tolist()))
        for i in island:
            face = mesh.faces[i]
            face.uv = tuple(new_indices[corner] for corner in face.uv)
        enlarged.append({"first_face": min(island), "faces": len(island), "scale": scale,
                         "min_child_area_before_packing": float(minimum)})
    return {"enlarged_islands": enlarged}


def _child_triangle_area(corners):
    # The bilinear children use an original UV corner, two edge midpoints and the face mean.
    after = (corners + np.roll(corners, -1, axis=0)) * .5
    before = np.roll(after, 1, axis=0)
    centers = np.broadcast_to(corners.mean(axis=0), corners.shape)
    quads = np.stack((corners, after, centers, before), axis=1)
    first = np.roll(quads, -1, axis=1) - quads
    second = np.roll(quads, -2, axis=1) - quads
    area = .5 * np.abs(first[:, :, 0] * second[:, :, 1] - first[:, :, 1] * second[:, :, 0])
    return area.min()

"""Conditional bind poses and measured attachment sites on the final simulation mesh."""

from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from .cloth_mesh import edges, triangles
from .cloth_ops import compare_topology, separate, intersections


def contact_sites(mesh):
    from scipy.sparse import coo_matrix

    used = np.asarray(list(edges(mesh)))
    lengths = np.linalg.norm(mesh.points[used[:, 0]] - mesh.points[used[:, 1]], axis=1)
    scale = float(np.median(lengths))
    tree = cKDTree(mesh.points)
    distances, indices = tree.query(mesh.points, k=min(len(mesh.points), 12))
    row, col = np.nonzero((distances > 1e-7) & (distances < scale * 0.8))
    candidates = sorted(
        set((int(a), int(b)) for a, b in zip(row, indices[row, col]) if a < b),
        key=lambda pair: np.linalg.norm(mesh.points[pair[0]] - mesh.points[pair[1]]),
    )
    adjacency = coo_matrix(
        (np.ones(len(used) * 2), (used.T.ravel(), used[:, ::-1].T.ravel())), shape=(len(mesh.points),) * 2
    ).tocsr()
    sites = []
    for a, b in candidates:
        center = (mesh.points[a] + mesh.points[b]) * 0.5
        if any(np.linalg.norm(center - s["center"]) < scale * 2 for s in sites):
            continue
        near = {a}
        for _ in range(4):
            near.update(int(x) for x in adjacency[list(near)].indices)
        if b in near:
            continue
        sites.append(
            {
                "id": len(sites),
                "points": [a, b],
                "center": center.tolist(),
                "endpoints_cm": mesh.points[[a, b]].tolist(),
                "gap_cm": float(np.linalg.norm(mesh.points[a] - mesh.points[b])),
            }
        )
        if len(sites) >= 96:
            break
    return sites


def selected_sites(data, ids, required):
    if not required:
        return []
    if not ids or len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < len(data) for i in ids):
        raise ValueError("需要选择实测接触点对，并说明它们对应的层片")
    return [data[i] for i in ids]


def bind_pose(mesh, sites, distance, rings, sim):
    if not sites:
        return {"applied": False, "passed": True}
    before = deepcopy(mesh)
    candidates = sites if sim else contact_sites(mesh)
    pairs = []
    offsets = {}
    for s in sites:
        if sim:
            a, b = s["points"]
        else:
            # Match both sides of a nonlocal contact. A spatially close pair
            # on the same sheet is excluded by the topology walk above.
            if not candidates:
                raise ValueError("High 中无对应的跨层接触")
            endpoints = np.asarray(s["endpoints_cm"])
            matches = []
            for c in candidates:
                for pair in (c["points"], c["points"][::-1]):
                    matches.append((np.max(np.linalg.norm(mesh.points[pair] - endpoints, axis=1)), pair))
            delta, (a, b) = min(matches)
            if delta > max(distance, s["gap_cm"] * 3):
                raise ValueError("Sim / High 跨层接触身份无法可靠对应")
        if a in offsets or b in offsets:
            raise ValueError("分离点被多个区域重复指定")
        direction = mesh.points[b] - mesh.points[a]
        direction *= distance / (2 * np.linalg.norm(direction))
        offsets[a] = (-direction).tolist()
        offsets[b] = direction.tolist()
        pairs.append((a, b))
    separate(mesh, {"offsets": {str(k): v for k, v in offsets.items()}, "falloff_rings": rings})
    report = compare_topology(before, mesh)
    gaps = [
        float(
            np.linalg.norm(mesh.points[a] - mesh.points[b])
            - np.linalg.norm(before.points[a] - before.points[b])
        )
        for a, b in pairs
    ]
    tri, owners = triangles(mesh)
    if not report["passed"] or min(gaps) <= 0 or intersections(mesh.points, tri, owners):
        raise ValueError("分离姿态须保留拓扑、增大指定间隙且不产生自交")
    return {**report, "applied": True, "gap_increase_cm": gaps, "sites": pairs, "solver_tested": False}

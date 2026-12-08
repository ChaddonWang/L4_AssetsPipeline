"""Protect sewn cuff bands from row-wise photographic silhouette warping."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from trimesh.geometry import align_vectors


def mesh_edges(faces):
    return np.unique(
        np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
    )


def cuff_regions(points, faces, labels, sleeves):
    """Find the rim and stitched join of a cuff by its existing triangle groups."""
    regions = {}
    for side, sleeve in sleeves.items():
        cuff = np.char.startswith(labels, f"sl_{side}_cuff_")
        if not cuff.any():
            continue
        cuff_faces = faces[cuff]
        forearm_faces = faces[sleeve["sleeve_faces"] & ~cuff]
        join = np.intersect1d(cuff_faces, forearm_faces)
        cuff_edges, counts = mesh_edges(cuff_faces)
        boundary = cuff_edges[counts == 1]
        wrist = np.setdiff1d(boundary.ravel(), join)
        if min(len(join), len(wrist)) < 6:
            continue
        rim = boundary[np.isin(boundary, wrist).all(axis=1)]
        if len(rim) != len(wrist) or np.any(np.unique(rim, return_counts=True)[1] != 2):
            continue
        body = np.unique(forearm_faces)
        links, _ = mesh_edges(forearm_faces)
        lengths = np.linalg.norm(points[links[:, 1]] - points[links[:, 0]], axis=1)
        edges = np.searchsorted(body, links)
        graph = coo_matrix((lengths, edges.T), shape=(len(body),) * 2).tocsr()
        dist = dijkstra(
            graph + graph.T, indices=np.searchsorted(body, join), min_only=True
        )
        length = np.linalg.norm(points[wrist].mean(0) - points[join].mean(0))
        if length < 0.15:
            continue
        regions[side] = {
            "band": np.unique(cuff_faces),
            "body": body,
            "distance": dist,
            "length": float(length),
            "join": join,
            "wrist": wrist,
            "rim_edges": rim,
        }
    return regions


def _frame(points, info):
    root = points[info["join"]].mean(0)
    tip = points[info["wrist"]].mean(0)
    length = np.linalg.norm(tip - root)
    if length < 1.0e-8:
        raise ValueError("袖口边缘与缝线中心重合")
    axis = (tip - root) / length
    return root, axis, length


def _forearm_axis(points, info, fallback):
    scale = info["length"]
    dist, vertices = info["distance"], info["body"]
    proximal = (dist > 1.22 * scale) & (dist < 2.04 * scale)
    distal = (dist > 0.26 * scale) & (dist < 0.86 * scale)
    if min(proximal.sum(), distal.sum()) < 5:
        return fallback
    direction = points[vertices[distal]].mean(0) - points[vertices[proximal]].mean(0)
    norm = np.linalg.norm(direction)
    if norm < 0.2 * scale:
        return fallback
    direction /= norm
    return direction if np.dot(direction, fallback) >= 0.70 else fallback


def section_frame(points, info, axis):
    ring = points[info["wrist"]]
    centered = ring - ring.mean(0)
    planar = centered - (centered @ axis)[:, None] * axis
    _, _, vectors = np.linalg.svd(planar, full_matrices=False)
    widths = np.ptp(planar @ vectors[:2].T, axis=0)
    order = np.argsort(widths)
    return vectors[order], widths[order]


def support_section(local, original, info, axis):
    # Conservative oval prior for a worn rib band with single-view evidence.
    basis, (short, long) = section_frame(original, info, axis)
    if short < 1e-6 or short >= 0.82 * long:
        return local
    factors = np.array([0.82 * long / short, 1.0])

    def transform(radial):
        return (radial @ basis.T * factors) @ basis

    a, b = info["rim_edges"].T
    edges = original[b] - original[a]
    radial = edges - (edges @ axis)[:, None] * axis
    perimeter = np.linalg.norm(radial, axis=1).sum()
    correction = perimeter / np.linalg.norm(transform(radial), axis=1).sum()
    return correction * transform(local)


def fit_cuff_bands(original, warped, regions, *, supported=False):
    """Transport the original cuff around the fitted forearm and ease its sewn join."""
    result = warped.copy()
    for info in regions.values():
        root, axis, _ = _frame(original, info)
        new_root, warped_axis, _ = _frame(warped, info)
        desired_axis = _forearm_axis(warped, info, warped_axis)
        # Retain the radius that the calibrated sleeve needs at its join.
        old_join = original[info["join"]] - root
        new_join = warped[info["join"]] - new_root
        old_radial = old_join - (old_join @ axis)[:, None] * axis
        new_radial = new_join - (new_join @ desired_axis)[:, None] * desired_axis
        radius = np.linalg.norm(old_radial, axis=1)
        scale = np.clip(
            np.median(np.linalg.norm(new_radial, axis=1))
            / max(np.median(radius), 1e-8),
            0.82,
            1.06,
        )
        band = info["band"]
        local = original[band] - root
        axial = (local @ axis)[:, None] * axis
        rotation = align_vectors(axis, desired_axis)[:3, :3]
        radial = local - axial
        if supported:
            radial = support_section(radial, original, info, axis)
        result[band] = new_root + (axial + scale * radial) @ rotation.T

        join = info["join"]
        delta = result[join] - warped[join]
        body, dist = info["body"], info["distance"]
        influence = 2.25 * info["length"]
        moving = (dist > 0) & (dist < influence)
        ids = body[moving]
        if len(ids):
            d, nearest = cKDTree(warped[join]).query(warped[ids], k=4)
            weights = 1 / np.maximum(d, 0.08) ** 2
            shifts = (
                np.sum(weights[:, :, None] * delta[nearest], axis=1)
                / weights.sum(1)[:, None]
            )
            w = 1 - dist[moving] / influence
            result[ids] += shifts * (w * w * (3 - 2 * w))[:, None]
    return result


def measure_cuffs(points, regions):
    reports = {}
    for side, info in regions.items():
        root, axis, length = _frame(points, info)
        rim = (points[info["wrist"]] - root) @ axis
        forearm = _forearm_axis(points, info, axis)
        _, widths = section_frame(points, info, axis)
        reports[side] = {
            "section_short_long": float(widths[0] / max(widths[1], 1e-8)),
            "band_length_cm": length,
            "rim_axial_range_cm": float(np.ptp(rim)),
            "tilt_from_forearm_deg": float(
                np.degrees(np.arccos(np.clip(axis @ forearm, -1, 1)))
            ),
        }
    return reports

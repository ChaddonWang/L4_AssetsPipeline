"""Cross-section evidence sampled along consecutive topology rings."""

import numpy as np
from .cloth_mesh import edges, unit


def retained_section(mesh, loop):
    used = edges(mesh)
    rows = [loop]
    current = loop
    seen = set(loop)
    for _ in range(8):
        next_row = []
        for i, (a, b) in enumerate(zip(current, current[1:] + current[:1])):
            options = [
                mesh.faces[f].points
                for f, *_ in used.get(tuple(sorted((a, b))), ())
                if len(mesh.faces[f].points) == 4 and set(mesh.faces[f].points) - seen
            ]
            if len(options) != 1:
                break
            ring = options[0]
            candidates = [ring[(ring.index(a) + k) % 4] for k in (1, -1)]
            other = next((v for v in candidates if v not in seen), None)
            if other is None:
                break
            next_row.append(other)
        if len(next_row) != len(loop) or len(set(next_row)) != len(loop):
            break
        seen.update(next_row)
        rows.append(next_row)
        current = next_row
    if len(rows) < 3:
        return {"verified": False, "ring_count": len(rows)}
    delta = unit(np.diff(mesh.points[np.asarray(rows)], axis=0).reshape(-1, 3)).reshape(
        len(rows) - 1, len(loop), 3
    )
    reversal = np.min(np.einsum("ijk,jk->ij", delta[1:], delta[0]), axis=0)
    return {
        "verified": float(np.mean(reversal < -0.5)) >= 0.9,
        "ring_count": len(rows),
        "turn_fraction": float(np.mean(reversal < -0.5)),
    }


def taper_conflicts(mesh, rows, first, conflicts):
    """Terminate the facing at measured pinch columns; keep the original rim intact."""
    from .cloth_mesh import new_face
    from scipy.ndimage import distance_transform_edt

    n = len(rows[0])
    bad = np.zeros(n, dtype=bool)
    for face in conflicts:
        if face >= first:
            j = (face - first) % n
            bad[j] = bad[(j + 1) % n] = True
    if not bad.any() or bad.mean() > 0.25:
        return None
    distance = distance_transform_edt(np.tile(~bad, 3))[n : 2 * n]
    taper = np.minimum(distance / 2, 1)
    rim = np.asarray(rows[0])
    old = mesh.points.copy()
    keep = np.ones(len(old), dtype=bool)
    mapping = np.arange(len(old))
    for row in rows[1:]:
        index = np.asarray(row)
        mesh.points[index] = old[rim] + taper[:, None] * (old[index] - old[rim])
        keep[index[bad]] = False
        mapping[index[bad]] = rim[bad]
    new_id = np.cumsum(keep) - 1
    mapping = new_id[mapping]
    mesh.points = mesh.points[keep]
    rewritten = []
    for f in mesh.faces[first:]:
        ring = [int(mapping[k]) for k in f.points]
        ring = [v for j, v in enumerate(ring) if v != ring[j - 1]]
        if len(ring) >= 3:
            rewritten.append(new_face(ring, f.labels))
    mesh.faces[first:] = rewritten
    return [mapping[np.array(row)].tolist() for row in rows]

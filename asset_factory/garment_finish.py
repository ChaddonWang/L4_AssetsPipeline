"""Shape a turn-down lapel from its sewn neckline and relax residual contact folds."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import trimesh

from .cloth_ops import intersections


def neighbors(faces, count, weights=None):
    pairs = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    ends = np.vstack((pairs, pairs[:, ::-1]))
    values = np.ones(len(ends)) if weights is None else np.linalg.norm(weights[ends[:, 0]] - weights[ends[:, 1]], axis=1)
    return coo_matrix((values, ends.T), shape=(count, count)).tocsr()


def fit_buttoned_front(points, faces, names, data):
    """Bring the draped front edges to the facing while keeping the collar open."""
    keys = ("lip_left_ftorso", "lip_right_ftorso")
    if not all(key in data for key in keys):
        return points, 0.
    lips = [data[key] for key in keys]
    delta = np.zeros_like(points)
    for side, sign, lip, other in (("left", 1, *lips), ("right", -1, *reversed(lips))):
        edge = points[lip]
        opposite = points[other]
        sort = opposite[:, 1].argsort()
        across = np.interp(edge[:, 1], opposite[sort, 1], opposite[sort, 0])
        span = np.ptp(edge[:, 1])
        if span < 1.:
            return points, 0.
        # Taper to zero above the first fastener, leaving the collar break free.
        t = np.clip((edge[:, 1].max()-edge[:, 1])/(.16*span), 0, 1)
        correction = np.zeros(len(points))
        correction[lip] = ((across-edge[:, 0])*.5 + sign*.23)*t*t*(3-2*t)
        patch = faces[np.char.startswith(names, side) & (np.char.find(names, "btorso") < 0)]
        graph = neighbors(patch, len(points), points)
        distance, _, closest = dijkstra(graph, indices=lip, min_only=True, return_predecessors=True)
        width = min(16., span*.30)
        ids = np.flatnonzero(distance < width)
        weight = 1.-distance[ids]/width
        delta[ids, 0] = correction[closest[ids]]*weight*weight*(3-2*weight)
    owners = np.arange(len(faces))
    existing = set(intersections(points, faces, owners))
    normals = trimesh.triangles.cross(points[faces])
    for strength in (1., .8, .6, .4):
        fitted = points + strength*delta
        if (np.einsum("ij,ij->i", normals, trimesh.triangles.cross(fitted[faces])) > 0).all():
            if not set(intersections(fitted, faces, owners)) - existing:
                return fitted, strength
    return points, 0.


def fold_lapel(points, faces, labels, panel, *, separate_leaf=False):
    names = np.asarray(labels)[panel]
    collar = np.array(["collar_" in s for s in names])
    torso = np.array(["torso" in s for s in names])
    if separate_leaf:
        collar = np.char.endswith(names, "_leaf")
        hosts = np.char.find(names, "_collar_") >= 0
        roots_faces = faces[hosts & ~collar]
    else:
        roots_faces = faces[torso]
    if not collar.any() or not torso.any():
        return points
    ids, local = np.unique(faces[collar], return_inverse=True)
    local = local.reshape(-1, 3)
    roots = np.flatnonzero(np.isin(ids, roots_faces))
    if len(roots) < 3:
        return points
    p = points[ids]
    graph = neighbors(local, len(ids), p)
    distance, _, seeds = dijkstra(graph, indices=roots, min_only=True, return_predecessors=True)
    if not np.isfinite(distance).all():
        return points
    anchor = p[seeds]
    graph.data[:] = 1
    degree = np.asarray(graph.sum(axis=1))
    for _ in range(12):
        anchor = .45*anchor + .55*(graph @ anchor)/degree
        anchor[roots] = p[roots]
    radial = anchor - np.mean(p[roots], axis=0)
    radial[:, 1] = 0
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1.e-8)
    # Stand first, then turn over and lay the collar leaf out along the bodice.
    rise = 1.3*(1 - np.exp(-distance/.7))
    leaf = anchor + radial*(.83*distance)[:, None]
    if separate_leaf:
        # Turn over the sewn top rim of the stand, then settle the leaf outside it.
        leaf[:, 1] += .35*(1-np.exp(-distance/.45)) - .88*distance
    else:
        leaf[:, 1] += rise - .56*distance
    host = trimesh.Trimesh(points, faces[torso], process=False)
    for _ in range(3):
        closest, _, tri = host.nearest.on_surface(leaf)
        normal = host.face_normals[tri]
        gap = ((leaf-closest)*normal).sum(axis=1)
        leaf += normal*np.maximum(0, np.minimum(.14, distance*.3)-gap)[:, None]
        leaf[roots] = p[roots]
    result = points.copy()
    result[ids] = leaf
    return result


def relax_foldovers(points, faces, max_move=2.5):
    """Untangle local folded triangles while keeping surrounding cloth fixed (cm)."""
    owners = np.arange(len(faces))
    issues = intersections(points, faces, owners)
    history = [len(issues)]
    if not issues:
        return points, history
    graph = neighbors(faces, len(points))
    degree = np.asarray(graph.sum(axis=1))
    source = points.copy()
    for _ in range(100):
        if not issues:
            break
        mask = np.zeros((len(points), 1))
        mask[np.unique(faces[issues])] = 1.
        for _ in range(4):
            mask = np.maximum(mask, .85*(graph @ mask)/degree)
        best = len(issues)
        trial = points
        for _ in range(8):
            trial = trial + .5*mask*((graph @ trial)/degree-trial)
            delta = trial-source
            trial = source + delta*np.minimum(1., max_move/np.maximum(1.e-10, np.linalg.norm(delta, axis=1)))[:, None]
            new = intersections(trial, faces, owners)
            if len(new) < best:
                points, issues = trial, new
                history.append(len(issues))
                break
        else:
            break
    return points, history

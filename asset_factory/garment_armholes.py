"""Prepare Tripo sleeve openings, sew the measured rings and pose the connected surface."""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .cloth_ops import _boundary_loops, bridge_faces, intersections
from .garment_seam_mesh import control_points, read_surface, save_obj, save_surface


def components(faces, ids, cp):
    tri = cp[faces[ids]]
    _, label = connected_components(
        coo_matrix(
            (
                np.ones(tri.size, np.uint8),
                (tri.ravel(), np.roll(tri, -1, axis=1).ravel()),
            ),
            shape=(int(cp.max() + 1),) * 2,
        ),
        directed=False,
    )
    groups, counts = np.unique(label[tri[:, 0]], return_counts=True)
    return [ids[label[tri[:, 0]] == groups[i]] for i in np.argsort(-counts)]


def rims(mesh, region, candidates, cp):
    """Only count edges with one removed and one retained incident triangle."""
    f = mesh.f
    flag = np.zeros(len(f), bool)
    flag[region] = True
    touched = np.zeros(int(cp.max() + 1), bool)
    touched[cp[f[region]]] = True
    adj = candidates[touched[cp[f[candidates]]].any(1)]
    tri = f[adj]
    raw = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    geo = cp[raw].astype(np.int32)
    keys = np.ascontiguousarray(np.sort(geo, axis=1)).view("V8").ravel()
    _, inv, ct = np.unique(keys, return_inverse=True, return_counts=True)
    removed = np.repeat(flag[adj], 3)
    n = np.bincount(inv, weights=removed, minlength=len(ct))
    ids = np.flatnonzero(removed & (ct[inv] == 2) & (n[inv] == 1))
    directed = {
        tuple(sorted(geo[i])): tuple(geo[i]) for i in ids if geo[i, 0] != geo[i, 1]
    }
    render = {tuple(geo[i]): tuple(raw[i]) for i in ids}
    loops, forks = _boundary_loops(directed)
    result = []
    for loop in loops:
        if (loop[0], loop[1]) not in render:
            loop = loop[::-1]
        pairs = list(zip(loop, loop[1:] + loop[:1]))
        if all(e in render for e in pairs):
            result.append(np.array([render[e][0] for e in pairs], np.int32))
    return sorted(result, key=len, reverse=True), forks


def body_opening(mesh, ids, cp, side, pivot, height):
    f, v = mesh.f, mesh.v
    body = v[np.unique(f[ids])]
    center = np.array(
        [pivot[1] - 0.052 * height, np.median(body[:, 2]) - 0.04 * height]
    )
    sidewall = body[side * body[:, 0] > 0.105 * height]
    delta = sidewall[:, 1:] - center
    theta = np.arctan2(delta[:, 1], delta[:, 0])
    bin_id = np.floor((theta + np.pi) * 96 / (2 * np.pi)).astype(int) % 96
    radius = np.full(96, np.inf)
    np.minimum.at(radius, bin_id, np.linalg.norm(delta, axis=1))
    if not np.isfinite(radius).all() or radius.min() < height * 0.016:
        raise ValueError("衣身侧面没有可辨认的贯通袖窿")
    radius = gaussian_filter1d(radius, 1, mode="wrap")
    d = v[:, 1:] - center
    a = (np.arctan2(d[:, 1], d[:, 0]) + np.pi) * 96 / (2 * np.pi) - 0.5
    field = np.linalg.norm(d, axis=1) - np.interp(a, np.arange(96), radius, period=96)
    mask = side * v[:, 0] > 0.105 * height
    for offset in (0.015, 0.018, 0.012, 0.020, 0.024, 0.010, 0.027, 0.030):
        region = ids[(mask[f[ids]] & (field[f[ids]] < height * offset)).all(1)]
        if not len(region):
            continue
        region = components(f, region, cp)[0]
        rest = np.setdiff1d(ids, region)
        islands = components(f, rest, cp)
        # Any small isolated island inside the removed rim would otherwise
        # leave an unattached sliver at the sleeve opening.
        small = [
            g
            for g in islands[1:]
            if (field[f[g]] < height * (offset + 0.020)).all() and mask[f[g]].all()
        ]
        if small:
            region = np.concatenate([region, *small])
        loops, fork = rims(mesh, region, ids, cp)
        if fork or len(loops) != 2:
            continue
        if min(np.ptp(v[r, 1]) for r in loops) < height * 0.14:
            continue
        loops.sort(key=lambda r: side * np.mean(v[r, 0]), reverse=True)
        return region, loops
    raise ValueError("衣身袖窿未检出成对闭合的面布和里布边环")


def sleeve_opening(mesh, ids, cp, side, pivot, height):
    v, f = mesh.v, mesh.f
    center = pivot[1:] + [-height * 0.080, 0.0]
    for ry, rz in (
        (0.100, 0.047),
        (0.090, 0.042),
        (0.085, 0.038),
        (0.075, 0.032),
        (0.065, 0.028),
    ):
        r = np.linalg.norm((v[:, 1:] - center) / ([ry * height, rz * height]), axis=1)
        candidate = ids[(r[f[ids]] < 1).all(1)]
        groups = components(f, candidate, cp) if len(candidate) else []
        disks = []
        for g in groups[:4]:
            loops, forks = rims(mesh, g, ids, cp)
            if len(loops) == 1 and not forks and len(loops[0]) > 24:
                disks.append((side * np.mean(v[f[g], 0]), g, loops[0]))
        if len(disks) < 2:
            continue
        _, disk, outer = min(disks, key=lambda x: x[0])
        # Retain an actual strip of the sleeve's inward-facing surface as the
        # lining return. The centre stays open into the existing sleeve.
        core = disk[(r[f[disk]] < 0.86).all(1)]
        opening = disk[(r[f[disk]] < 0.73).all(1)]
        il, fr = rims(mesh, core, ids, cp)
        mouth, mf = rims(mesh, opening, ids, cp)
        if len(il) == len(mouth) == 1 and not (fr or mf):
            return (
                np.r_[np.setdiff1d(disk, core), opening],
                [outer, il[0][::-1]],
                mouth[0],
            )
    raise ValueError("不能从袖山内侧解析独立的面层和开口")


def trim_free_tails(mesh, job, height):
    """Cut connected pendant branches at their last detached section of the upper forearm."""
    ids = mesh.face_ids(job)
    v, f = mesh.v, mesh.f
    _, cp = control_points(v)
    points = v[np.unique(f[ids])]
    low, high = points[:, 1].min(), points[:, 1].max()
    span = high - low
    winner = None
    for level in np.linspace(0.41, 0.69, 22):
        y = low + span * level
        low_faces = ids[(v[f[ids], 1] < y).all(1)]
        groups = components(f, low_faces, cp)
        tails = []
        for g in groups[1:]:
            p = v[np.unique(f[g])]
            extent = np.ptp(p, axis=0)
            if (
                p[:, 1].min() - low > 0.08 * span
                and extent[1] > 0.14 * span
                and min(extent[0], extent[2]) < 0.15 * extent[1]
                and len(g) < 0.22 * len(groups[0])
            ):
                tails.append(g)
        if tails:
            winner = tails, y
    if not winner:
        return {"job": job, "removed_faces": 0}
    tails, y = winner
    face_set = []
    stats = []
    for g in tails:
        loops, forks = rims(mesh, g, ids, cp)
        if len(loops) != 1 or forks:
            raise ValueError("游离窄条的根部不是单一闭环")
        ring = loops[0]
        points = v[ring]
        # Close the small end cut on the accessory only, using the original
        # rim and a centre within its cross section.
        center = mesh.add_vertices(points.mean(0)[None], mesh.uv[ring].mean(0)[None])[0]
        stitched = np.column_stack(
            (ring, np.roll(ring, -1), np.full(len(ring), center))
        )
        material = mesh.labels[mesh.group[g[0]]]["material"]
        mesh.add_faces(
            stitched,
            {
                "job": job,
                "name": f"{job}/trim_return_{len(stats)}",
                "material": material,
            },
        )
        stats.append(
            {
                "faces": len(g),
                "length_mm": round(float(np.ptp(v[f[g], 1])) * 1000, 2),
                "root_edges": len(ring),
            }
        )
        face_set.extend(g)
    mesh.remove(face_set)
    used, remap = np.unique(mesh.f, return_inverse=True)
    mesh.v, mesh.uv, mesh.f = (
        mesh.v[used],
        mesh.uv[used],
        remap.reshape(-1, 3).astype(np.int32),
    )
    return {"job": job, "removed_faces": len(face_set), "branches": stats, "cut_y_m": y}


def signed_area(v):
    return np.sum(v[:, 1] * np.roll(v[:, 2], -1) - v[:, 2] * np.roll(v[:, 1], -1))


def resampled(p, n):
    poly = np.vstack((p, p[0]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))]
    return np.column_stack(
        [np.interp(np.arange(n) * length[-1] / n, length, poly[:, i]) for i in range(3)]
    )


def orient(v, ring):
    # Geometric top, measured over a small crown to avoid a single noisy tip.
    pts = v[ring]
    center = (pts.min(0) + pts.max(0)) / 2
    top = np.argmax((pts[:, 1] - center[1]) - 0.65 * abs(pts[:, 2] - center[2]))
    return np.roll(ring, -top)


def shape_ring(mesh, ring):
    """Fair the cut edge over a few mesh edges, keeping native UV splits coincident."""
    p = mesh.v[ring]
    length = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    t = np.r_[0.0, np.cumsum(length[:-1])] / length.sum()
    count = 256
    uniform = resampled(p, count)
    smoothed = gaussian_filter1d(uniform, 3.5, axis=0, mode="wrap")
    goal = np.column_stack(
        [
            np.interp(t, np.arange(count) / count, smoothed[:, i], period=1)
            for i in range(3)
        ]
    )
    return goal - p


def fair_boundaries(mesh, loops, active, height):
    from scipy.spatial import cKDTree

    # Compute one displacement field for both layers, each constrained to its own rim.
    indices = np.concatenate(loops)
    original = mesh.v[indices].copy()
    shifts = np.vstack([shape_ring(mesh, ring) for ring in loops])
    tree = cKDTree(original)
    dist, near = tree.query(mesh.v[active], distance_upper_bound=0.012 * height)
    selected = np.isfinite(dist)
    weight = np.square(1 - dist[selected] / (0.012 * height))
    mesh.v[active[selected]] += shifts[near[selected]] * weight[:, None]


def fit_cap(mesh, host_ring, sleeve_ring, active, side, height):
    """Ease the native upper sleeve into the actual armscye before joining it."""

    def profile(ring):
        pts = mesh.v[ring]
        center = (pts.min(0) + pts.max(0)) / 2
        scale = np.ptp(pts[:, 1:], axis=0) / 2
        ang = np.arctan2(
            (pts[:, 2] - center[2]) / scale[1], (pts[:, 1] - center[1]) / scale[0]
        )
        grid = np.arange(256) * 2 * np.pi / 256
        samples = np.column_stack(
            [np.interp(grid, ang, pts[:, i], period=2 * np.pi) for i in range(3)]
        )
        return center, scale, grid, gaussian_filter1d(samples, 3, axis=0, mode="wrap")

    _, _, grid, hp = profile(host_ring)
    sc, ss, _, sp = profile(sleeve_ring)
    xyz = mesh.v[active]
    yz = (xyz[:, 1:] - sc[1:]) / ss
    angle = np.arctan2(yz[:, 1], yz[:, 0])
    radius = np.linalg.norm(yz, axis=1)
    # Preserve a small transition strip and native outer sleeve detail.
    delta = 0.25 * (hp - sp)
    delta[:, 0] += side * 0.006 * height
    field = np.column_stack(
        [np.interp(angle, grid, delta[:, i], period=2 * np.pi) for i in range(3)]
    )
    field[:, 1:] *= np.minimum(1, radius)[:, None]
    wall = np.interp(angle, grid, sp[:, 0], period=2 * np.pi)
    distance = (
        np.maximum(0, (radius - 1) / 1.9) ** 2
        + (np.maximum(0, side * (xyz[:, 0] - wall)) / (0.065 * height)) ** 2
    )
    u = np.clip(1 - distance, 0, 1)
    mesh.v[active] += field * (u * u * (3 - 2 * u))[:, None]


def band(mesh, body_ring, sleeve_ring, job, host, side, layer):
    a = orient(mesh.v, body_ring[::-1])
    b = orient(mesh.v, sleeve_ring)
    if np.sign(signed_area(mesh.v[a])) != np.sign(signed_area(mesh.v[b])):
        raise ValueError(f"{job} {layer} 两侧原生边界绕序不兼容")
    n = 128

    def contour(r):
        p = mesh.v[r]
        center = (p.min(0) + p.max(0)) / 2
        scale = np.maximum(np.ptp(p[:, 1:], axis=0), 1.0e-8)
        polar = np.arctan2(
            (p[:, 2] - center[2]) / scale[1], (p[:, 1] - center[1]) / scale[0]
        )
        direction = np.sign(signed_area(p))
        start = int(np.argmin(np.abs(polar)))
        r = np.roll(r, -start)
        angle = np.unwrap(np.roll(polar, -start) * direction)
        # Each ordered vertex retains its place even across a small local reversal.
        angle = np.maximum.accumulate(angle)
        sample = 2 * np.pi * np.arange(n) / n
        return r, np.column_stack(
            [np.interp(sample, angle, mesh.v[r, i], period=2 * np.pi) for i in range(3)]
        )

    a, pa = contour(a)
    b, pb = contour(b)
    src_delta = np.linalg.norm(pa - pb, axis=1)
    rings = [a]
    weights = []
    for step in range(1, 8):
        t = step / 8
        points = (1 - t) * pa + t * pb
        radial = points[:, 1:] - (points[:, 1:].min(0) + points[:, 1:].max(0)) / 2
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-8)
        clearance = (1 if layer == "outer" else -1) * 0.005 * np.sin(np.pi * t)
        points[:, 1:] += radial * clearance
        points[:, 0] += side * clearance
        theta = np.arange(n) * (2 * np.pi / n)
        uv = 0.5 + (0.22 + 0.23 * t) * np.column_stack((np.cos(theta), np.sin(theta)))
        ring = mesh.add_vertices(points, uv)
        rings.append(ring)
        weights.append((ring, t))
    rings.append(b)
    for i, (r, s) in enumerate(zip(rings, rings[1:])):
        made = []

        def anchors(ring):
            if len(ring) == n:
                return np.arange(9) * n // 8
            pts = mesh.v[ring, 1:]
            normal = (pts - (pts.min(0) + pts.max(0)) * 0.5) / np.ptp(pts, axis=0)
            theta = np.unwrap(
                np.arctan2(normal[:, 1], normal[:, 0])
                * np.sign(signed_area(mesh.v[ring]))
            )
            marks = [0]
            for x in np.arange(1, 8) * np.pi / 4:
                marks.append(
                    marks[-1] + 1 + int(np.argmin(abs(theta[marks[-1] + 1 :] - x)))
                )
            return [*marks, len(ring)]

        ar, br = anchors(r), anchors(s)
        rc = np.r_[r, r[0]]
        sc = np.r_[s, s[0]]
        polys = (
            poly
            for q in range(8)
            for poly in bridge_faces(
                mesh.v, rc[ar[q] : ar[q + 1] + 1], sc[br[q] : br[q + 1] + 1]
            )
        )
        for polygon in polys:
            made.append(polygon[:3])
            if len(polygon) == 4:
                made.append([polygon[0], polygon[2], polygon[3]])
        owner = host if i < 4 else job
        material = next(l["material"] for l in mesh.labels if l["job"] == owner)
        mesh.add_faces(
            made,
            {
                "name": f"{job}/{layer}/row_{i}",
                "job": owner,
                "material": material,
                "armhole": job,
                "layer": layer,
            },
        )
    return {
        "joint": rings[4].tolist(),
        "root": a.tolist(),
        "tip": b.tolist(),
        "rows": [{"ids": r.tolist(), "weight": t} for r, t in weights],
        "bridge_mm_median": round(float(np.median(src_delta)) * 1000, 3),
        "bridge_mm_max": round(float(np.max(src_delta)) * 1000, 3),
    }


def sew_armholes(mesh, report):
    height = report["plan"]["height_cm"] / 100
    jobs = {j["id"]: j for j in report["plan"]["jobs"]}
    sources = {s["id"]: s["placement"] for s in report["sources"]}
    audit = {}
    for name, j in jobs.items():
        if j.get("role") != "sleeve" or not j.get("sew_to"):
            continue
        host = j["sew_to"]
        anchor = sources[name]
        pivot = np.array(anchor["shoulder_m"])
        side = np.sign(anchor["cuff_m"][0] - pivot[0])
        ids = mesh.face_ids(name)
        first, cp = control_points(mesh.v.astype(np.float32).astype(float))
        mesh.v = mesh.v[first][cp].copy()
        cut, host_rings = body_opening(
            mesh, mesh.face_ids(host), cp, side, pivot, height
        )
        disk, sleeve_rings, mouth = sleeve_opening(mesh, ids, cp, side, pivot, height)
        hv = mesh.v[host_rings[0]]
        sv = mesh.v[sleeve_rings[0]]
        move = (hv.max(0) + hv.min(0) - sv.max(0) - sv.min(0)) / 2
        move[0] = np.clip(move[0] + side * 0.034, -0.055 * height, 0.055 * height)
        move[1:] = np.clip(move[1:], -0.055 * height, 0.055 * height)
        orig_idx = np.unique(mesh.f[ids])
        pts = mesh.v[orig_idx]
        factor = np.clip((pts[:, 1] - pivot[1] + 0.49 * height) / (0.30 * height), 0, 1)
        mesh.v[orig_idx] += move * (factor * factor * (3 - 2 * factor))[:, None]
        fair_boundaries(
            mesh, host_rings, np.unique(mesh.f[mesh.face_ids(host)]), height
        )
        fair_boundaries(mesh, sleeve_rings, orig_idx, height)
        fit_cap(mesh, host_rings[0], sleeve_rings[0], orig_idx, side, height)
        mesh.remove(np.r_[cut, disk])
        seams = {}
        for i, layer in enumerate(("outer", "lining")):
            seams[layer] = band(
                mesh, host_rings[i], sleeve_rings[i], name, host, side, layer
            )
        audit[name] = {
            "host": host,
            "pivot": pivot.tolist(),
            "roll_deg": anchor["roll_deg"],
            "seams": seams,
            "lining_open_edge": mouth.tolist(),
            "fit_shift_mm": (1000 * move).tolist(),
            "removed_body_rim_faces": len(cut),
            "removed_sleeve_faces": len(disk),
        }
    return audit


def pose(mesh, seams, height):
    for name, entry in seams.items():
        pivot = np.array(entry["pivot"])
        weights = np.zeros(len(mesh.v))
        original_groups = [
            i
            for i, l in enumerate(mesh.labels)
            if l["job"] == name and not l.get("armhole")
        ]
        ids = np.unique(mesh.f[np.isin(mesh.group, original_groups)])
        weights[ids] = 1
        for loop in entry["seams"].values():
            weights[loop["tip"]] = 1
            for row in loop["rows"]:
                weights[row["ids"]] = row["weight"]
        first, cp = control_points(mesh.v)
        shared = np.zeros(len(first))
        np.maximum.at(shared, cp, weights)
        weights = shared[cp]
        idx = np.flatnonzero(weights)
        p = mesh.v[idx] - pivot
        falloff = np.clip((-p[:, 1] + 0.04 * height) / (0.29 * height), 0, 1)
        falloff = 0.50 + 0.50 * falloff * falloff * (3 - 2 * falloff)
        angle = weights[idx] * falloff * np.radians(entry["roll_deg"])
        c, s = np.cos(angle), np.sin(angle)
        mesh.v[idx, 0] = pivot[0] + c * p[:, 0] - s * p[:, 1]
        mesh.v[idx, 1] = pivot[1] + s * p[:, 0] + c * p[:, 1]


def readback(mesh, seams):
    """Measure real triangle incidence, opposite winding and endpoint gaps on the output."""
    _, cp = control_points(mesh.v)
    results = {}
    for name, entry in seams.items():
        audit = {}
        for layer, loop in entry["seams"].items():
            row = {}
            for key in ("root", "joint", "tip"):
                ring = np.asarray(loop[key], dtype=int)
                # Middle ring must share actual glTF vertex indices across two materials.
                use = np.arange(len(mesh.v)) if key == "joint" else cp
                ids = use[ring]
                if len(np.unique(ids)) != len(ids):
                    raise ValueError("缝线自己重复经过了顶点")
                lookup = np.full(int(use.max()) + 1, -1, np.int32)
                lookup[ids] = np.arange(len(ids))
                inside = lookup[use[mesh.f]]
                subset = np.flatnonzero((inside >= 0).sum(1) >= 2)
                faces = mesh.f[subset]
                edge = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
                order = lookup[use[edge]]
                both = (order >= 0).all(1)
                edge, order = edge[both], order[both]
                positive = (order[:, 1] - order[:, 0]) % len(ids) == 1
                negative = (order[:, 0] - order[:, 1]) % len(ids) == 1

                def sort_edges(edges, ranks):
                    if len(edges) != len(ids) or len(np.unique(ranks)) != len(ids):
                        raise ValueError(
                            f"{name} {layer} {key} 存在开边、重复边或绕序冲突: {len(edges)}/{len(ids)}, unique={len(np.unique(ranks))}"
                        )
                    return edges[np.argsort(ranks)]

                e1 = sort_edges(edge[positive], order[positive, 0])
                e2 = sort_edges(edge[negative, ::-1], order[negative, 1])
                dist = np.linalg.norm(mesh.v[e1] - mesh.v[e2], axis=2).ravel() * 1000
                if key == "joint":
                    owner = mesh.group[subset].repeat(3)[both]
                    m1 = {mesh.labels[k]["material"] for k in owner[positive]}
                    m2 = {mesh.labels[k]["material"] for k in owner[negative]}
                    if len(m1) != 1 or len(m2) != 1 or m1 == m2:
                        raise ValueError("环缝未连接衣身与袖片两个材质")
                row[key] = {
                    "edges": len(ids),
                    "two_opposite_faces": len(ids),
                    "median_mm": float(np.median(dist)),
                    "p95_mm": float(np.percentile(dist, 95)),
                    "max_mm": float(dist.max()),
                }
            audit[layer] = row
        selected = np.isin(
            mesh.group,
            [i for i, label in enumerate(mesh.labels) if label.get("armhole") == name],
        )
        faces = mesh.f[selected]
        used, local = np.unique(faces, return_inverse=True)
        crossing = intersections(
            mesh.v[used], local.reshape(faces.shape), np.arange(len(faces))
        )
        audit["transition_triangles"] = len(faces)
        audit["transition_self_intersecting_faces"] = len(crossing)
        if crossing:
            raise ValueError(f"{name} 的袖窿过渡面回读检测到 {len(crossing)} 个相交面")
        results[name] = audit
    return results


def active_sleeves(report):
    return report["plan"]["mode"] == "separate_parts" and any(
        j.get("role") == "sleeve" and j.get("sew_to") for j in report["plan"]["jobs"]
    )


def stage(kind, inputs, params, folder):
    from .garment_panels import write_json
    import shutil
    import os

    original = Path(inputs["model"]["path"])
    report = dict(inputs["report"])
    bundle = inputs["asset_files"]
    if not active_sleeves(report) or (
        kind == "garment_sleeve_trim" and not params.get("job", "").strip()
    ):
        return {k: inputs[k] for k in ("model", "asset_files", "report")}
    if report.get("assembly_pose") != "photographed":
        raise ValueError("袖窿缝合需要 Tripo 原姿对位的版片")
    mesh = read_surface(original)
    if kind == "garment_sleeve_trim":
        job = params["job"].strip()
        if not any(
            j["id"] == job and j.get("role") == "sleeve" for j in report["plan"]["jobs"]
        ):
            raise ValueError("游离条修整对象须是本次规划中的袖片")
        report["sleeve_trim"] = trim_free_tails(
            mesh, job, report["plan"]["height_cm"] / 100
        )
        filename = "trimmed.glb"
    elif kind == "garment_armhole_sew":
        report["armholes"] = sew_armholes(mesh, report)
        filename = "sewn_rest.glb"
    elif kind == "garment_sewn_pose":
        pose(mesh, report["armholes"], report["plan"]["height_cm"] / 100)
        report["assembly_pose"] = "A-pose"
        filename = "sewn_apose.glb"
    else:
        raise ValueError(kind)
    root = folder / "garment"
    root.mkdir()
    target = root / filename
    save_surface(mesh, target)
    saved = read_surface(target)
    if saved.materials != mesh.materials or not np.array_equal(saved.uv, mesh.uv):
        raise ValueError("UV 或空材质回读不一致")
    if "armholes" in report:
        report["seam_readback"] = readback(saved, report["armholes"])
    report["triangles"] = len(saved.f)
    report["uv_vertices_verified"] = len(saved.uv)
    if kind == "garment_sewn_pose":
        obj = root / "garment.obj"
        save_obj(saved, obj)
        report["geometry_obj"] = str(obj)

    def link(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    archive = Path(bundle["path"]) / "tripo"
    if archive.is_dir():
        shutil.copytree(archive, root / "tripo", copy_function=link)
    write_json(root / "parts.json", report)
    return {
        "model": {**inputs["model"], "path": str(target)},
        "asset_files": {"path": str(root), "primary_file": target.name},
        "report": report,
    }

"""Register cloud parts using photographed attachment locations and planned sleeve axes."""

import math

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def photo_layout(plan, job):
    if job.get("region", "polygon") == "polygon":
        return None
    frames = plan.get("photo_frames", {})
    frame = frames.get(job["id"])
    if not frame:
        return None
    matching = [f["box"] for f in frames.values() if f["source"] == frame["source"]]
    if len(matching) < 2:
        return None
    bounds = np.asarray(matching)
    low, high = bounds[:, :2].min(0), bounds[:, 2:].max(0)
    denom = (high - low)[1]
    mid = (high + low) / 2
    box = np.asarray(frame["box"])
    center = ((box[:2] + box[2:]) / 2 - mid) * [1, -1] / denom
    shoulder = (
        (np.array([frame["top_x"], box[1] + 0.065 * (box[3] - box[1])]) - mid)
        * [1, -1]
        / denom
    )
    return (box[3] - box[1]) / denom, center, shoulder


def place(scene, plan, job, hosts):
    height = plan["height_cm"] / 100
    separate = plan["mode"] == "separate_parts"
    angle = job["yaw_deg"] if separate else 0
    mat = trimesh.transformations.rotation_matrix(np.deg2rad(angle - 90), [0, 1, 0])
    vertices = np.vstack(
        [
            trimesh.transform_points(scene.geometry[key].vertices, frame)
            for frame, key in (scene.graph[node] for node in scene.graph.nodes_geometry)
        ]
    )
    canonical = trimesh.transform_points(vertices, mat)
    lo, hi = canonical.min(0), canonical.max(0)
    photo = photo_layout(plan, job) if separate else None
    ratio = photo[0] if photo else (job["height_ratio"] if separate else 1.0)
    center = np.array(job["center"], dtype=float) * height if separate else np.zeros(3)
    if photo:
        center[:2] = photo[1] * height
    scale = height * ratio / (hi[1] - lo[1])
    mat[:3, :3] *= scale
    mat[:3, 3] = center - ((hi + lo) / 2) * scale
    role = job.get("role")
    relative = (canonical[:, 1] - lo[1]) / (hi[1] - lo[1])
    proximal = relative > 0.80 if role == "sleeve" else relative < 0.25
    audit = {"role": role, "scale": float(scale)}
    if separate and role == "sleeve":
        upper = np.median(canonical[relative > 0.86], axis=0)
        lower = np.median(canonical[relative < 0.14], axis=0)
        if photo:
            direction = np.sign(photo[2][0] - photo[1][0])
            # The side is determined by the part's location on the front photo.
            direction = np.sign(photo[1][0]) or direction
            anchor = np.r_[photo[2], job["center"][2]] * height
            target = direction * abs(job["a_pose_angle_deg"])
        else:
            anchor, endpoint = (
                np.array(job["shoulder"]) * height,
                np.array(job["cuff"]) * height,
            )
            vec = endpoint - anchor
            target = math.degrees(math.atan2(vec[0], -vec[1]))
        vec = lower - upper
        roll = target - math.degrees(math.atan2(vec[0], -vec[1]))
        rotate = trimesh.transformations.rotation_matrix(np.deg2rad(roll), [0, 0, 1])
        mat = rotate @ mat
        mat[:3, 3] = anchor - rotate[:3, :3] @ (upper * scale)
        end = anchor + rotate[:3, :3] @ (vec * scale)
        audit.update(
            shoulder_m=anchor.tolist(),
            cuff_m=end.tolist(),
            planned_angle_deg=abs(target),
            roll_deg=roll,
            measured_angle_deg=math.degrees(
                math.atan2(abs(end[0] - anchor[0]), anchor[1] - end[1])
            ),
        )
    placed = trimesh.transform_points(vertices, mat)
    host = hosts.get(job.get("sew_to"))
    if host is not None:
        # Match the inward-facing cap band to the host. The outer half of
        # the sleeve is meant to stand away from the torso even at the armhole.
        samples = placed[proximal]
        if role == "sleeve":
            side = np.sign(audit["cuff_m"][0] - audit["shoulder_m"][0])
            inner = side * samples[:, 0] <= np.percentile(side * samples[:, 0], 50)
            samples = samples[inner]
        samples = samples[:: max(1, len(samples) // 5000)]
        before, _ = host.query(samples)
        shift = np.zeros(3)
        limit = 0.075 * height
        for _ in range(8):
            d, nearest = host.query(samples + shift)
            near = d <= np.percentile(d, 65)
            step = np.median(host.data[nearest[near]] - samples[near] - shift, axis=0)
            choice = shift + step
            choice *= min(1.0, limit / max(np.linalg.norm(choice), 1.0e-12))
            if np.linalg.norm(choice - shift) < 0.0003:
                break
            trial, _ = host.query(samples + choice)
            if np.median(trial) >= np.median(d):
                break
            shift = choice
        placed += shift
        mat[:3, 3] += shift
        for field in ("shoulder_m", "cuff_m"):
            if field in audit:
                audit[field] = (np.array(audit[field]) + shift).tolist()
        dist, _ = host.query(samples + shift)
        audit["attachment"] = {
            "host": job["sew_to"],
            "method": "inward upper sleeve band or lower collar band to nearest host vertex",
            "median_before_mm": round(float(np.median(before)) * 1000, 2),
            "fit_shift_mm": (shift * 1000).round(2).tolist(),
            "p10_mm": round(float(np.percentile(dist, 10)) * 1000, 2),
            "median_mm": round(float(np.median(dist)) * 1000, 2),
            "within_5mm_fraction": round(float((dist <= 0.005).mean()), 3),
        }
    hosts[job["id"]] = cKDTree(placed)
    return mat, audit


def assembly_order(jobs):
    remaining = list(jobs)
    done = set()
    while remaining:
        ready = [
            job for job in remaining if not job.get("sew_to") or job["sew_to"] in done
        ]
        if not ready:
            raise ValueError("版片装配关系有环，或缺少宿主片")
        for job in ready:
            yield job
            done.add(job["id"])
            remaining.remove(job)


def isolate_single_sleeve(doc, data):
    """Drop a disconnected second full tube behind the requested sleeve, if measurable."""
    from scipy.ndimage import binary_dilation

    from .garment_native_folds import accessor, primitive_frames

    owner = {
        id(p): i for i, mesh in enumerate(doc["meshes"]) for p in mesh["primitives"]
    }
    roots = {"children": doc["scenes"][doc.get("scene", 0)]["nodes"]}
    pieces = [
        (
            owner[id(p)],
            trimesh.transform_points(
                accessor(doc, data, p["attributes"]["POSITION"]), frame
            ),
        )
        for p, frame in primitive_frames(doc, roots)
    ]
    vertices = np.vstack([v for _, v in pieces])
    depth = np.sort(vertices[:, 0])
    gaps = np.diff(depth)
    cut = np.argmax(gaps)
    height = np.ptp(vertices[:, 1])
    if gaps[cut] < 0.025 * height:
        return None
    plane = (depth[cut] + depth[cut + 1]) / 2
    near = vertices[:, 0] > plane
    if not 0.30 <= near.mean() <= 0.70:
        return None
    # Both clusters must form a volumetric, full-length sleeve and occupy
    # almost the same silhouette. This protects front/back cloth panels.
    bounds = np.ptp(vertices, axis=0)
    xy = vertices[:, [2, 1]]
    bins = np.round(
        (xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1.0e-8) * 95
    ).astype(int)
    silhouettes = []
    for side in (near, ~near):
        span = np.ptp(vertices[side], axis=0)
        if (
            span[1] < 0.90 * height
            or span[0] < 0.50 * span[2]
            or span[2] < 0.78 * bounds[2]
        ):
            return None
        silhouette = np.zeros((96, 96), bool)
        silhouette[tuple(bins[side].T)] = True
        silhouettes.append(binary_dilation(silhouette))
    a, b = silhouettes
    overlap = np.sum(a & b) / np.sum(a | b)
    if overlap < 0.82:
        return None
    keep = {i for i, v in pieces if v[:, 0].min() > plane}
    drop = {i for i, v in pieces if v[:, 0].max() < plane}
    if keep & drop or keep | drop != set(range(len(doc["meshes"]))):
        return None
    omitted = [doc["meshes"][i].get("name", str(i)) for i in sorted(drop)]
    remap = {i: j for j, i in enumerate(sorted(keep))}
    doc["meshes"] = [doc["meshes"][i] for i in sorted(keep)]
    for n in doc["nodes"]:
        if "mesh" in n:
            i = n.pop("mesh")
            if i in keep:
                n["mesh"] = remap[i]
    return {
        "omitted_provider_meshes": omitted,
        "projected_iou": round(float(overlap), 4),
        "depth_gap_over_height": round(float(gaps[cut] / height), 4),
        "reason": "同一袖任务生成两个沿景深隔开的完整袖筒，交付保留面向参考相机的一只",
    }

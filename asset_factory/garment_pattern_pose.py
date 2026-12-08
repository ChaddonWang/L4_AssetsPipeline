"""Fit a sewn garment to the reference sleeve direction and prepare its later A-pose."""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from trimesh.triangles import cross

from .cloth_mesh import read_mesh, updated_normals, write_mesh
from .cloth_ops import intersections
from .garment_cuffs import cuff_regions, fit_cuff_bands, measure_cuffs
from .garment_panels import long_sleeve_masks, source_view_labels, write_json
from .garment_preview import render
from .garment_silhouette import (
    HEIGHT,
    encoded,
    horizontal_correction,
    intersection_over_union,
    photo_mask,
    projection,
    sleeve_slopes,
)


def rotate_xy(vectors, angles):
    """Rotate point offsets, leaving depth unchanged."""
    cosine, sine = np.cos(angles), np.sin(angles)
    rotated = vectors.copy()
    rotated[:, 0] = cosine * vectors[:, 0] - sine * vectors[:, 1]
    rotated[:, 1] = sine * vectors[:, 0] + cosine * vectors[:, 1]
    return rotated


def reference_angles(photo):
    with Image.open(photo) as source:
        masks = long_sleeve_masks(ImageOps.exif_transpose(source), front_open=False)
    if not masks:
        return {}
    angles = {}
    for side, sign in (("right", -1), ("left", 1)):
        y, x = np.nonzero(masks[side + "_sleeve_f"])
        low, high = np.quantile(y, [0.03, 0.97])
        span = high - low
        centers = []
        for fraction in (0.23, 0.83):
            band = abs(y - (low + fraction * span)) <= 0.07 * span
            centers.append([np.median(x[band]), np.median(y[band])])
        dx, dy = np.subtract(*centers[::-1])
        if dy > 0 and np.isfinite(dx):
            angles[side] = float(np.degrees(np.arctan2(sign * dx, dy)))
    return angles


def sleeve_regions(points, faces, labels):
    """Use real sewn sleeve/torso junctions and existing cuff rings."""
    regions = {}
    for side, sign in (("right", -1), ("left", 1)):
        sleeve = np.char.startswith(labels, side + "_sleeve_")
        sleeve |= np.char.startswith(labels, "sl_" + side + "_cuff")
        if not sleeve.any():
            continue
        seam = np.intersect1d(faces[sleeve], faces[~sleeve])
        if len(seam) < 4:
            continue
        triangles = faces[sleeve]
        links, counts = np.unique(
            np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
            return_counts=True,
            axis=0,
        )
        free = np.setdiff1d(links[counts == 1], seam)
        cuff = free[points[free, 1] < points[seam, 1].min()]
        if len(cuff) < 4:
            continue
        vertices = np.unique(triangles)
        edge_lengths = np.linalg.norm(points[links[:, 0]] - points[links[:, 1]], axis=1)
        edges = np.searchsorted(vertices, links)
        graph = coo_matrix((edge_lengths, edges.T), shape=(len(vertices),) * 2).tocsr()
        distance = dijkstra(
            graph + graph.T, indices=np.searchsorted(vertices, seam), min_only=True
        )
        if (
            not np.isfinite(distance).all()
            or (span := np.quantile(distance, 0.99)) <= 0
        ):
            continue
        pivot = points[seam].mean(0)
        pivot[1] += 0.20 * np.ptp(points[seam, 1])
        regions[side] = {
            "vertices": vertices,
            "sleeve_faces": sleeve,
            "cuff": cuff,
            "pivot": pivot,
            "sign": sign,
            "dist": distance / span,
        }
    return regions


def cuff_angle(points, region):
    delta = points[region["cuff"]].mean(0) - region["pivot"]
    return float(np.degrees(np.arctan2(region["sign"] * delta[0], -delta[1])))


def clearance_at_cuff(points, faces, region):
    body = np.unique(faces[~region["sleeve_faces"]])
    distance = cKDTree(points[body]).query(points[region["cuff"]])[0]
    return float(np.percentile(distance, 10))


def contact_ids(points, faces):
    return set(intersections(points, faces, np.arange(len(faces))))


def fit_reference(points, faces, regions, requested):
    """Keep the shared armhole IDs fixed while relaxing the attached sleeve."""
    before = contact_ids(points, faces)
    normals = cross(points[faces])
    height = np.ptp(points[:, 1])
    rotations = np.zeros(len(points))
    fitted = points.copy()
    for side, region in regions.items():
        if side not in requested:
            continue
        current = cuff_angle(points, region)
        delta = np.clip(requested[side], -8, 62) - current
        if abs(delta) < 1.5:
            continue
        idx, pivot, sign = region["vertices"], region["pivot"], region["sign"]
        distance = region["dist"]
        # Ease the underarm over the full sleeve. If bringing it next to the
        # bodice creates a collision, keep a small outward clearance at the bend.
        u = np.minimum(distance / 0.84, 1)
        weight = u * u * (3 - 2 * u)
        bump = weight * np.sin(np.pi * 0.85 * np.minimum(distance, 1))
        for fraction in (1.0, 0.82, 0.64, 0.46, 0.27):
            angles = np.radians(sign * delta * fraction) * weight
            shifted = pivot + rotate_xy(points[idx] - pivot, angles)
            for gap in (0.0, 0.018, 0.032, 0.050, 0.072, 0.10):
                fitted[idx] = shifted
                fitted[idx, 0] += sign * height * gap * bump
                # An XY rotation can change the normal, but the dot product
                # stays positive for a healthy turn under 90 degrees.
                if np.any(np.einsum("ij,ij->i", normals, cross(fitted[faces])) <= 0):
                    continue
                if not contact_ids(fitted, faces) - before:
                    rotations[idx] = angles
                    break
            else:
                continue
            break
        else:
            fitted[idx] = points[idx]
    return fitted, rotations


def calibrate_silhouette(
    reference,
    neutral,
    rotations,
    faces,
    target,
    *,
    front_open=False,
    cuffs=None,
    supported=False,
    sleeved=False,
):
    """Fit positions in photo space and carry accepted corrections into A-pose."""
    pixels, height = encoded(reference)
    source = projection(pixels, faces)
    before = intersection_over_union(source, target)
    shift, internal_rows = horizontal_correction(source, target, pixels, sleeved=sleeved)
    if front_open:
        # The two thin overlapping placket edges are very close in depth.
        # Fade to zero there so the row warp cannot cross their triangles.
        from .garment_silhouette import WIDTH

        distance = abs(pixels[:, 0] - (WIDTH - 1) * 0.5) / HEIGHT
        u = np.clip((distance - 0.047) / 0.11, 0, 1)
        shift *= u * u * (3 - 2 * u)
    audit = {
        "status": "retained",
        "front_iou_before": before,
        "front_iou_after": before,
        "matching_gap_rows": internal_rows,
        "accepted_scale": 0.0,
    }
    delta = np.zeros_like(reference)
    delta[:, 0] = shift * (height / (HEIGHT - 1))
    transferred = rotate_xy(delta, -rotations)
    reference_normals = cross(reference[faces])
    neutral_normals = cross(neutral[faces])
    prior_reference = contact_ids(reference, faces)
    prior_neutral = contact_ids(neutral, faces)
    for scale in (1.0, 0.8, 0.6, 0.4, 0.2):
        fitted = reference + scale * delta
        final = neutral + scale * transferred
        cuff_audit = {}
        if cuffs:
            cuff_audit = {"row_warp": measure_cuffs(fitted, cuffs)}
            fitted = fit_cuff_bands(reference, fitted, cuffs, supported=supported)
            final = fit_cuff_bands(neutral, final, cuffs)
            cuff_audit["protected"] = measure_cuffs(fitted, cuffs)
        adjusted_pixels = pixels.copy()
        adjusted_pixels += (fitted - reference)[:, :2] * [
            (HEIGHT - 1) / height,
            -(HEIGHT - 1) / height,
        ]
        score = intersection_over_union(projection(adjusted_pixels, faces), target)
        if score < before + 0.005:
            continue
        for old_normals, candidate, existing in (
            (reference_normals, fitted, prior_reference),
            (neutral_normals, final, prior_neutral),
        ):
            if np.any(np.einsum("ij,ij->i", old_normals, cross(candidate[faces])) <= 0):
                break
            if contact_ids(candidate, faces) - existing:
                break
        else:
            return (
                fitted,
                final,
                {
                    **audit,
                    "status": "applied",
                    "front_iou_after": score,
                    "accepted_scale": scale,
                    "moved_points": int(
                        np.count_nonzero(np.any(fitted != reference, axis=1))
                    ),
                    **({"cuff_protection": cuff_audit} if cuff_audit else {}),
                },
            )
    return reference, neutral, audit


def export_pose(inputs, folder, mesh, points, key, report):
    model, bundle = inputs["model"], inputs["asset_files"]
    src, root = Path(model["path"]), Path(bundle["path"])
    dest = folder / root.name
    shutil.copytree(root, dest)
    target = dest / src.relative_to(root)
    target = target.with_stem(target.stem + "_" + key)
    mesh.points = points
    updated_normals(mesh)
    write_mesh(target, mesh, preserve_records=True)
    saved = read_mesh(target, native=True)
    if (
        saved.faces != mesh.faces
        or saved.uv != mesh.uv
        or saved.libraries != mesh.libraries
        or not np.array_equal(saved.points, points)
    ):
        raise ValueError("服装姿态输出的点序、面角 UV 或材质与输入不一致")
    report["geometry_obj"] = str(target)
    write_json(dest / "report.json", report)
    return {
        "model": {**model, "path": str(target)},
        "asset_files": {
            **bundle,
            "path": str(dest),
            "primary_file": str(target.relative_to(dest)),
        },
        "report": report,
    }


def match_reference(inputs, folder):
    source_view = source_view_labels(inputs["object"], len(inputs["images"]))
    front = next(
        (path for view, path in zip(source_view, inputs["images"]) if view == "front"),
        None,
    )
    mesh = read_mesh(inputs["model"]["path"], native=True)
    points = mesh.points
    faces = np.asarray([face.points for face in mesh.faces])
    labels = np.asarray([face.labels[1] for face in mesh.faces])
    regions = sleeve_regions(points, faces, labels)
    cuffs = cuff_regions(points, faces, labels, regions)
    import json

    plan_path = Path(inputs["asset_files"]["path"]) / "pattern" / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    target = photo_mask(front) if front else None
    angles = reference_angles(front) if regions and front else {}
    if regions and target is not None and not angles:
        angles = sleeve_slopes(target)
    fitted, rotations = (
        fit_reference(points, faces, regions, angles)
        if angles
        else (points, np.zeros(len(points)))
    )
    neutral = points
    silhouette = {"status": "no_reliable_front_mask"}
    if target is not None:
        fitted, neutral, silhouette = calibrate_silhouette(
            fitted,
            points,
            rotations,
            faces,
            target,
            front_open=bool(plan.get("front_open")),
            cuffs=cuffs,
            sleeved=bool(regions),
            supported=(
                len(source_view) == 1
                and inputs["object"].get("cuff_section") == "supported"
                and plan.get("parameters", {}).get("sleeve.cuff.type") == "CuffBand"
            ),
        )
    if (
        target is not None
        and plan.get("parameters", {}).get("meta.upper")
        and plan.get("parameters", {}).get("meta.wb")
    ):
        from .garment_hem import fit_band

        candidate = fit_band(fitted, faces, labels, target)
        shift = candidate - fitted

        def safe(before, after):
            normals = np.einsum("ij,ij->i", cross(before[faces]), cross(after[faces]))
            return (normals > 0).all() and not (
                contact_ids(after, faces) - contact_ids(before, faces)
            )

        if np.any(shift):
            for amount in (1.0, 0.75, 0.5, 0.25):
                delta = amount * shift
                if safe(fitted, fitted + delta) and safe(neutral, neutral + delta):
                    fitted, neutral = fitted + delta, neutral + delta
                    silhouette["hem_profile_scale"] = amount
                    break
    report = {
        **inputs["report"],
        "pose_stage": "reference",
        "reference_pose": {
            "method": "measured front silhouette with anchored sewn armholes",
            "photo_angles_deg": angles,
            "fitted_angles_deg": {k: cuff_angle(fitted, r) for k, r in regions.items()},
            "moved_vertices": int(np.count_nonzero(np.any(fitted != points, axis=1))),
            "front_silhouette": silhouette,
            "front_photo": str(front) if front else None,
        },
    }
    report["bounds_cm"] = np.ptp(fitted, axis=0).tolist()
    result = export_pose(inputs, folder, mesh, fitted, "reference", report)
    motion = (
        Path(result["asset_files"]["path"]) / "pattern" / "reference_pose_motion.npz"
    )
    np.savez_compressed(
        motion, neutral=neutral, reference=fitted, rotation=rotations, faces=faces
    )
    preview = motion.parent.parent / "Previews" / (inputs["model"]["asset_id"] + ".png")
    render(
        preview,
        fitted,
        faces,
        np.full((len(faces), 3), 204),
        np.zeros(len(faces), bool),
    )
    return {**result, "images": [str(preview)]}


def make_apose(inputs, folder):
    path = Path(inputs["asset_files"]["path"]) / "pattern" / "reference_pose_motion.npz"
    with np.load(path) as motion:
        neutral, reference, rotations, original_faces = (
            motion[key] for key in ("neutral", "reference", "rotation", "faces")
        )
    mesh = read_mesh(inputs["model"]["path"], native=True)
    points = mesh.points
    faces = np.asarray([face.points for face in mesh.faces])
    # A structural skirt flounce may append independent vertices and faces
    # before Tripo transfer. It has no sleeve motion and shares no shoulder.
    if len(points) < len(reference) or not np.array_equal(
        faces[: len(original_faces)], original_faces
    ):
        raise ValueError("A-pose 需要参考姿态原有的版片拓扑和点序")
    if len(points) > len(reference):
        extra = points[len(reference) :]
        neutral = np.vstack((neutral, extra))
        reference = np.vstack((reference, extra))
        rotations = np.pad(rotations, (0, len(extra)))
    labels = np.asarray([face.labels[1] for face in mesh.faces])
    regions = sleeve_regions(neutral, faces, labels)
    # Carry the accepted reference detail into the A-pose in each point's local
    # orientation. The torso and unrelated details retain their original positions.
    offset = rotate_xy(points - reference, -rotations)
    neutral_face_normals = cross(neutral[faces])
    existing = contact_ids(points, faces)
    changing = np.any(neutral != reference, axis=1)
    moving_faces = changing[faces].any(1)
    for scale in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        new = points.copy()
        new[changing] = neutral[changing] + scale * offset[changing]
        orientation = np.einsum("ij,ij->i", neutral_face_normals, cross(new[faces]))
        if np.any(orientation[moving_faces] <= 0):
            continue
        if not contact_ids(new, faces) - existing:
            break
    else:
        raise ValueError("A-pose 无法在保持拓扑时通过翻面与自交检查")
    report = {
        **inputs["report"],
        "pose_stage": "A-pose",
        "reference_geometry_obj": inputs["model"]["path"],
        "apose": {
            "detail_scale_on_moving_sleeves": scale,
            "reference_angles_deg": {
                k: cuff_angle(points, r) for k, r in regions.items()
            },
            "apose_angles_deg": {k: cuff_angle(new, r) for k, r in regions.items()},
            "cuff_to_other_panel_p10_cm_before": {
                k: clearance_at_cuff(points, faces, r) for k, r in regions.items()
            },
            "cuff_to_other_panel_p10_cm_after": {
                k: clearance_at_cuff(new, faces, r) for k, r in regions.items()
            },
            "moved_vertices": int(np.count_nonzero(np.any(new != points, axis=1))),
            "max_displacement_cm": float(np.linalg.norm(new - points, axis=1).max()),
            "faces_uv_material_unchanged": True,
        },
    }
    return export_pose(inputs, folder, mesh, new, "apose", report)

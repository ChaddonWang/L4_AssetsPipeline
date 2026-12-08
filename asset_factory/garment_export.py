"""Deliver a Y-up, centimetre OBJ with material seams and its editable 2D pattern."""
import json
import shutil

import numpy as np
import trimesh

from .cloth_mesh import read_mesh
from .garment_finish import fit_buttoned_front, fold_lapel, relax_foldovers
from .garment_preview import render
from .garment_pockets import add_placket, add_pockets, add_v_binding
from .cloth_ops import intersections


def material_role(panel):
    if panel.endswith("_flap"):
        return "flap"
    if "_pocket_" in panel:
        return "pocket"
    if panel.startswith("button_"):
        return "button"
    if panel.startswith("wb_"):
        return "waistband"
    for role in ("collar", "cuff", "placket"):
        if role in panel.lower():
            return role
    return "fabric"


def subdivide_cloth(points, faces):
    """Apply Loop subdivision with the two true boundary edges at each opening."""
    edges = np.sort(trimesh.geometry.faces_to_edges(faces), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("细分前发现非流形缝线")
    refined, children = trimesh.remesh.subdivide_loop(points, faces)
    boundary = unique[counts == 1]
    ends = boundary.ravel()
    degree = np.bincount(ends, minlength=len(points))
    sums = np.zeros_like(points)
    np.add.at(sums, ends, points[boundary[:, ::-1].ravel()])
    rim = np.flatnonzero(degree == 2)
    refined[rim] = .75 * points[rim] + .125 * sums[rim]
    corners = np.flatnonzero((degree > 0) & (degree != 2))
    refined[corners] = points[corners]
    return refined, children


def export_raw(folder, pattern_dir, plan, *, buttoned=False):
    name = plan["name"]
    data = np.load(folder / "sewn.npz")
    points = np.load(folder / "posed_cm.npy")
    faces, uv, corners = data["faces"], data["uv"], data["face_uv"]
    labels, face_panel = list(data["names"]), data["panel"]
    facing_fit = 0.
    if buttoned:
        points, facing_fit = fit_buttoned_front(points, faces, np.asarray(labels)[face_panel], data)
    params = plan["parameters"]
    if params.get("collar.component.style") == "SimpleLapel" and not params.get("collar.component.lapel_standing", False):
        points = fold_lapel(points, faces, labels, face_panel)
    elif plan.get("turn_down_leaf") and any(n.endswith("_leaf") for n in labels):
        points = fold_lapel(points, faces, labels, face_panel, separate_leaf=True)
    points, repairs = relax_foldovers(points, faces)
    # Subdivide the assembled cloth once, but interpolate UVs on each original
    # pattern island. Both routines emit four children per triangle in corner order.
    points, faces = subdivide_cloth(points, faces)
    packed, corners = trimesh.remesh.subdivide(np.column_stack((uv, np.zeros(len(uv)))), corners)
    uv = packed[:, :2]
    face_panel = np.repeat(face_panel, 4)
    points, faces, uv, corners, labels, face_panel, attachments = add_pockets(
        plan, points, faces, uv, corners, labels, face_panel)
    if (plan.get("placket_cm") and not plan.get("front_open")) or (plan.get("front_open") and plan.get("buttons")):
        if not attachments:
            uv *= .8
        points, faces, uv, corners, labels, face_panel = add_placket(plan, data, points, faces, uv, corners, labels, face_panel)
        if plan.get("turn_down_leaf") and params.get("collar.f_collar") == "VNeckHalf" and any(
                "外层" in text and "v" in text.lower() for text in plan["observed"]):
            points, faces, uv, corners, labels, face_panel = add_v_binding(
                points, faces, uv, corners, labels, face_panel)
    root = folder / name
    raw = root / "3d_raw"
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / (name + "_raw.obj")
    mtl = raw / (name + ".mtl")
    palette = {"fabric": plan["color"], **plan.get("trim_colors", {})}
    materials = [role if (role := material_role(label)) in palette else "fabric" for label in labels]
    palette = {role: bytes.fromhex(palette[role][1:]) for role in dict.fromkeys(["fabric", *materials])}
    with mtl.open("w", encoding="utf-8") as stream:
        for role, rgb in palette.items():
            stream.write(f"newmtl {role}\nKd " + " ".join(f"{c/255:.5f}" for c in rgb) + "\n")
    panel_colors = np.array([list(palette[m]) for m in materials], dtype=np.uint8)
    posed = trimesh.Trimesh(points, faces, process=False)
    normals = posed.vertex_normals
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"# cm, Y up, front +Z\nmtllib {mtl.name}\no {name}\nusemtl fabric\ns 1\n")
        np.savetxt(stream, points, fmt="v %.7f %.7f %.7f")
        np.savetxt(stream, uv, fmt="vt %.9f %.9f")
        np.savetxt(stream, normals, fmt="vn %.9f %.9f %.9f")
        previous = None
        for tri, tex, panel in zip(faces, corners, face_panel, strict=True):
            if panel != previous:
                stream.write(f"g {labels[panel]}\nusemtl {materials[panel]}\n")
                previous = panel
            stream.write("f " + " ".join(f"{i+1}/{j+1}/{i+1}" for i, j in zip(tri, tex)) + "\n")
    mesh = read_mesh(path, native=True)
    if (not np.allclose(mesh.points, points, atol=5.1e-8, rtol=0) or not np.array_equal([f.points for f in mesh.faces], faces)
            or not np.array_equal([f.uv for f in mesh.faces], corners) or not np.allclose(mesh.uv, uv)):
        raise ValueError("OBJ 回读与缝合版片不一致")
    if np.min(posed.area_faces) < 1.e-9:
        raise ValueError("缝合服装包含退化面")
    counts = np.bincount(posed.edges_unique_inverse)
    if np.any(counts > 2) or not np.any(counts == 1):
        raise ValueError("缝线非流形或缺少穿衣开口")
    if not posed.is_winding_consistent:
        raise ValueError("缝线两侧绕序不一致")
    shutil.copytree(pattern_dir, root / "pattern", dirs_exist_ok=True)
    if attachments:
        (root / "pattern/pocket_stitches.json").write_text(json.dumps(attachments, indent=2), encoding="utf-8")
    preview = root / "Previews" / (name + ".png")
    preview.parent.mkdir(exist_ok=True)
    pocket_faces = np.array(["_pocket_" in label or label == "placket" for label in labels])[face_panel]
    render(preview, points, faces, panel_colors[face_panel], pocket_faces)
    hits = intersections(points, faces, np.arange(len(faces)))
    report = {"geometry_status": "review_self_intersections" if hits else "checked",
              "material_by_panel": dict(zip(labels, materials)),
              "target_length_cm": plan.get("body_length_cm"), "contact_repair_counts": repairs,
              "solver": "Houdini Vellum", "body": "GarmentCode mean_all / A-pose", "unit": "cm", "up": "Y",
              "panels": labels, "vertices": len(points), "triangles": len(faces), "bounds_cm": np.ptp(points, axis=0).tolist(),
              "self_intersecting_faces": len(hits),
              "pocket_attachments": len(attachments), "boundary_edges": int((counts == 1).sum()), "unmodeled": plan["unmodeled"]}
    if buttoned:
        report["buttoned_facing_fit"] = facing_fit
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"model": {"path": str(path), "asset_id": name, "meters_per_unit": .01, "up_axis": "Y",
                      "vertex_count": len(points), "polygon_count": len(faces)},
            "asset_files": {"path": str(root), "primary_file": path.relative_to(root).as_posix()},
            "images": [str(preview)], "report": report}

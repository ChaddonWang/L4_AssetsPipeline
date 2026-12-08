"""Bounded, editable CSG in metres. All assembly tests use closed solids."""
from itertools import combinations
import math
import re

import manifold3d as mf
import numpy as np
import trimesh

from .cloth_ops import intersections


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", value):
        raise ValueError(f"无效的部件、资产或材质 ID {value!r}")
    return value


def number(value, low, high, label):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{label} 需要 {low} 至 {high} 的有限数值")
    return float(value)


def vector(value, low, high, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} 需要 XYZ 三个数值")
    return [number(n, low, high, label) for n in value]


def primitive(op, detailed):
    size = np.array(vector(op["size_m"], .0001, 30, "size_m"))
    center = vector(op["center_m"], -30, 30, "center_m")
    rotation = vector(op.get("rotation_deg", [0, 0, 0]), -360, 360, "rotation_deg")
    segments = 64 if detailed else 24
    shape = op["shape"]
    if shape == "box":
        bevel = number(op.get("bevel_m", 0), 0, size.min() * .49999, "bevel_m")
        if detailed and bevel:
            base = mf.Manifold.cube(size - 2 * bevel, True)
            solid = base.minkowski_sum(mf.Manifold.sphere(bevel, 16)).hull()
        else:
            solid = mf.Manifold.cube(size, True)
    elif shape == "rounded_plate":
        radius = number(op["radius_m"], 0, min(size[:2])*.49999, "radius_m")
        profile = mf.CrossSection.square(size[:2]-2*radius, center=True)
        if radius:
            profile = profile.offset(radius, circular_segments=32 if detailed else 8)
        solid = profile.extrude(size[2]).translate([0, 0, -size[2]/2])
    elif shape == "cylinder":
        radial = op.get("radial_segments",segments)
        if type(radial) is not int or not 12<=radial<=128:
            raise ValueError("圆柱径向分段须为 12–128 的整数")
        segments=min(segments,radial)
        solid = mf.Manifold.cylinder(1, .5, circular_segments=segments, center=True).scale(size)
    elif shape == "ellipsoid":
        solid = mf.Manifold.sphere(.5, segments).scale(size)
    else:
        raise ValueError(f"未知 CAD 基本形状 {shape}")
    return solid.rotate(rotation).translate(center)


def validate_materials(palette):
    if not isinstance(palette, dict) or not 1 <= len(palette) <= 64:
        raise ValueError("需要 1–64 项材质")
    for key, mat in palette.items():
        identifier(key)
        if not re.fullmatch(r"#[a-fA-F0-9]{6}", mat["color"]) or mat["finish"] not in ("plain", "wood", "brushed", "woven", "stone", "lacquer"):
            raise ValueError(f"{key} 的材质色值或表面工艺无效")
        for field in ("metallic", "roughness"):
            number(mat[field], 0, 1, field)


def build(design, detailed, *, raw_dir=None):
    identifier(design["asset_id"])
    vector(design["size_m"], .001, 30, "整机 size_m")
    palette = design["materials"]
    validate_materials(palette)
    if not isinstance(design["parts"], list) or not 2 <= len(design["parts"]) <= 96:
        raise ValueError("需要 2–96 个可编辑零件")
    parts = {}
    for part in design["parts"]:
        key = identifier(part["id"])
        try:
            identifier(part["owner"])
            number(part.get("uv_rotation_deg", 0), -360, 360, "uv_rotation_deg")
            number(part.get("uv_tile_m", .32), .001, 30, "uv_tile_m")
            origin = vector(part["origin_m"], -30, 30, "origin_m")
            if key in parts or part["material"] not in palette:
                raise ValueError("部件重名或材质未定义")
            ops = part["solids"]
            if not isinstance(ops, list) or not 1 <= len(ops) <= 48 or ops[0]["op"] != "add":
                raise ValueError("需要 1–48 个按序构造的实体，首项为 add")
            extra = part.get("detail_solids", [])
            if not isinstance(extra, list) or len(extra) > 48:
                raise ValueError("detail_solids 至多 48 项")
            if detailed:
                ops = ops + extra
            solid = mf.Manifold()
            for op in ops:
                body = primitive(op, detailed)
                if op["op"] == "add":
                    solid = solid + body
                elif op["op"] == "cut":
                    solid = solid - body
                else:
                    raise ValueError("布尔操作须为 add 或 cut")
            if solid.status() != mf.Error.NoError or solid.volume() <= 0 or len(solid.decompose()) != 1:
                raise ValueError("布尔结果为空或存在分离的实体，请拆分零件或调整切口")
            if "linear_transform" in part:
                linear = np.array([vector(row, -10, 10, "linear_transform") for row in part["linear_transform"]])
                if linear.shape != (3, 3) or np.linalg.det(linear) <= 1e-6:
                    raise ValueError("部件坐标变换必须为非退化的右手系")
                solid = solid.transform(np.column_stack((linear, [0.,0.,0.])))
            solid = solid.translate(origin)
            if part.get("raw_skin"):
                if raw_dir is None:
                    raise ValueError("缺少重拓扑用的原模分件")
                from .furniture_raw import as_solid
                with np.load(raw_dir/(key+".npz")) as data:
                    cutter = as_solid(trimesh.Trimesh(data["points"],data["faces"],process=False))
                solid = (solid-cutter).simplify()
                if solid.status()!=mf.Error.NoError or solid.volume()<=0 or len(solid.decompose())!=1:
                    raise ValueError("原模分件套合后实体无效")
            parts[key] = solid
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{key} · {exc}") from exc
    return parts


def triangle_mesh(solid, *, precision64=False):
    raw = solid.to_mesh64() if precision64 else solid.to_mesh()
    return trimesh.Trimesh(vertices=raw.vert_properties[:, :3], faces=raw.tri_verts, process=False)


def geometry_report(mesh):
    bad = intersections(mesh.vertices, mesh.faces, np.arange(len(mesh.faces)))
    return {"triangles": len(mesh.faces), "watertight": bool(mesh.is_watertight),
            "outward": bool(mesh.is_winding_consistent and mesh.volume > 0),
            "degenerate": int(np.count_nonzero(~mesh.nondegenerate_faces(height=1e-10))),
            "self_intersecting_faces": len(bad)}


def overlap(a, b):
    ba, bb = np.array(a.bounding_box()).reshape(2, 3), np.array(b.bounding_box()).reshape(2, 3)
    # Authored USD points are float32 in their part frames. At a shared face,
    # translation can move a round-tripped bound by one point-coordinate ULP.
    magnitude = np.maximum(abs(ba).max(axis=0), abs(bb).max(axis=0))
    tolerance = np.spacing(magnitude.astype("float32"))
    if np.any(np.minimum(ba[1], bb[1]) - np.maximum(ba[0], bb[0]) <= tolerance):
        return 0.
    return (a ^ b).volume()


def inspect_assembly(design, parts, meshes):
    errors, components, gaps, sweeps = [], {}, [], []
    for key, solid in parts.items():
        facts = geometry_report(meshes[key])
        components[key] = facts
        if not facts["watertight"] or not facts["outward"] or facts["degenerate"] or facts["self_intersecting_faces"]:
            errors.append(f"{key} · 水密、面绕序、退化面或自交检查失败 {facts}")
    # Record each part's closest neighbour so the review can distinguish a designed seam from a floating part.
    nearest = {key: (math.inf, "") for key in parts}
    boxes = {key: np.array(s.bounding_box()).reshape(2, 3) for key, s in parts.items()}
    for (a, sa), (b, sb) in combinations(parts.items(), 2):
        ba, bb = boxes[a], boxes[b]
        lower_bound = np.linalg.norm(np.maximum(0, np.maximum(ba[0] - bb[1], bb[0] - ba[1])))
        limit = max(nearest[a][0], nearest[b][0])
        if lower_bound < limit:
            # Any pair of points in the two bounding boxes is closer than this diagonal.
            diameter = np.linalg.norm(np.maximum(ba[1], bb[1]) - np.minimum(ba[0], bb[0]))
            gap = sa.min_gap(sb, diameter + 1e-5)
            nearest[a] = min(nearest[a], (gap, b))
            nearest[b] = min(nearest[b], (gap, a))
        volume = overlap(sa, sb)
        if volume > min(sa.volume(), sb.volume()) * 1e-6:
            errors.append(f"{a} / {b} · 实体重叠 {volume:.8g} m³")
    bounds = np.array(list(boxes.values()))
    lo, hi = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    size = hi - lo
    if np.any(np.abs(size - design["size_m"]) > np.maximum(.002, .02 * size)):
        errors.append(f"装配尺寸 {size.tolist()} m 与设计 {design['size_m']} m 不符")
    if abs(lo[2]) > .002:
        errors.append(f"装配底部 Z={lo[2]:.5f} m，请核对地面基准")
    pairs = design["clearances"]
    if not isinstance(pairs, list) or len(pairs) > 128:
        raise ValueError("clearances 需要至多 128 对净空")
    owners = {p["id"]: p["owner"] for p in design["parts"]}
    for pair in pairs:
        a, b = pair["a"], pair["b"]
        required = number(pair["min_m"], .00001, 10, "min_m")
        if a == b or a not in parts or b not in parts:
            raise ValueError(f"净空零件对无效 {a} / {b}")
        distance = parts[a].min_gap(parts[b], float(np.linalg.norm(size)) + required)
        gaps.append({"a": a, "b": b, "measured_m": distance, "required_m": required})
        if distance + 1e-7 < required:
            errors.append(f"{a} / {b} · 净空 {distance:.5f} m 小于 {required:.5f} m")
    if len(set(owners.values())) > 1 and not any(owners[p["a"]] != owners[p["b"]] for p in pairs):
        errors.append("装配含多个独立组，请指定组间功能净空")
    motions = design.get("sweeps", [])
    if not isinstance(motions, list) or len(motions) > 8:
        raise ValueError("sweeps 需要至多 8 项美术姿态抽查")
    completed_poses = {}
    for motion in motions:
        owner = motion["owner"]
        moving = [k for k in parts if owners[k] == owner]
        fixed = [k for k in parts if owners[k] != owner]
        if not moving or not fixed:
            raise ValueError(f"姿态抽查需要独立的装配组 {owner}")
        pivot = np.array(vector(motion["pivot_m"], -30, 30, "pivot_m"))
        turns = np.array(vector(motion["turn_deg"], -180, 180, "turn_deg"))
        slide = np.array(vector(motion.get("slide_m", [0, 0, 0]), -10, 10, "slide_m"))
        steps = max(math.ceil(abs(turns).max() / 5), math.ceil(np.linalg.norm(slide) / .02))
        if not 1 <= steps <= 128:
            raise ValueError(f"{owner} 的姿态抽查行程为空或过大")
        released = motion.get("released_owners", [])
        if not isinstance(released, list) or any(o not in completed_poses or o == owner for o in released):
            raise ValueError("解扣姿态须引用已检查过的卡舌 owner")
        obstacles = {k: completed_poses[owners[k]][k] if owners[k] in released else parts[k] for k in fixed}
        hits = []
        for step in range(1, steps + 1):
            t = step / steps
            for a in moving:
                placed = parts[a].translate(-pivot).rotate(turns * t).translate(pivot + slide * t)
                for b in fixed:
                    if overlap(placed, obstacles[b]) > min(parts[a].volume(), parts[b].volume()) * 1e-6:
                        hits.append({"fraction": t, "moving": a, "obstacle": b})
            if hits:
                break
        completed_poses[owner] = {k: parts[k].translate(-pivot).rotate(turns).translate(pivot+slide) for k in moving}
        sweeps.append({"owner": owner, "released_owners": released, "samples_planned": steps, "first_contacts": hits})
        if hits:
            errors.append(f"{owner} 的装配姿态抽查有穿透 {hits[0]}")
    hardware = design.get("mechanism")
    engagement = []
    if hardware:
        by_owner = {m["owner"]:m for m in motions}
        for hinge in hardware["hinges"]:
            pin_id, leaf = hinge["pin"], hinge["moving"]
            fixed_ids = hinge["fixed"]
            pin = parts[pin_id]
            swing = by_owner.get(owners[leaf])
            if not swing or not fixed_ids:
                errors.append(f"{leaf} 缺少独立转动组或固定卷节")
                continue
            direction = np.asarray(swing["turn_deg"], dtype=float)
            if np.count_nonzero(direction)!=1:
                errors.append(f"{leaf} 需要单轴旋转")
                continue
            axis = int(np.argmax(abs(direction)))
            across = np.arange(3)!=axis
            center = boxes[pin_id].mean(axis=0)
            pin_span = np.ptp(boxes[pin_id],axis=0)
            # Require actual material around the pin, with an axial span in common.
            for barrel in [leaf,*fixed_ids]:
                limits = boxes[barrel]
                axial = min(limits[1,axis],boxes[pin_id][1,axis])-max(limits[0,axis],boxes[pin_id][0,axis])
                if (axial<=0 or np.any(limits[0,across]>=center[across]) or np.any(limits[1,across]<=center[across])
                        or overlap(pin,parts[barrel])>pin.volume()*1e-6
                        or pin.min_gap(parts[barrel],max(pin_span))>max(pin_span[across])*.5):
                    errors.append(f"{pin_id} / {barrel} 轴孔配合错误")
            if (not np.allclose(center[across],np.asarray(swing["pivot_m"])[across],atol=1e-5)
                    or owners[pin_id]==owners[leaf] or any(owners[k]!=owners[pin_id] for k in fixed_ids)):
                errors.append(f"{pin_id} 的轴心或卷节归属错误")
        for snap in hardware["snaps"]:
            latch, keeper = snap["tongue"],snap["keeper"]
            swing = by_owner.get(owners[keeper])
            if not swing:
                errors.append(f"{keeper} 缺少解扣后的开盖路径")
                continue
            pivot = np.asarray(swing["pivot_m"])
            direction = np.asarray(swing["turn_deg"],dtype=float)
            direction /= max(np.linalg.norm(direction),1e-12)
            retained = any(overlap(parts[keeper].translate(-pivot).rotate(direction*a).translate(pivot),
                                   parts[latch]) > parts[keeper].volume()*1e-6
                           for a in np.geomspace(.015,4,18))
            engagement.append({"tongue":latch,"keeper":keeper,"blocks_unreleased_opening":retained})
            if not retained or owners[latch] not in swing.get("released_owners",[]):
                errors.append(f"{latch} 缺少实际扣合或解扣姿态")
    return {"passed": not errors, "snap_engagement":engagement, "stage_errors": {str(i + 1): e for i, e in enumerate(errors)},
            "component_count": len(parts), "size_m": size.tolist(), "components": components,
            "nearest_neighbours": {key: {"part": other, "gap_m": gap} for key, (gap, other) in nearest.items()},
            "clearances": gaps, "sampled_poses": sweeps, "owners": owners}

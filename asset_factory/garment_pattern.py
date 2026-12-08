"""GarmentCode adapter. Run in its isolated NumPy 1.x interpreter."""
from copy import deepcopy
import json
import re
import sys
from pathlib import Path

import numpy as np


def fields(group, prefix=""):
    for key, value in group.items():
        path = prefix + key
        if "v" in value:
            yield path, value
        else:
            yield from fields(value, path + ".")


def neck_length(pattern):
    return sum(pattern._edge_as_curve(np.array(panel["vertices"]), edge).length()
               for name, panel in pattern.pattern["panels"].items() if "torso" in name
               for edge in panel["edges"] if "collar" in edge.get("label", ""))


def fit_length(pattern, draft, design, params, target, plan):
    from pygarment.pattern.rotation import euler_xyz_to_R

    # Adjust the main length slider while keeping trimmings and sleeve length fixed.
    lower = params["meta.bottom"]
    groups = {"Pants": "pants", "PencilSkirt": "pencil-skirt", "Skirt2": "skirt",
              "SkirtCircle": "flare-skirt", "AsymmSkirtCircle": "flare-skirt",
              "SkirtManyPanels": "flare-skirt", "SkirtLevels": "levels-skirt"}
    group = groups.get(lower) if lower else "shirt"
    if group is None:
        return pattern
    field = design[group]["length"]

    def length(current):
        ys, band = [], []
        for name, panel in current.pattern["panels"].items():
            if "sleeve" in name or "collar" in name or "hood" in name:
                continue
            verts = np.asarray(panel["vertices"])
            rot = np.asarray(euler_xyz_to_R(panel["rotation"]))
            target_y = band if params["meta.upper"] and not lower and name in ("wb_front", "wb_back") else ys
            target_y.extend(verts @ rot[1, :2] + panel["translation"][1])
        # The band is staged below the body with a gap before its top seam is sewn.
        return np.ptp(ys) + (np.ptp(band) if band else 0.)

    measured = length(pattern)
    for _ in range(3):
        if abs(measured - target) < 1.:
            break
        original = field["v"]
        field["v"] = float(np.clip(original + (target-measured) /
                             (38. if group == "shirt" else 80.), *field["range"]))
        if field["v"] == original:
            break
        pattern = draft()
        measured = length(pattern)
    plan["fitted_length_parameter"] = {group + ".length": field["v"]}
    plan["placed_pattern_length_cm"] = round(float(measured), 2)
    return pattern


def open_front(pattern, slit_cm):
    seams = pattern["stitches"]
    centre = {"left_ftorso", "right_ftorso"}
    matches = [s for s in seams if {e["panel"] for e in s[:2]} == centre]
    if not matches:
        raise ValueError("此版型没有可打开的前中缝")
    if not slit_cm:
        for seam in matches:
            for ref in seam[:2]:
                pattern["panels"][ref["panel"]]["edges"][ref["edge"]]["label"] = "placket_opening"
            seams.remove(seam)
        return
    if len(matches) != 1:
        raise ValueError("分段前中缝需单独确定短门襟位置")
    for side in matches[0][:2]:
        panel = pattern["panels"][side["panel"]]
        index = side["edge"]
        edge = panel["edges"][index]
        a, b = edge["endpoints"]
        pa, pb = np.asarray(panel["vertices"])[[a, b]]
        length = np.linalg.norm(pa - pb)
        if "curvature" in edge or slit_cm >= length:
            raise ValueError("短门襟超出直线前中缝")
        t = slit_cm / length if pa[1] > pb[1] else 1 - slit_cm / length
        mid = len(panel["vertices"])
        panel["vertices"].append(((1-t)*pa + t*pb).tolist())
        panel["edges"][index:index+1] = [dict(edge, endpoints=[a, mid]), dict(edge, endpoints=[mid, b])]
        for seam in seams:
            for e in seam[:2]:
                if e["panel"] == side["panel"] and e["edge"] > index:
                    e["edge"] += 1
        side["edge"] = index + int(pa[1] > pb[1])
        panel["edges"][index + int(pa[1] <= pb[1])]["label"] = "placket_opening"


def add_turn_down_leaf(pattern):
    """Cut a facing for the standing collar and stitch it along the exposed rim."""
    panels, stitches = pattern["panels"], pattern["stitches"]
    collars = {name for name in panels if name.endswith(("_collar_front", "_collar_back"))}
    if len(collars) != 4:
        raise ValueError("翻领外片需要完整的四片领座")
    sewn = {(ref["panel"], ref["edge"]) for pair in stitches for ref in pair[:2]}
    inner = [deepcopy(pair) for pair in stitches if all(ref["panel"] in collars for ref in pair[:2])]
    for name in sorted(collars):
        panel = deepcopy(panels[name])
        free, = [i for i in range(len(panel["edges"])) if (name, i) not in sewn]
        leaf = name + "_leaf"
        panel["translation"][2] += 2 if "front" in name else -2
        panels[leaf] = panel
        stitches.append([{"panel":name, "edge":free}, {"panel":leaf, "edge":free}, "right_wrong"])
    for pair in inner:
        for ref in pair[:2]:
            ref["panel"] += "_leaf"
        stitches.append(pair)


def make_pattern(plan, out, design, *, sewing_reference=False):
    from assets.bodies.body_params import BodyParameters
    from assets.garment_programs.meta_garment import MetaGarment

    if "unsupported" in plan:
        raise ValueError(str(plan["unsupported"]))
    name = plan["name"]
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
        raise ValueError("服装名须为小写英文、数字和下划线")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", plan["color"]) or plan["fabric"] not in ("light", "medium", "heavy"):
        raise ValueError("服装方案中的主色或面料等级无效")
    if type(plan["front_open"]) is not bool:
        raise ValueError("front_open 需要布尔值")
    for key in ("observed", "assumptions", "unmodeled"):
        if sewing_reference:
            plan.setdefault(key, [])
        if not isinstance(plan[key], list) or not all(isinstance(item, str) for item in plan[key]):
            raise ValueError(f"{key} 需要文本数组")
    options = dict(fields(design))
    params = plan["parameters"]
    if sewing_reference:
        # Some planners nest a parameter family such as sleeve or collar.
        # Copy only catalogued leaf values and prefer an explicit dotted key.
        for key in options.keys() - params.keys():
            parts = key.split(".")
            branch = params if parts[0] in params else plan
            for part in parts:
                if not isinstance(branch, dict) or part not in branch:
                    break
                branch = branch[part]
            else:
                params[key] = branch
        for group in {key.split(".")[0] for key in options}:
            if group in params and isinstance(params[group], dict):
                del params[group]
    if not {"meta.upper", "meta.bottom", "meta.wb"} <= params.keys():
        raise ValueError("版型方案需完整指定上身、下身及腰头")
    if not (params["meta.upper"] or params["meta.bottom"]):
        raise ValueError("请选择可生成的单件服装")
    for key, val in list(params.items()):
        if key not in options:
            raise ValueError(f"未知版型参数 {key}")
        field = options[key]
        if val is None and not key.startswith("meta.") and field["type"] != "select_null":
            # The planner may serialize unused optional sliders as null.
            del params[key]
            continue
        limits = field["range"]
        if field["type"] in ("float", "int"):
            if sewing_reference and type(val) in (int, float) and np.isfinite(val):
                fitted = min(max(val, min(limits)), max(limits))
                if fitted != val:
                    plan.setdefault("reference_parameter_adjustments", {})[key] = {"planned": val, "applied": fitted}
                    params[key] = val = fitted
            valid = type(val) in (int, float) and min(limits) <= val <= max(limits)
            if valid and field["type"] == "int":
                val = int(round(val))
                params[key] = val
        else:
            valid = (field["type"] == "select_null" and val is None) or any(type(val) is type(x) and x == val for x in limits)
        if not valid:
            raise ValueError(f"{key}={val} 超出版型范围 {limits}")
        field["v"] = val

    body = BodyParameters("assets/bodies/mean_all.yaml")

    def draft():
        piece = MetaGarment(name, body, deepcopy(design))
        piece.assert_total_length()
        return piece.assembly()

    pattern = draft()
    target_length = plan.get("body_length_cm")
    if target_length is not None:
        if type(target_length) not in (float, int) or not 10 <= target_length <= 170:
            raise ValueError("body_length_cm 应为成人单件服装的厘米尺寸")
        pattern = fit_length(pattern, draft, design, params, target_length, plan)
    neck = plan.get("neck_cm")
    if neck is not None:
        if type(neck) not in (float, int) or not 32 <= neck <= 130:
            raise ValueError("neck_cm 需要以厘米表示的领窝周长")
        # Fit the actual cut seam. The upstream depth slider also includes the
        # shoulder slope, so its nominal range alone produces very wide crew necks.
        measured = neck_length(pattern)
        best = abs(measured - neck)
        if measured and best > 1:
            drops = {}
            for key, name in (("fc_depth", "right_ftorso"), ("bc_depth", "right_btorso")):
                panel = pattern.pattern["panels"][name]
                idx = [i for edge in panel["edges"] if "collar" in edge.get("label", "") for i in edge["endpoints"]]
                if idx:
                    drops[key] = (design["collar"][key]["v"], np.ptp(np.asarray(panel["vertices"])[idx, 1]))
            # Scale both actual drops together. Adjusting only the front can
            # reverse the depth of a crew neck, even at the correct perimeter.
            low, high = .10, 2.
            for _ in range(7):
                factor = (low + high) / 2
                for key, (original, drop) in drops.items():
                    design["collar"][key]["v"] = original + (factor-1)*drop/body["_bust_line"]
                trial = draft()
                measured = neck_length(trial)
                if abs(measured - neck) < best:
                    best = abs(measured - neck)
                    pattern = trial
                if measured > neck:
                    high = factor
                else:
                    low = factor
        plan["cut_neck_cm"] = round(neck_length(pattern), 2)
    slit = plan.get("placket_cm", 0)
    if type(slit) not in (float, int) or not 0 <= slit <= 40:
        raise ValueError("短门襟长度应为 0–40 cm")
    if not params["meta.upper"] and (slit or plan["front_open"] or plan.get("buttons")):
        plan["unmodeled"].append("独立下装的门襟、腰扣及开口叠层未制作。")
        plan["lower_closure_request"] = {"length_cm": slit, "buttons": plan.get("buttons", 0),
                                         "fully_open": plan["front_open"]}
        plan.update(front_open=False, placket_cm=0, buttons=0)
        slit = 0
    if plan["front_open"] or slit:
        open_front(pattern.pattern, 0 if plan["front_open"] else slit)
    buttons = plan.get("buttons", 0)
    if type(buttons) is not int or not 0 <= buttons <= 8 or buttons and not (slit or plan["front_open"]):
        raise ValueError("短门襟圆扣数应为 0–8，并与局部开口对应")
    pockets = plan.get("pockets", [])
    if not isinstance(pockets, list) or len(pockets) > 2:
        raise ValueError("贴袋应为最多两项的数组")
    if len({p["side"] for p in pockets}) != len(pockets):
        raise ValueError("同侧胸袋重叠")
    trim_colors = plan.get("trim_colors", {})
    roles = {"collar", "waistband", "pocket", "flap", "placket", "button", "cuff"}
    if not isinstance(trim_colors, dict) or any(
            role not in roles or not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value)
            for role, value in trim_colors.items()):
        raise ValueError("撞色需要可生成的部件名及 #RRGGBB 颜色")
    for pocket in list(pockets):
        if "top_fraction" in pocket and not (type(pocket["top_fraction"]) in (float, int)
                                             and .12 <= pocket["top_fraction"] <= .62):
            raise ValueError("袋口距对应主体顶端的占比应在 0.12–0.62 之间")
        location = pocket.get("location", "chest")
        compatible = (location == "chest" and params["meta.upper"] or
                      location == "thigh_side" and params["meta.bottom"] == "Pants")
        if sewing_reference and not compatible:
            plan.setdefault("unplaced_reference_pockets", []).append({**pocket, "reason": "参考纸样缺少该袋片对应的衣身部位"})
            pockets.remove(pocket)
            continue
        if (not compatible or pocket["side"] not in ("wearer_left", "wearer_right")
                or not 0 <= pocket.get("flap_cm", 0) <= min(10, pocket["height_cm"]/2)
                or not 4 <= pocket["width_cm"] <= (24 if location == "thigh_side" else 18)
                or not 4 <= pocket["height_cm"] <= (30 if location == "thigh_side" else 20)
                or not 0 <= pocket["tip_cm"] <= min(4, pocket["height_cm"] / 2)):
            raise ValueError("贴袋版型位置或尺寸无效")
    for key, panel in pattern.pattern["panels"].items():
        if not pattern._is_panel_self_intersecting(key):
            continue
        if key.endswith("_hood") and params.get("collar.component.style") == "Hood2Panels":
            # Matching a deep neckline can make the last Bezier handle turn
            # across the face opening. Back off only as far as validity requires.
            neckline = {ref["edge"] for pair in pattern.pattern["stitches"]
                        if any("torso" in ref["panel"] for ref in pair[:2])
                        for ref in pair[:2] if ref["panel"] == key}
            handles = [control for i in neckline for control in
                       panel["edges"][i].get("curvature", {}).get("params", [])
                       if isinstance(control, list) and len(control) == 2]
            offsets = [h[1] for h in handles]
            for factor in (.90, .75, .60, .45, .30, .15, 0.):
                for handle, offset in zip(handles, offsets):
                    handle[1] = offset * factor
                if not pattern._is_panel_self_intersecting(key):
                    plan.setdefault("hood_curve_scale", {})[key] = factor
                    break
            else:
                raise ValueError(f"帽片 {key} 修整领口曲线后仍自交")
            continue
        # SimpleLapel sometimes extends its curved free edge across its narrow tip.
        if key.endswith("_collar_front") and params.get("collar.component.style") == "SimpleLapel":
            sewn = {e["edge"] for seam in pattern.pattern["stitches"] for e in seam[:2] if e["panel"] == key}
            for i, e in enumerate(panel["edges"]):
                if i not in sewn:
                    e.pop("curvature", None)
            if not pattern._is_panel_self_intersecting(key):
                plan["assumptions"].append(f"{key} 采用直线领尖以保持裁片边界有效")
                continue
        raise ValueError(f"二维版片 {key} 自交，请调整版型参数")
    if params.get("collar.component.lapel_standing") and params.get("collar.component.style") == "SimpleLapel":
        observed_leaf = any(re.search(r"外露.{0,5}翻领|turned.down collar|fold.over collar", text, re.I)
                            for text in plan["observed"])
        if plan.setdefault("turn_down_leaf", observed_leaf) is True:
            add_turn_down_leaf(pattern.pattern)
    pattern.serialize(str(out), to_subfolder=False, with_3d=False, with_text=True)
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")


def place_on_form(mesh):
    """Place panels around the neutral A-pose before Vellum takes over (cm)."""
    import igl

    placed = np.zeros_like(np.asarray(mesh.vertices))
    uses = np.zeros(len(placed))
    upper = any("torso" in name for name in mesh.panelNames)
    for name in mesh.panelNames:
        panel = mesh.panels[name]
        xy = panel.rot_trans_panel(panel.panel_vertices)
        x, y, z = xy.T.copy()
        if "torso" in name or name in ("skirt_front", "skirt_back", "wb_front", "wb_back"):
            width = max(abs(x))
            angle = x / width * np.pi / 2
            side = 1 if ("ftorso" in name or "front" in name) else -1
            shoulder = np.clip((y - (y.max() - 17)) / 17, 0, 1) if "torso" in name else 0
            xy[:, 0] = (1 - shoulder) * .76 * width * np.sin(angle) + shoulder * x
            xy[:, 2] = side * .57 * width * np.cos(angle) * (1 - .85 * shoulder)
            if "torso" in name:
                xy[:, 1] += 6
        elif "sleeve" in name and name.endswith(("_f", "_b")):
            sign = np.sign(np.mean(x))
            along = np.array([sign * .71, -.704])
            up = np.array([sign * .704, .71])
            shoulder = np.array([sign * 18., 136.])
            axial = (xy[:, :2] - shoulder) @ along
            across = xy[:, :2] @ up
            span = np.ptp(across)
            angle = np.pi * (across.max() - across) / span
            radius = span / np.pi
            xy[:, :2] = shoulder + np.outer(axial, along) + np.outer(radius * np.cos(angle), up)
            xy[:, 2] = -1. + (1 if name.endswith("_f") else -1) * radius * np.sin(angle)
        elif upper:
            xy[:, 2] *= .58
            xy[:, 1] += 6
        indices = mesh._get_glob_ids(panel, range(len(xy)))
        np.add.at(placed, indices, xy)
        np.add.at(uses, indices, 1)
    placed /= uses[:, None]
    body, tri = igl.read_triangle_mesh("assets/bodies/mean_all.obj")
    hood_faces = [mesh._get_glob_ids(mesh.panels[n], range(len(mesh.panels[n].panel_vertices)))
                  for n in mesh.panelNames if n.endswith("_hood")]
    if hood_faces:
        hood = np.unique(np.concatenate(hood_faces))
        head_top = body[:, 1].max() * 100
        neck_y = head_top - 17.
        above = hood[placed[hood, 1] > neck_y]
        if len(above):
            span = placed[above, 1].max() - neck_y
            placed[above, 1] = neck_y + (placed[above, 1]-neck_y)*min(1., (head_top+3.-neck_y)/span)
    distances, nearest, surface = igl.signed_distance(placed, body * 100, tri)
    inside = distances < .35
    normals = igl.per_face_normals(body, tri, np.array([0., 1., 0.]))
    placed[inside] = surface[inside] + normals[nearest[inside]] * .35
    return placed


def assemble(spec, spacing, target):
    from pygarment.meshgen.boxmeshgen import BoxMesh

    mesh = BoxMesh(str(spec), spacing)
    mesh.load()
    names = mesh.panelNames
    sizes = np.array([len(mesh.panels[n].panel_vertices) for n in names])
    flat = np.asarray(mesh.vertex_texture, dtype=float)
    tex = np.asarray(mesh.faces_with_texture, dtype=int)[:, 1::2]
    panel = np.searchsorted(sizes.cumsum(), tex[:, 0], side="right")
    # Pack panels with one common scale, preserving the cm pattern coordinates for the solver.
    packed = flat.copy()
    cursor = np.zeros(2)
    row_height = 0.
    width = max(np.ptp(flat, axis=0)[0], np.sqrt(sum(
        np.prod(np.ptp(mesh.panels[n].panel_vertices, axis=0) + 2) for n in names)))
    for coords in np.split(packed, sizes.cumsum()[:-1]):
        extent = np.ptp(coords, axis=0)
        if cursor[0] and cursor[0] + extent[0] > width:
            cursor = np.array([0., cursor[1] + row_height + 2])
            row_height = 0.
        coords += cursor + 1.
        cursor[0] += extent[0] + 2.
        row_height = max(row_height, extent[1])
    packed /= packed.max() + 1.
    # Some folded collars intentionally sew right-to-wrong. Orient the joined
    # surface and keep every face corner paired with its own material coordinate.
    import trimesh
    surface = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    if not surface.is_winding_consistent:
        trimesh.repair.fix_winding(surface)
    front = np.array(["ftorso" in names[i] for i in panel])
    if np.any(front) and surface.face_normals[front, 2].mean() < 0:
        surface.invert()
    faces = surface.faces
    flipped = np.any(faces != mesh.faces, axis=1)
    tex[flipped] = tex[flipped, ::-1]
    lips = {}
    for name, panel_obj in mesh.panels.items():
        for edge in panel_obj.edges:
            if edge.label == "placket_opening":
                order = edge.vertex_range if edge.endpoints[0, 1] > edge.endpoints[1, 1] else edge.vertex_range[::-1]
                lips["lip_" + name] = mesh._get_glob_ids(panel_obj, order)
    np.savez_compressed(target, **lips, points=place_on_form(mesh), faces=faces, flat=flat, uv=packed,
                        face_uv=tex, names=names, panel=panel)


def wrinkle_clearance(folder):
    import igl

    points, delta = np.load(folder / "moves.npy")
    body, faces = igl.read_triangle_mesh("assets/bodies/mean_all.obj")
    body *= 100
    # Signed distances are 1-Lipschitz. A ball about the segment midpoint
    # certifies the whole displacement (including later self-contact backoff).
    distances = igl.signed_distance(np.vstack((points, points+.5*delta)), body, faces)[0]
    start, middle = np.split(distances, 2)
    length = np.linalg.norm(delta, axis=1)
    gap = .04
    safe = np.clip((start-gap)/length, 0., 1.)
    safe[middle >= .5*length + gap] = 1.
    np.save(folder / "scale.npy", safe)


def main():
    import yaml

    # GarmentCode imports its garment programs relative to its repository.
    sys.path.insert(0, str(Path.cwd()))
    mode, folder, *args = sys.argv[1:]
    out = Path(folder)
    if mode == "wrinkle_clearance":
        wrinkle_clearance(out)
        return
    design = yaml.safe_load(Path("assets/design_params/t-shirt.yaml").read_text())["design"]
    if mode == "schema":
        schema = {key: {"type": f["type"], "default": f["v"], "range": f["range"]} for key, f in fields(design) if not key.startswith("left.")}
        (out / "parameters.json").write_text(json.dumps(schema), encoding="utf-8")
    elif mode == "pattern":
        make_pattern(json.load(sys.stdin), out, design, sewing_reference="--sewing-reference" in args)
    elif mode == "assemble":
        assemble(Path(args[0]), float(args[1]), out / "sewn.npz")


if __name__ == "__main__":
    main()

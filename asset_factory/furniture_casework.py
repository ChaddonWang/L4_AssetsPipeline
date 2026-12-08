"""Expand normalized front elevations into the same metre-based parts used by free-form CAD."""
from .furniture_geometry import identifier, number, vector

PLACEHOLDER = {"color": "#bcbcbc", "roughness": .65, "metallic": 0., "finish": "plain"}


def box(size, center, *, op="add", bevel=0.):
    return {"shape": "box", "op": op, "size_m": list(size), "center_m": list(center), "bevel_m": bevel}


def expand_casework(recipe):
    width, depth, height = vector(recipe["size_m"], .001, 30, "size_m")
    case = recipe["casework"]
    thick = number(case["wall_m"], .0001, min(width, depth, height) * .45, "wall_m")
    panel = number(case["door_m"], .0001, depth * .4, "door_m")
    gap = number(case["gap_m"], .0001, min(width, height) * .1, "gap_m")
    projection = number(case["pull_depth_m"], 0, depth * .45, "pull_depth_m")
    fronts = case["fronts"]
    if not isinstance(fronts, list) or not 1 <= len(fronts) <= 40:
        raise ValueError("fronts 需要 1–40 块前板")
    body_slot, front_slot, pull_slot = (identifier(case.get(k, default)) for k, default in (
        ("body_slot","housing"), ("front_slot","front_panels"), ("pull_slot","hardware")))
    if case.get("full_front", True):
        # A tiled closed facade uses the whole normalized elevation. Some plans
        # express the outer span in metres while preserving the row proportions.
        rects = [f["rect"] for f in fronts]
        right, top = max(r[2] for r in rects), max(r[3] for r in rects)
        area = sum((r[2]-r[0])*(r[3]-r[1]) for r in rects)
        if (right > 0 and top > 0 and min(r[0] for r in rects) == min(r[1] for r in rects) == 0
                and abs(area-right*top) < 1e-6 and (right != 1 or top != 1)):
            fronts = [{**f, "rect":[x0/right,z0/top,x1/right,z1/top]}
                      for f,(x0,z0,x1,z1) in zip(fronts,rects)]
    if pull_slot in (body_slot, front_slot):
        pull_slot = pull_slot[:38] + "_hardware"
    y_front = -depth / 2 + projection
    depth_body = depth - projection - panel - gap
    if depth_body <= thick:
        raise ValueError("壳体深度不足")
    parts = [{"id": "carcass", "owner": "body", "material": body_slot, "origin_m": [0, depth/2-depth_body/2, height/2],
              "solids": [box([width, depth_body, height], [0, 0, 0]),
                         box([width-2*thick, depth_body, height-2*thick], [0, -thick, 0], op="cut")]}]
    clearances = []
    for front in fronts:
        key = identifier(front["id"])
        x0, z0, x1, z1 = [number(v, 0, 1, "rect") for v in front["rect"]]
        w, h = (x1-x0)*width-gap, (z1-z0)*height-gap
        if min(w, h) <= gap:
            raise ValueError(f"{key} 前板范围或缝宽无效")
        x, z = (x0+x1-1)*width/2, (z0+z1)*height/2
        border = number(front["inset_border_m"], 0, min(w, h)*.49, "inset_border_m")
        recess = number(front["inset_depth_m"], 0, panel*.9, "inset_depth_m")
        owner = "body" if front.get("role") == "fixed" else key
        door = {"id": key, "owner": owner, "material": front_slot, "origin_m": [x, y_front+panel/2, z],
                "solids": [box([w, panel, h], [0, 0, 0], bevel=min(.001, panel*.05))]}
        if recess:
            if not border:
                raise ValueError(f"{key} 凹面需要正的边框宽度")
            door["detail_solids"] = [box([w-2*border, 2*recess, h-2*border], [0, -panel/2, 0], op="cut")]
        parts.append(door)
        clearances.append({"a": key, "b": "carcass", "min_m": gap*.99})
        orientation = front["pull"]
        if orientation == "none":
            continue
        if orientation not in ("horizontal", "vertical") or projection <= .0002:
            raise ValueError(f"{key} 把手方向或凸出量无效")
        horizontal = orientation == "horizontal"
        length = number(front["pull_length_m"], .0003, w if horizontal else h, "pull_length_m")
        bar = number(front["pull_diameter_m"], .0001, length*.8, "pull_diameter_m")
        px, pz = [number(v, 0, 1, "pull_xy") for v in front["pull_xy"]]
        px, pz = (px-.5)*w, (pz-.5)*h
        sx, sz = (length, bar) if horizontal else (bar, length)
        if abs(px)+sx/2 > w/2 or abs(pz)+sz/2 > h/2:
            raise ValueError(f"{key} 把手超出前板")
        bar_depth = min(bar, projection*.75)
        solids = [box([sx, bar_depth, sz], [0, bar_depth/2, 0], bevel=bar_depth*.15)]
        extensions = []
        for sign in (-1, 1):
            offset = sign*(length-bar)/2
            dx, dz = (offset, 0) if horizontal else (0, offset)
            # Seat each post on the local panel face (possibly inside its recess).
            inside = abs(px+dx)+bar/2 < w/2-border and abs(pz+dz)+bar/2 < h/2-border
            post = projection + (recess if inside else 0)
            solids.append(box([bar, projection-bar_depth/2, bar], [dx, (projection+bar_depth/2)/2, dz]))
            if post > projection:
                door_post = box([bar, recess+bar_depth/2, bar], [dx, projection+(recess-bar_depth/2)/2, dz])
                # Extensions are added only after cutting the recessed face.
                extensions.append(door_post)
        pull = {"id": key+"_pull", "owner": owner, "material": pull_slot, "origin_m": [x+px, -depth/2, z+pz],
                "solids": solids}
        if extensions:
            pull["detail_solids"] = extensions
        parts.append(pull)
    return {"asset_id": recipe["asset_id"], "size_m": recipe["size_m"], "parts": parts, "clearances": clearances,
            "materials": {p["material"]: dict(PLACEHOLDER) for p in parts}}

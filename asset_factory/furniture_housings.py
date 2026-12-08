"""Editable lid and instrument assemblies parameterized from a product elevation."""
import math

import numpy as np

from .furniture_casework import PLACEHOLDER, box
from .furniture_geometry import number, vector


def plate(size, center, radius, rotation=None):
    return {**box(size, center), "shape": "rounded_plate", "radius_m": radius,
            "rotation_deg": rotation or [0, 0, 0]}


def part(key, owner, slot, origin, *solids):
    return {"id": key, "owner": owner, "material": slot, "origin_m": origin, "solids": list(solids)}


def lid_parts(size, plan):
    w, d, h = size
    split = number(plan["seam_height"], .10, .94, "seam_height") * h
    slope = number(plan["slope_drop"], 0, .9, "slope_drop") * (h-split)
    handle = number(plan["carry_width"], 0, .85, "carry_width") * w
    count = plan["latches"]
    if type(count) is not int or not 0 <= count <= 4:
        raise ValueError("latches 需要 0–4 的整数")
    t = min(size)*.03
    gap = min(t*.35, .003)
    front = min(d*.13, h*.6) if handle else (t*1.5 if count else 0)
    margin = t*1.5 if count else 0.
    from .furniture_mechanisms import hinge_radius
    mechanical = "mechanism" in plan
    rear = 2.45*hinge_radius(size, split) if mechanical else 0.
    if mechanical and count:
        margin = max(margin,3.3*t)
    center_y = (margin-rear)/2
    body_depth = d-margin-rear
    radius = min(w, body_depth)*number(plan["corner_radius"], .002, .22, "corner_radius")
    body = part("body", "base", "housing", [0, center_y, split/2],
                plate([w, body_depth, split], [0, 0, 0], radius),
                {**plate([w-2*t, body_depth-2*t-front, split], [0, front/2, t], max(.0001, radius-t)), "op":"cut"})
    lid_h = h-split-gap
    # A plane removes the forward wedge; a separate flap rests on that plane.
    lid = part("lid", "cover", "cover_shell", [0, center_y, split+gap],
               plate([w, body_depth, lid_h], [0, 0, lid_h/2], radius))
    cavity = plate([w-2*t,body_depth-2*t-front, lid_h-t], [0, front/2, (lid_h-t)/2 - t*.2], max(.0001,radius-t))
    if slope:
        double_slope = plan.get("roof") == "gable"
        run = body_depth * (.5 if double_slope else .83)
        angle = math.atan2(slope, run)
        length = 3*max(size)
        cut = box([2*w, length, length], [0, -body_depth/2-length*math.sin(angle)/2,
                                           lid_h-slope+length*math.cos(angle)/2], op="cut")
        cut["rotation_deg"] = [math.degrees(angle), 0, 0]
        lid["solids"].append(cut)
        if double_slope:
            back_cut = {**cut, "center_m": [0,-cut["center_m"][1],cut["center_m"][2]], "rotation_deg": [-math.degrees(angle),0,0]}
            lid["solids"].append(back_cut)
        # Keep a wall beneath the sloped roof by shaping the internal cavity too.
        cavity["size_m"][2] = lid_h-slope-t
        if cavity["size_m"][2] <= t:
            raise ValueError("斜盖前缘高度不足以容纳壳板")
        cavity["center_m"][2] = cavity["size_m"][2]/2-t*.2
    lid["solids"].append({**cavity, "op": "cut"})
    parts = [body, lid]
    if slope and plan.get("flap", False):
        cy = -body_depth/2 + run*.50
        z = h - slope + (cy+body_depth/2)*math.tan(angle)
        normal = [0, -math.sin(angle), math.cos(angle)]
        lift = t*.30 + gap*.3
        parts.append(part("flap", "flap", "insert", [0, center_y+cy+lift*normal[1], z+lift*normal[2]],
                          plate([w*.70, run*.78/math.cos(angle), t*.6], [0,0,0], radius*.55, [math.degrees(angle),0,0])))
    if handle:
        notch_w = handle + min(w*.12, (w-handle)*.7)
        for shell, center_z in [(body, 0), (lid, lid_h/2)]:
            shell["solids"].append({**plate([notch_w, 2*(front-margin), h*1.1], [0,-body_depth/2,center_z],
                                           min(radius, (front-margin)*.6)), "op":"cut"})
        bar = min(t*1.6, front*.32, handle*.12)
        parts.append(part("grip", "base", "hardware", [0, -d/2, split*.8],
                          box([handle, bar, bar], [0,bar/2,0], bevel=bar*.18),
                          *(box([bar, front-bar*.4, bar], [side*(handle-bar)/2,(front+bar*.4)/2,0])
                            for side in (-1,1))))
    for i in range(0 if mechanical else count):
        x = (i+.5)/count-.5
        latch_w = min(.075*w, w/(count*3))
        y = -d/2+margin
        z = min(split*.65, h*.19)
        parts.append(part(f"latch_{i+1}", "cover", "hardware", [x*w*1.55,y-t*.7,split],
                          box([latch_w, t*1.4, z], [0,0,0], bevel=t*.15)))
    if not slope and plan.get("top_panels"):
        # Shallow molded recesses leave the cover shell and its outer dimensions intact.
        lid["detail_solids"] = [
            {**plate([w*.24,body_depth*.45,t*.28], [x*w,body_depth*.06,lid_h], min(radius*.5,w*.04)), "op":"cut"}
            for x in (-.33, 0, .33)]
    gaps = [{"a":"body", "b":"lid", "min_m":gap*.95}]
    if mechanical:
        from .furniture_mechanisms import case_mechanism
        extra, motions, hardware = case_mechanism(size,plan,parts,split,gap,t,-d/2+margin,rear)
        return parts, gaps+extra, {"sweeps":motions,"mechanism":hardware}
    return parts, gaps, {}


def display_parts(size, plan):
    w, d, h = size
    sx = number(plan["screen_width"], .2, .97, "screen_width")*w
    sz = number(plan["screen_height"], .2, .91, "screen_height")*h
    lower = number(plan["screen_bottom"], .02, .50, "screen_bottom")*h
    if sz + lower > h*.99:
        raise ValueError("屏幕上沿超过壳体高度")
    knobs = plan["knob"]
    buttons = plan["buttons"]
    if type(knobs) is not bool or type(buttons) is not int or not 0 <= buttons <= 16:
        raise ValueError("knob 需为布尔值，buttons 需要 0–16 的整数")
    gap = min(size)*.005
    knob_depth = d*.12 if knobs else d*.02
    rear_handle = plan.get("rear_handle", False)
    pack = plan.get("back_pack", False)
    rear_depth = d*.61 if pack else (d*.35 if rear_handle else 0)
    handle_rise = h*.08 if rear_handle else 0
    face_y = -d/2+knob_depth
    housing_depth = d-knob_depth-rear_depth
    body_h = h-handle_rise
    radius = number(plan["corner_radius"], .01, .22, "corner_radius")*min(w,h)
    bezel = part("housing", "case", "housing", [0, face_y+housing_depth/2,body_h/2],
                 plate([w,body_h,housing_depth], [0,0,0], radius, [90,0,0]))
    screen = part("screen", "case", "glass", [0,face_y-gap/2,lower+sz/2],
                  plate([sx, sz, gap], [0,0,0], min(radius*.8, sz*.15), [90,0,0]))
    parts = [bezel, screen]
    if pack:
        pack_depth = rear_depth*.93 if rear_handle else rear_depth
        parts.append(part("electronics_pack", "case", "housing",
                          [0, face_y+housing_depth+pack_depth/2,h*.43],
                          plate([w*.77,h*.68,pack_depth], [0,0,0], radius*.75, [90,0,0])))
    if rear_handle:
        bar = min(h*.05, d*.18)
        by = d/2-bar/2
        grip_w = w*.91
        grip_h = h*.62
        frame = part("rear_grip", "stand", "hardware", [0, by, 0],
                     plate([grip_w, grip_h, bar], [0,0,h-grip_h/2], bar*1.1, [90,0,0]),
                     box([grip_w-2*bar, bar*2, grip_h], [0,0,h-grip_h/2-bar], op="cut"))
        for sign in (-1, 1):
            x = sign*(grip_w-bar)/2
            frame["solids"].append(box([bar*.85,rear_depth-bar*.4,bar], [x,-(rear_depth-bar*.6)/2,h*.40]))
        parts.append(frame)
    # Control faces sit on the housing, with the knob retaining its visual owner.
    for i in range(buttons):
        x = (-.36 + .55*(i+.5)/buttons)*w
        side = min(lower*.38, w*.45/buttons)
        parts.append(part(f"button_{i+1}", "case", "controls", [x,face_y-gap/2,lower*.66],
                          box([side,gap,side], [0,0,0])))
    pairs = [{"a":"screen","b":"rear_grip","min_m":gap}] if rear_handle else []
    if knobs:
        r = min(w*.045, lower*.30)
        knob = {**box([2*r, 2*r, knob_depth], [0,0,0]), "shape":"cylinder", "rotation_deg":[90,0,0]}
        parts.append(part("dial", "dial", "controls", [w*.41, face_y-knob_depth/2, max(r*1.4,lower*.5)],knob))
        pairs.append({"a":"screen","b":"dial","min_m":gap})
    return parts, pairs, {}


def expand_housing(recipe, family):
    size = vector(recipe["size_m"], .01, 30, "size_m")
    parts, gaps, mechanism = (lid_parts if family == "lidded" else display_parts)(size, recipe[family])
    design = {**mechanism, "asset_id":recipe["asset_id"], "size_m":size, "parts":parts, "clearances":gaps,
              "materials":{p["material"]:dict(PLACEHOLDER) for p in parts}}
    angle = number(recipe[family].get("lean_deg", 0), 0, 25, "lean_deg") if family == "display" else 0
    if angle:
        from .furniture_geometry import build
        angle = math.radians(-angle)
        c, s = math.cos(angle), math.sin(angle)
        rotate = np.array([[1.,0,0], [0,c,-s], [0,s,c]])
        geometry = build(design, detailed=False)
        bounds = [solid.transform(np.column_stack((rotate,[0.,0.,0.]))).bounding_box() for solid in geometry.values()]
        boxes = np.asarray(bounds).reshape(-1,2,3)
        low, high = boxes[:,0].min(axis=0), boxes[:,1].max(axis=0)
        scale = np.array(size)/(high-low)
        frame = scale[:, None]*rotate
        center = np.array([*(low+high)[:2]/2,low[2]])
        for component in parts:
            component["origin_m"] = (frame@component["origin_m"]-scale*center).tolist()
            component["linear_transform"] = frame.tolist()
    return design

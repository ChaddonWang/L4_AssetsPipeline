"""Test a change to the actual sewing pattern, keeping the safer, closer drape."""
import json
import math
from copy import deepcopy
from pathlib import Path
from .garment_raw import run_garment


def refit(inputs, params, folder):
    model = inputs["model"]
    bundle = inputs["asset_files"]
    root = Path(bundle["path"])
    original = json.loads((root/"report.json").read_text())
    plan = json.loads((root/"pattern/plan.json").read_text())
    result = {"model":model,"asset_files":bundle,"report":original,"images":inputs["images"]}
    prior = inputs["report"]
    goal = prior.get("front_photo_width_over_height")
    audit = {"target_photo_ratio":goal,"selected":"initial"}
    def finish(reason):
        audit["stop_reason"] = reason
        (folder/"fit_decision.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
        return result
    if not goal or inputs.get("text","").strip() or not plan.get("body_length_cm") or params["max_change"] <= 0:
        return finish("无可用轮廓、已有用户文字约束或关闭自动修版")
    def ratio(r):
        w,h,_ = r["bounds_cm"]
        return w/h
    before = ratio(original)
    audit["initial_ratio"] = before
    if abs(math.log(before/goal)) < .08:
        return finish("宽高偏差在容差内")
    limit = params["max_change"]
    decision = inputs.get("object", {"action":"length","reason":"按原图宽高进行开发集对照"})
    action = decision.get("action")
    audit["diagnosis"] = decision
    if action not in ("length", "pants_width", "sleeve_angle"):
        return finish("诊断建议保留初版")
    def adjusted(fraction):
        revised_plan = deepcopy(plan)
        if action == "length":
            factor = min(1+limit,max(1/(1+limit),before/goal)) ** fraction
            revised_plan["body_length_cm"] = round(min(170,max(10,plan["body_length_cm"]*factor)),2)
        else:
            field, key, lo, hi, default = (("sleeve.sleeve_angle","sleeve_angle_deg",10,50,10) if action == "sleeve_angle"
                                        else ("pants.width","pants_width",1,1.5,1))
            selected = decision.get(key)
            if type(selected) not in (float,int) or not lo <= selected <= hi:
                return None
            pars = revised_plan["parameters"]
            if (action == "pants_width" and pars.get("meta.bottom") != "Pants") or (action == "sleeve_angle" and not pars.get("meta.upper")):
                return None
            current = pars.get(field, default)
            value = current+(selected-current)*fraction
            pars[field] = round(value) if action == "sleeve_angle" else value
        return revised_plan
    audit["trials"] = []
    for attempt, fraction in enumerate((1., .5), 1):
        revised_plan = adjusted(fraction)
        if revised_plan is None:
            return finish("AI 建议参数不适用该版型")
        trial = {"fraction":fraction,"length_cm":revised_plan["body_length_cm"]}
        audit["trials"].append(trial)
        pattern_inputs = {"object":revised_plan}
        refs = root/"pattern/references"
        if refs.is_dir():
            pattern_inputs["asset_files"] = {"path":str(refs)}
        pattern_dir, drape_dir = folder/f"pattern_{attempt}", folder/f"drape_{attempt}"
        pattern_dir.mkdir(exist_ok=True)
        drape_dir.mkdir(exist_ok=True)
        try:
            pattern = run_garment("garment_pattern", pattern_inputs, {}, pattern_dir)
            revised = run_garment("garment_drape", {"asset_files":pattern["asset_files"],"image":inputs["image"]},
                                  {"spacing_cm":params["spacing_cm"]}, drape_dir)
        except ValueError as exc:
            trial["error"] = str(exc)
            continue
        candidate = revised["report"]
        after = ratio(candidate)
        trial.update(ratio=after, self_intersecting_faces=candidate["self_intersecting_faces"])
        if candidate["self_intersecting_faces"] > original["self_intersecting_faces"]:
            trial["reason"] = "新增自交"
            continue
        if abs(math.log(before/goal))-abs(math.log(after/goal)) < .015:
            trial["reason"] = "相对轮廓改善不足"
            continue
        result = revised
        audit["selected"] = "revised_pattern"
        return finish("采用重新打版、缝合并通过检查的候选")
    return finish("两个修版候选均未满足改善及几何条件")

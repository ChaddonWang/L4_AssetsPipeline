import copy
import json
from pathlib import Path

import pytest
from PIL import Image
from pxr import Usd, UsdGeom

from asset_factory.engine import Executor
from asset_factory.furniture_art import blockout, intake
from asset_factory.furniture_geometry import build, inspect_assembly, triangle_mesh
from asset_factory.furniture_pipeline import mesh_generate_template
from asset_factory.providers import APIConfig


def solid(size, center=(0, 0, 0), *, op="add", shape="box", bevel=0):
    return dict(op=op, shape=shape, size_m=list(size), center_m=list(center), bevel_m=bevel)


def sample_design():
    parts = []

    def part(key, origin, material, solids, owner="cabinet"):
        parts.append(dict(id=key, owner=owner, origin_m=origin, material=material, solids=solids))

    part("carcass", [0, 0, .47], "walnut", [solid([.64, .39, .62], bevel=.003),
         solid([.606, .396, .584], [0, -.017, 0], op="cut")])
    part("shelf", [0, .008, .414], "walnut", [solid([.606, .33, .015], bevel=.001)])
    part("cap", [0, 0, .789], "enamel", [solid([.668, .42, .018], bevel=.004)])
    for i, (x, y) in enumerate(((-.27, -.145), (.27, -.145), (-.27, .145), (.27, .145))):
        part(f"foot_{i}", [x, y, .08], "enamel", [solid([.038, .038, .16], shape="cylinder")])
    part("front_frame", [0, -.206, .47], "walnut", [solid([.632, .016, .608], bevel=.002),
         solid([.54, .026, .52], op="cut")], "door")
    part("inset", [0, -.204, .47], "enamel", [solid([.54, .008, .52], bevel=.001)], "door")
    part("pull", [.292, -.234, .50], "brass", [solid([.014, .04, .145], bevel=.002),
         solid([.024, .035, .116], [0, .009, 0], op="cut")], "door")
    return {"asset_id": "studio_cabinet", "size_m": [.668, .464, .798], "parts": parts,
            "materials": {
                "walnut": dict(color="#916440", metallic=0., roughness=.42, finish="wood"),
                "enamel": dict(color="#405d59", metallic=.1, roughness=.32, finish="plain"),
                "brass": dict(color="#bf985c", metallic=.86, roughness=.34, finish="brushed")},
            "clearances": [{"a": "front_frame", "b": "carcass", "min_m": .002}],
            "sweeps": [{"owner": "door", "pivot_m": [-.316, -.214, .47], "turn_deg": [0, 0, -90]}]}


def sample_graph(design):
    graph = mesh_generate_template(pose_study=False)
    for n in graph.nodes.values():
        if n.kind == "ai_recognize":
            values = {"brief": (
                "## 设计意图\n短脚工作室边柜，以内嵌灰绿色门板和细黄铜拉手建立正面识别。\n"
                "## 参考证据与推定\n颜色、材料和部件来自示例描述。以下尺寸和左侧开启方向为演示设计假设。\n"
                "## 尺度与各向轮廓\n约宽 0.668、总深 0.464、高 0.798 米。薄顶盖微挑，四腿离地 0.16 米。\n"
                "## 部件、装配与净空\n机身含壳体、隔板、顶盖和四脚。门框、内板与把手作为独立门组；门后保留柜内净深。\n"
                "## 色材与表面\n胡桃木壳体和门框使用木纹，顶盖、脚和内嵌板为灰绿漆面，把手为拉丝黄铜。\n"
                "## 验收重点\n门框与机身至少留 2 mm。抽查向外打开 90 度时的净空，核对把手归属和隔板位置。"
            ), "design": design,
                      "palette": design["materials"]}
            n.params["offline_outputs"] = {key: values[key] for key in n.params["outputs"]}
        if n.kind == "ai_validate":
            n.params["offline_verdict"] = {"status": "pass", "findings": ["已核对白模"], "repair": ""}
    return graph


@pytest.mark.parametrize(("source", "surface_mode"), [("text", "placeholder"), ("image", "placeholder"), ("image", "baked")])
def test_art_template_roundtrip(tmp_path, source, surface_mode):
    graph = sample_graph(sample_design())
    if source == "image":
        ref = tmp_path / "ref.png"
        Image.new("RGB", (80, 80), "#405d59").save(ref)
        next(n for n in graph.nodes.values() if n.kind == "image_input").params["files"] = [str(ref)]
    else:
        next(n for n in graph.nodes.values() if n.kind == "text_input").params["text"] = "一件小型门柜"
    publish = next(n for n in graph.nodes.values() if n.kind == "furniture_publish")
    assert publish.params["surface_mode"] == "placeholder" and graph.budget_usd == 2
    if surface_mode == "baked":
        # A previously saved graph can still route the UV bundle through the bake node.
        uv = next(n for n in graph.nodes.values() if n.kind == "furniture_unwrap")
        image_node = next(n for n in graph.nodes.values() if n.kind == "image_input")
        palette = sample_design()["materials"]
        palette["enamel"]["samples"] = [
            {"reference": 0, "box": [.1, .1, .9, .9], "parts": ["inset"], "sides": ["front"]}]
        palette_node = graph.add("ai_recognize", 0, 0, outputs={"palette": "object"}, offline_outputs={"palette": palette})
        bake = graph.add("furniture_bake", 0, 0)
        graph.connect(uv.id, "text", palette_node.id, "text")
        graph.connect(palette_node.id, "palette", bake.id, "object")
        graph.connect(image_node.id, "images", bake.id, "image")
        graph.connect(uv.id, "asset_files", bake.id, "asset_files")
        graph.connect(bake.id, "asset_files", publish.id, "asset_files", replace=True)
        publish.params["surface_mode"] = "baked"
    next(n for n in graph.nodes.values() if n.kind == "furniture_unwrap").params["resolution"] = 256
    results, _ = Executor(graph, APIConfig(), tmp_path / "runs", demo=True).run()
    result = results[next(n.id for n in graph.nodes.values() if n.kind == "furniture_publish")]
    bundle = result["asset_files"]
    root = Path(bundle["path"])
    stage = Usd.Stage.Open(str(root / bundle["primary_file"]))
    assert "end" in results and result["report"]["passed"]
    assert all("Physics" not in p.GetTypeName() and not any("Physics" in s for s in p.GetAppliedSchemas())
               for p in stage.Traverse())
    assert len([p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]) == 10
    assert result["report"]["sampled_poses"][0]["samples_planned"] == 18
    components = result["report"]["components"]
    assert all(c["corners_per_face"] == 4 and c["uv_corners"] == c["face_count"]*4 for c in components.values())
    if surface_mode == "baked":
        record = json.loads((root / "Textures/bake_report.json").read_text())["inset"]
        assert record["sampled_pixels"]["reference"] > 0 and record["sampled_pixels"]["infill"] > 0
        assert all((root / file).is_file() for file in record["textures"].values())
    else:
        assert result["report"]["texture_dependencies"] == []
        slots = json.loads((root / "material_slots.json").read_text())["slots"]
        assert "inset" in slots["enamel"]
        assert components["inset"]["material"] == components["cap"]["material"] != components["shelf"]["material"]
        assert "usemtl enamel" in (root / "UV/assembly.obj").read_text()
    assert (root / "finish_views.png").is_file() and (root / "Development/blockout_views.png").is_file()
    source_record = json.loads((root / "Development/Sources/source.json").read_text())
    assert bool(source_record["references"]) == (source == "image")


def test_geometry_rejects_interpenetration_insufficient_gap_and_wrong_swing():
    design = sample_design()
    design["clearances"][0]["min_m"] = .005
    design["sweeps"][0]["turn_deg"][2] = 90
    design["parts"][1]["origin_m"][0] += .01
    parts = build(design, False)
    report = inspect_assembly(design, parts, {key: triangle_mesh(s) for key, s in parts.items()})
    errors = str(report["stage_errors"])
    assert not report["passed"] and "实体重叠" in errors and "净空" in errors and "姿态" in errors


def test_invalid_cad_and_empty_sources(tmp_path):
    with pytest.raises(ValueError, match="产品描述"):
        intake({"text": "", "image": []}, tmp_path)
    data = intake({"text": "柜体"}, tmp_path)
    design = sample_design()
    design["parts"][1]["id"] = "../shelf"
    report = blockout({"asset_files": data["asset_files"], "object": design, "text": "边柜"}, tmp_path)["report"]
    assert not report["passed"] and "ID" in str(report["stage_errors"])


def test_visual_review_repairs_previous_cad_before_finishing(tmp_path, monkeypatch):
    monkeypatch.setenv("OZOO_GARMENT_LEDGER", str(tmp_path / "campaign.db"))
    graph = mesh_generate_template(pose_study=False)
    image = tmp_path / "input.png"
    Image.new("RGB", (60, 80), "#916440").save(image)
    next(n for n in graph.nodes.values() if n.kind == "image_input").params["files"] = [str(image)]
    executor = Executor(graph, APIConfig(keys={"OpenAI": "fixture"}), tmp_path / "runs", demo=False)
    design = sample_design()
    attempts = []

    def reply(params, text, images):
        request = json.loads(text)
        if "recovery_choices" in request:
            assert len(images) == 2 and Path(images[0]).name == "blockout_views.png"
            assert Path(images[1]).read_bytes() == image.read_bytes()
            passed = request["reports"]["report"]["passed"]
            return json.dumps(dict(status="pass" if passed else "fail", findings=["检查门缝"],
                                   repair="" if passed else "修订分件与尺寸"))
        if "design" in params["outputs"]:
            candidate = copy.deepcopy(design)
            if not attempts:
                candidate["clearances"][0]["min_m"] = .01
            else:
                assert request["planning_feedback"]["previous_plan"]["design"] == attempts[0]
                assert request["previous_validation"]["native_failures"]
            attempts.append(candidate)
            return json.dumps({"design": candidate})
        if "brief" in params["outputs"]:
            assert images and not request["prompt"]
            return json.dumps({"brief": "按照片设计可开门工作柜"})
        assert len(attempts) == 2
        return json.dumps({"palette": design["materials"]})

    next(n for n in graph.nodes.values() if n.kind == "furniture_unwrap").params["resolution"] = 256
    monkeypatch.setattr(executor.providers, "images", lambda params, text, images, folder: [str(image)])
    monkeypatch.setattr(executor.providers, "prompt", reply)
    results, _ = executor.run()
    assert len(attempts) == 2 and "end" in results


def test_native_audit_detects_open_shell_and_crossing_faces():
    import trimesh
    from asset_factory.furniture_geometry import geometry_report

    first = trimesh.creation.box()
    opened = trimesh.Trimesh(first.vertices, first.faces[:-1], process=False)
    assert not geometry_report(opened)["watertight"]
    second = first.copy()
    second.apply_translation([.22, .35, .11])
    crossing = trimesh.util.concatenate((first, second))
    assert geometry_report(crossing)["self_intersecting_faces"] > 0


def test_stacked_front_measurements_feed_both_mesh_resolutions():
    from asset_factory.furniture_casework import expand_casework
    from asset_factory.furniture_elevation import fit_stacked_fronts

    case = {"wall_m": .015, "door_m": .018, "gap_m": .003, "pull_depth_m": .025,
            "fronts": [{"id": f"door_{i}", "pull": "horizontal"} for i in range(2)]}
    recipe = {"asset_id": "cabinet", "size_m": [.8,.38,.8], "casework": case}
    evidence = {"dark_bars_xyxy_from_top": [[.35,.475,.65,.489],[.35,.975,.65,.989]],
                "long_edges":{"vertical_x":[.12,.88], "horizontal_y_from_top":[.12,.38,.5,.62,.88]}}
    fitted = fit_stacked_fronts(recipe, evidence)
    assert "rect" not in case["fronts"][0]  # retain the image planner's original result
    design = expand_casework(fitted)
    base, detail = build(design, False), build(design, True)
    assert base.keys() == detail.keys()
    assert detail["front_row_1"].volume() < base["front_row_1"].volume()
    assert {p["owner"] for p in design["parts"]} == {"body", "front_row_1", "front_row_2"}
    assert fit_stacked_fronts(recipe, {**evidence, "dark_bars_xyxy_from_top":[]}) is recipe


@pytest.mark.parametrize(("family", "size", "plan"), [
    ("lidded", [.38,.36,.85], {"seam_height":.70, "slope_drop":.75, "roof":"gable",
                                "flap":True, "latches":0, "corner_radius":.06, "carry_width":0}),
    ("lidded", [.46,.33,.09], {"seam_height":.5, "slope_drop":0, "top_panels":True,
                               "latches":2, "corner_radius":.06, "carry_width":.35}),
    ("display", [.164,.076,.133], {"screen_width":.88, "screen_height":.61, "screen_bottom":.23,
                                   "knob":True, "buttons":6, "corner_radius":.08, "back_pack":True,
                                   "rear_handle":True, "lean_deg":8}),
])
def test_mechanical_housings_preserve_separate_visual_owners(family, size, plan):
    from asset_factory.furniture_housings import expand_housing

    design = expand_housing({"asset_id":"test_asset","size_m":size,family:plan},family)
    parts = build(design, True)
    report = inspect_assembly(design,parts,{k:triangle_mesh(v) for k,v in parts.items()})
    assert report["passed"], report["stage_errors"]
    assert len(set(report["owners"].values())) >= 2

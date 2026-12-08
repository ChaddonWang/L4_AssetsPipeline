import json
from pathlib import Path

import trimesh
from PIL import Image
from pxr import Usd, UsdGeom

from asset_factory.engine import Executor
from asset_factory.furniture_art import blockout, intake
from asset_factory.furniture_pipeline import mesh_generate_template
from asset_factory.providers import APIConfig, Providers


def case_recipe():
    return {"asset_id":"snap_case","size_m":[.45,.30,.09],"raw_front":"+Z",
            "lidded":{"seam_height":.5,"slope_drop":0,"roof":"single","top_panels":True,"flap":False,
                      "carry_width":.35,"latches":2,"corner_radius":.07,
                      "mechanism":{"hinges":2,"open_deg":120,"interior":"ribs","evidence":"inferred"}}}


def test_missing_hardware_rejected_even_if_visual_review_would_pass(tmp_path):
    refs=intake({"text":"手提工具箱"},tmp_path)
    recipe=case_recipe()
    del recipe["lidded"]["mechanism"]
    result=blockout({"asset_files":refs["asset_files"],"text":"工具箱","object":recipe,
                     "mechanism_plan":{"hinges":2,"snaps":2}},tmp_path)
    assert not result["report"]["passed"]
    assert "hinges" in str(result["report"]["stage_errors"])


def test_two_pose_graph_through_visual_usd(tmp_path,monkeypatch):
    monkeypatch.setenv("OZOO_GARMENT_LEDGER",str(tmp_path/"ledger.db"))
    graph=mesh_generate_template()
    next(n for n in graph.nodes.values() if n.kind=="exec_switch").params["condition"]=False
    original=tmp_path/"source.png"
    Image.new("RGB",(64,48),"#333333").save(original)
    next(n for n in graph.nodes.values() if n.kind=="image_input").params["files"]=[str(original)]
    next(n for n in graph.nodes.values() if n.kind=="furniture_unwrap").params["resolution"]=256
    model=tmp_path/"source.glb"
    trimesh.creation.box(extents=[1,.2,.67]).export(model)
    sent=[]
    def images(self,params,text,refs,folder):
        assert not refs and params["mode"]=="text" and params["model"]=="gpt-image-2"
        closed="完全关闭并扣紧" in text
        path=folder/("closed.png" if closed else "opened.png")
        Image.new("RGB",(64,48),"#444444" if closed else "#bbbbbb").save(path)
        return [str(path)]
    def tripo(self,params,inputs,folder):
        assert params["operation"]=="image-to-model" and len(inputs["images"])==1
        assert Path(inputs["images"][0]).name=="closed.png"
        sent.append("closed")
        return {"model":{"path":str(model)},"report":{},"task_id":"fixture"}
    def prompt(self,params,text,refs):
        assert (params["model"],params["effort"])==("gpt-6.2-sol","high")
        fields=params.get("outputs",{})
        if "brief" in fields:
            return json.dumps({"brief":"闭合的带盖箱"})
        if "analysis" in fields:
            assert [Path(p).name for p in refs][-3:]==["concept_closed.png","concept_open.png","raw_axes.png"]
            return json.dumps({"analysis":"两轴位、两卡扣、按先解扣后开盖检查。",
                               "requirements":{"hinges":2,"snaps":2,"evidence":"fixture"}})
        if "design" in fields:
            assert "先解扣" in json.loads(text)["prompt"]
            return json.dumps({"design":case_recipe()})
        assert json.loads(text)["reports"]["report"]["passed"]
        return json.dumps({"status":"pass","findings":["结构实测通过"],"repair":""})
    monkeypatch.setattr(Providers,"images",images)
    monkeypatch.setattr(Providers,"tripo",tripo)
    monkeypatch.setattr(Providers,"prompt",prompt)
    res,_=Executor(graph,APIConfig(keys={"OpenAI":"fixture","Tripo":"fixture"}),tmp_path/"runs",demo=False).run()
    assert sent==["closed"] and "end" in res
    out=res[next(n.id for n in graph.nodes.values() if n.kind=="furniture_publish")]
    report=out["report"]
    assert report["passed"] and len(report["snap_engagement"])==2 and all(v["blocks_unreleased_opening"] for v in report["snap_engagement"])
    assert report["sampled_poses"][-1]["samples_planned"]==24
    assert all(v["corners_per_face"]==4 and v["uv_corners"]==4*v["face_count"] for v in report["components"].values())
    folder=Path(out["asset_files"]["path"])
    stage=Usd.Stage.Open(str(folder/out["asset_files"]["primary_file"]))
    cover=UsdGeom.Xformable(stage.GetPrimAtPath("/snap_case/Geometry/cover"))
    assert cover.GetOrderedXformOps()[1].GetOpType()==UsdGeom.XformOp.TypeRotateX
    assert all("Physics" not in str(p.GetAppliedSchemas()) for p in stage.Traverse())
    assert (folder/"Development/RawParts/lid_raw.ply").is_file()


def test_sol_multimodal_budget_uses_same_counted_input(tmp_path,monkeypatch):
    import threading
    from asset_factory.billing import RunBudget,image_reservation,DIRECT_ENDPOINTS

    img=tmp_path/"camera.png"
    Image.new("RGB",(10,10)).save(img)
    provider=Providers(APIConfig(),threading.Event(),budget=RunBudget(.2))
    calls=[]
    def request(name,method,route,**kwargs):
        payload=kwargs["json"]
        calls.append((route,payload))
        if route.endswith("input_tokens"):
            return {"input_tokens":2800}
        return {"output":[{"type":"message","content":[{"type":"output_text","text":"OK"}]}],
                "usage":{"input_tokens":2800,"output_tokens":15}}
    monkeypatch.setattr(provider,"request",request)
    assert provider.prompt({"provider":"OpenAI","model":"gpt-6.2-sol","instruction":"识图","effort":"high"},
                           "转轴",[str(img)])=="OK"
    assert [r for r,_ in calls]==["/responses/input_tokens","/responses"]
    assert calls[0][1]["input"]==calls[1][1]["input"] and calls[1][1]["reasoning"]=={"effort":"high"}
    assert 0<provider.budget.snapshot()["spent_usd"]<.2
    assert 0<image_reservation(DIRECT_ENDPOINTS["OpenAI"],"gpt-image-2","1024x1024","medium",1,"图例",[])<.1


def test_multiview_default_route_skips_legacy_review_and_previews(tmp_path, monkeypatch):
    from asset_factory.tripo import P2_MULTIVIEW_OPTIONS
    graph = mesh_generate_template()
    source = tmp_path / "toolbox.png"
    Image.new("RGB", (32, 32)).save(source)
    next(n for n in graph.nodes.values() if n.kind == "image_input").params["files"] = [str(source)]
    monkeypatch.setenv("OZOO_GARMENT_LEDGER", str(tmp_path / "ledger.db"))
    calls = []

    def tripo(self, params, inputs, folder):
        calls.append(params["operation"])
        if params["operation"] == "image-to-multiview":
            assert inputs["images"] == [str(source)]
            return {"task_id": "four_views", "images": [str(source)] * 4}
        assert inputs["task_id"] == "four_views"
        assert params["options"]["multiview-to-model"] == P2_MULTIVIEW_OPTIONS
        return {"model": {"path": str(tmp_path / "quad.fbx")}}

    monkeypatch.setattr(Providers, "tripo", tripo)
    def export(kind, inputs, parameters, folder, **kwargs):
        assert kind == "tripo_visual_export" and parameters["split_parts"]
        return {"model": inputs["model"], "report": {}}

    monkeypatch.setattr("asset_factory.engine.run_base_tool", export)
    results, _ = Executor(graph, APIConfig(keys={"Tripo": "fixture"}), tmp_path / "runs", demo=False).run()
    assert calls == ["image-to-multiview", "multiview-to-model"]
    assert {graph.nodes[n].kind for n in results} == {
        "begin", "end", "image_input", "exec_switch", "tripo", "tripo_visual_export"}

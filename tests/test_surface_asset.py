from pathlib import Path

import pytest
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade

from asset_factory import surface_asset
from asset_factory.base_specs import TOOLS
from asset_factory.cloth_usd import export
from asset_factory.delivery_write import write_delivery
from asset_factory.raw_usd import _mesh


@pytest.mark.parametrize("planned", [False, True])
def test_cloth_to_portable_package_preserves_pose_attachment_and_texture(tmp_path, monkeypatch, planned):
    obj = tmp_path / "cloth.obj"
    obj.write_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n")
    pose = tmp_path / "pose.obj"
    pose.write_text(obj.read_text().replace("v 0 0 0", "v 0 0 1"))
    inputs = {role: {"path": str(obj)} for role in ("sim", "low", "high")}
    inputs.update({role: {"path": str(pose)} for role in ("bind_sim", "bind_high")})
    inputs["attachment"] = {"required": True, "passed": True, "source_model": str(obj),
                            "pairs": [[0, 2]], "stiffness": 12.5}
    textures = tmp_path / "maps"
    textures.mkdir()
    Image.new("RGB", (12, 12), "green").save(textures / "test color.png")
    bundle = export(inputs, {**TOOLS["cloth_export"].defaults, "asset_id": "sample",
                             "texture_directory": str(textures),
                             "source_front_axis": "+Z" if planned else ""}, tmp_path)["asset_files"]
    source = Usd.Stage.Open(str(Path(bundle["path"]) / bundle["primary_file"]))
    mesh = source.GetPrimAtPath("/sample/Geometry/sample_high")
    mat = UsdShade.Material.Define(source, "/sample/Materials/Weave")
    ps = UsdShade.Shader.Define(source, "/sample/Materials/Weave/Shader")
    ps.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(ps.ConnectableAPI(), "surface")
    tex = UsdShade.Shader.Define(source, "/sample/Materials/Weave/BaseColor")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/test color.png"))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    ps.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)
    source.GetRootLayer().Save()

    def preview(entry, log):
        for path in [entry.parent / "Previews/thumbnails.png", entry.parent / ".thumbs/256x256/sample.usda.png"]:
            path.parent.mkdir(parents=True)
            Image.new("RGB", (1024, 1024) if path.name == "thumbnails.png" else (256, 256)).save(path)
    monkeypatch.setattr(surface_asset, "render_preview", preview)
    conversion = tmp_path / "conversion"
    conversion.mkdir()
    plan = ({"body_name": "Panel", "material_labels": {"Weave": "textile"},
             "physics_parameters": {"omniphysics:density": 180., "physxDeformableBody:solverPositionIterationCount": 32,
                                    "physxCollision:restOffset": .003}}
            if planned else {})
    if planned:
        intermediate = tmp_path / "intermediate"
        bundle["intermediate_directory"] = str(intermediate)
        original = Path(bundle["path"]) / bundle["primary_file"]
        for _ in range(2):
            saved = write_delivery(bundle, {"mode": "intermediate", "destination": ""})
        assert saved["report"]["primary_uri"] == str(intermediate / "sample.usdc")
        assert (intermediate / "sample.usdc").read_bytes() == original.read_bytes()
        physics_dir = tmp_path / "physics"
        physics_dir.mkdir()
        authored = surface_asset.add_physx(saved["asset_files"], physics_dir, None, plan.pop("physics_parameters"))
        assert authored["report"]["physics"]["parameters"]["omniphysics:density"] == 180.
        repeat_dir = tmp_path / "physics_repeat"
        repeat_dir.mkdir()
        repeated = surface_asset.add_physx(authored["asset_files"], repeat_dir, None, {})
        assert repeated["report"]["physics"]["parameters"] == authored["report"]["physics"]["parameters"]
        assert repeated["report"]["physics"]["mass_source"] == authored["report"]["physics"]["mass_source"]
        bundle = repeated["asset_files"]
        assert (intermediate / "sample.usdc").read_bytes() == original.read_bytes()
    result = surface_asset.convert(bundle, conversion, params=plan)
    bundle = result["asset_files"]
    assert result["report"]["package"]["attachment_pairs"] == {"fold": 1}
    assert result["report"]["physics"]["parameters"]["omniphysics:density"] == (180. if planned else 200.)
    params = {"mode": "path", "destination": str(tmp_path / "library")}
    for _ in range(2):
        output = write_delivery(bundle, params)
    entry = Path(output["report"]["primary_uri"])
    assert entry == tmp_path / "library/sample/simready_usd/sample.usda"
    stage = Usd.Stage.Open(str(entry))
    assert not stage.GetCompositionErrors()
    for key, (choice, _) in surface_asset.VARIANTS.items():
        assert stage.GetDefaultPrim().GetVariantSet(key).GetVariantSelection() == choice
    name = "Panel" if planned else "sample"
    body = stage.GetPrimAtPath("/sample/Geometry/" + name)
    assert body.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get() == (32 if planned else 60)
    sim = body.GetChild(name + "_Sim001")
    assert sim.GetAttribute(surface_asset.CONTACT_OFFSET).Get() == pytest.approx(.007)
    if planned:
        assert sim.GetAttribute(surface_asset.REST_OFFSET).Get() == pytest.approx(.003)
    assert "PhysxCollisionAPI" in sim.GetMetadata("apiSchemas").GetAppliedItems()
    assert not body.GetAttribute(surface_asset.CONTACT_OFFSET)
    assert tuple(sim.GetAttribute("points").Get()[1]) == pytest.approx((-.1 if planned else .1, 0, 0))
    if planned:
        assert tuple(sim.GetAttribute("deformablePose:bind:omniphysics:points").Get()[0]) == pytest.approx((0, .01, 0))
        assert stage.GetRootLayer().customLayerData["clothFrontAxis"] == "+Y"
    assert sim.GetAttribute("deformablePose:bind:omniphysics:points").Get() != sim.GetAttribute("points").Get()
    attach = body.GetChild("Attachments").GetChild("fold")
    assert attach.GetRelationship("omniphysics:src1").GetTargets() == [sim.GetPath()]
    assert list(attach.GetAttribute("omniphysics:vtxIndicesSrc1").Get()) == [2]
    physmat = UsdShade.MaterialBindingAPI(sim).ComputeBoundMaterial(materialPurpose="physics")[0]
    assert not physmat.GetPrim().GetAttribute("omniphysics:staticFriction").HasAuthoredValueOpinion()
    visual = body.GetChild("Visuals").GetChild(name)
    material = UsdShade.MaterialBindingAPI(visual).ComputeBoundMaterial()[0]
    assert list(material.GetPrim().GetAttribute("semantics:labels:material").Get()) == ["textile" if planned else "fabric"]
    texture = material.GetPrim().GetChild("BaseColor").GetAttribute("inputs:file").Get()
    assert Path(texture.resolvedPath) == entry.parent / "Textures/test_color.png"
    assert {p.GetPath() for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)} == {sim.GetPath(), visual.GetPath()}
    assert (entry.parent.parent / "L4.md").is_file()
    assert sum(p.is_file() for p in entry.parent.parent.rglob("*")) == sum(not i["directory"] for i in bundle["entries"])
    written = output["asset_files"]
    verified = surface_asset.verify_published(written, tmp_path)["report"]
    assert verified["passed"] and verified["verified_files"] == sum(not i["directory"] for i in written["entries"])
    assert verified["physics_contact_offset_m"] == pytest.approx(.007)
    assert verified["physics_surface_thickness_m"] == pytest.approx(.006)
    if planned:
        from urllib.parse import unquote

        assert verified["front_orientation"] == {"source_axis": "+Z", "usd_axis": "+Y"}
        remote = "omniverse://server/Assets/sample"

        def download(uri, destination, credentials):
            relative = unquote(uri.removeprefix(remote + "/"))
            destination.write_bytes((Path(written["path"]) / relative).read_bytes())

        monkeypatch.setattr("asset_factory.nucleus.download", download)
        assert surface_asset.verify_published({**written, "path": remote}, tmp_path)["report"]["passed"]
        assert not list(tmp_path.glob("published-*"))
    (entry.parent / "Previews/thumbnails.png").write_bytes(b"changed after write")
    assert not surface_asset.verify_published(written, tmp_path)["report"]["passed"]


def test_path_rejects_geometry_only_before_publishing(tmp_path):
    path = tmp_path / "geometry.usdc"
    path.touch()
    with pytest.raises(ValueError, match="完整 USD Asset"):
        write_delivery({"path": str(tmp_path), "primary_file": path.name, "entries": [{"path": path.name}]},
                       {"mode": "path", "destination": str(tmp_path / "library")})
    assert not (tmp_path / "library").exists()


def test_surface_input_checks_local_usd_before_planning(tmp_path):
    from asset_factory.base_tools import run_base_tool

    outer = tmp_path / "sample"
    source = outer / "sample"
    source.mkdir(parents=True)
    path = source / "sample.usdc"
    stage = surface_asset.layer(path, "/sample")
    UsdGeom.Scope.Define(stage, "/sample/Geometry")
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    normal = [(0, 0, 1)] * 3
    high = "/sample/Geometry/sample_high"
    _mesh(stage, high, points, [3], [0, 1, 2], normals=normal)
    stage.GetRootLayer().Save()
    inputs = {"asset_source": {"file_path": str(outer)}}
    with pytest.raises(ValueError, match="缺少 High / Sim"):
        run_base_tool("deformable_surface_check", inputs, {}, tmp_path / "invalid")
    _mesh(stage, "/sample/Geometry/sample_sim", points, [3], [0, 1, 2], normals=normal)
    stage.GetRootLayer().Save()
    result = run_base_tool("deformable_surface_check", inputs, {}, tmp_path / "valid")
    assert result["report"]["passed"] and result["report"]["source"] == str(path)
    assert result["report"]["roles"]["high"]["source"] == high
    assert result["report"]["bind_pose"] == "mesh_points"
    assert result["asset_files"]["source_asset_root"] == str(outer)


@pytest.mark.parametrize("reject", ["physics", "package", None])
def test_cloth_template_checks_gate_conversion_and_verify_final_write(tmp_path, monkeypatch, reject):
    from asset_factory import engine
    from asset_factory.cloth_pipeline import cloth_template
    from asset_factory.providers import APIConfig

    graph = cloth_template()
    names = {node.name: node for node in graph.nodes.values()}
    surface = names["转换 · Deformable Surface"]
    writer = names["Write · 完整 USD Asset"]
    handoff = names["交付 USD · 原生回读"]
    intermediate = names["Write · 中间 USDC"]
    physics = names["AI · Surface 物理配置"]
    conversion = names["AI · Deformable Surface 转换规划"]
    gates = {"physics": names["AI 检查 · Surface 物理回读"], "package": names["AI 检查 · USD 结构与交付"]}
    assert all(Path(path).is_file() for node in [physics, conversion, *gates.values()] for path in node.params["skill_files"])
    assert names["本地原料目录"].params["file_path"] == names["Nucleus 原料目录"].params["uri"] == ""
    assert intermediate.params["destination"] == writer.params["destination"] == ""
    physx = names["添加 PhysX · 中间 USDC"]
    verify = names["回读 · 已写出 USD"]
    keep = {n.id for n in (surface, writer, handoff, intermediate, physics, conversion, physx, verify,
                           *gates.values())}
    for node in list(graph.nodes.values()):
        if node.id not in keep and node.kind not in ("begin", "end"):
            graph.remove(node.id)
    mesh_path = tmp_path / "input.obj"
    mesh_path.touch()
    mesh = graph.add("mesh_import", file=str(mesh_path))
    for role in ("sim", "high", "low"):
        graph.connect(mesh.id, "model", handoff.id, role)
    graph.connect("begin", "exec", handoff.id, "exec")
    writer.params["destination"] = str(tmp_path / "library")
    writer.ai_cap["enabled"] = False
    intermediate.params["destination"] = str(tmp_path / "geometry")
    physics.params["offline_outputs"] = {"physics_parameters": {"omniphysics:density": 180}, "reason": "test"}
    conversion.params["offline_outputs"] = {"mode": "deformable_surface", "body_name": "Panel", "material_labels": {}, "reason": "test"}
    for key, gate in gates.items():
        gate.params["offline_verdict"] = {"status": "fail" if key == reject else "pass",
                                          "findings": ["examined report"], "repair": ""}
    published = []
    def native(kind, inputs, params, folder, **kwargs):
        if kind == "mesh_import":
            return {"model": {"path": str(mesh_path)}}
        if kind == "surface_physx":
            assert "asset_files" in inputs and params["physics_parameters"] == {"omniphysics:density": 180}
        if kind == "usd_asset_convert":
            assert params["body_name"] == "Panel" and params["physics_parameters"] == {}
        if kind == "usd_delivery_readback":
            assert published and "asset_files" in inputs
            return {"report": {"passed": reject != "package", "package_bytes_match": True,
                               "composition_errors": [], "unresolved_dependencies": [],
                               "physics_material_bound": True, "usd_preview_surface_bound": True,
                               "units": {"up_axis": "Z"}}}
        if kind == "write" and params["mode"] == "path":
            published.append(params["destination"])
        return {"asset_files": {"path": str(folder)}, "report": {"passed": True}}

    monkeypatch.setattr(engine, "run_base_tool", native)
    executor = engine.Executor(graph, APIConfig(), tmp_path / "runs")
    if reject:
        with pytest.raises(ValueError, match=gates[reject].name):
            executor.run()
        assert published == ([] if reject == "physics" else [writer.params["destination"]])
    else:
        results, _ = executor.run()
        assert "end" in results and published == [writer.params["destination"]]


def test_surface_override_types_and_solver_limits():
    from asset_factory.surface_asset import CONTACT_OFFSET, SURFACE_THICKNESS, surface_parameters

    for value in ({"omniphysics:staticFriction": 1}, {"omniphysics:surfaceThickness": -1},
                  {"physxDeformableBody:selfCollision": 1}, {"physxDeformableBody:solverPositionIterationCount": 300},
                  {CONTACT_OFFSET: .006}, {CONTACT_OFFSET: True}):
        with pytest.raises(ValueError):
            surface_parameters(value)
    assert surface_parameters({"physxDeformableBody:collisionPairUpdateFrequency": 0})["physxDeformableBody:collisionPairUpdateFrequency"] == 0
    assert surface_parameters({SURFACE_THICKNESS: .012})[CONTACT_OFFSET] == pytest.approx(.014)
    assert surface_parameters({CONTACT_OFFSET: .0075})[CONTACT_OFFSET] == .0075

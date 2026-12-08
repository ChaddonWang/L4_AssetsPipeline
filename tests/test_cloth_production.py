import json
from pathlib import Path

import pytest

from asset_factory.ai_cap import frozen_inputs, settings
from asset_factory.cloth_pipeline import cloth_production
from asset_factory.cloth_source import local_raw
from asset_factory.engine import Executor
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig, Providers


OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


@pytest.mark.parametrize("loop_style", ["legacy", "direct", "feedback"])
def test_collar_failure_retries_only_the_local_mesh_and_preserves_the_boundary(tmp_path, loop_style):
    import numpy as np

    from asset_factory.cloth_mesh import read_mesh

    source = tmp_path / "collar.obj"
    source.write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nv 0 1 0\nv .16 .20 0\nv 2 1 0\n"
                      "v 0 2 0\nv 1 2 0\nv 2 2 0\nf 1 2 5 4\nf 2 3 6 5\nf 4 5 8 7\nf 5 6 9 8\n")
    graph = Graph()
    explicit_foreach = loop_style != "legacy"
    raw = graph.add("mesh_import", file=str(source))
    collar = graph.add("mesh_collar_flow", region=[0, 0, 0, 1, 1, 1], max_edge_ratio=3.,
                       min_angle=12., max_bad_fraction=0., max_displacement=.9)
    gate = graph.add("ai_validate", instruction="Inspect the collar.", retry_attempts=1 if explicit_foreach else 3,
                     recovery_points={"repair collar": collar.id},
                     report_checks=[{"field": "report.passed", "value": True, "repair": "repair collar"}],
                     offline_verdict={"status": "pass", "findings": [], "repair": ""})
    graph.connect(raw.id, "model", collar.id, "model")
    graph.connect(collar.id, "report", gate.id, "report")
    if explicit_foreach:
        controller = graph.add("foreach", count=3)
        observed = graph.add("mesh_inspect", self_intersections=False)
        graph.connect(gate.id, "validation", controller.id, "validation")
        graph.connect(controller.id, "completed", observed.id, "exec")
        graph.connect(collar.id, "model", observed.id, "model")
        if loop_style == "feedback":
            graph.connect(controller.id, "exec", collar.id, "exec")
            first = graph.insert_null(next(e for e in graph.edges if e.target == controller.id and e.input == "validation"), 0, 300)
            second = graph.insert_null(next(e for e in graph.edges if e.source == first.id), -300, 300)
    else:
        controller = gate
    targets = [observed.id] if loop_style == "feedback" else None
    results, folder = Executor(Graph.from_dict(graph.to_dict()), APIConfig(), tmp_path / "runs", demo=True).run(targets)
    fixed = results[collar.id]
    assert fixed["report"]["before_bad_faces"] == 1
    assert fixed["report"]["bad_face_count"] == 0 and fixed["report"]["moved_vertices"] == 1
    assert len(results[gate.id]["validation_loop"]["attempts"]) == 2
    if explicit_foreach:
        assert [item["state"] for item in results[controller.id]["work_items"]] == ["error", "done"]
        assert results[observed.id]["model"] == fixed["model"]
    if loop_style == "feedback":
        assert results[first.id]["out"] == results[second.id]["out"] == results[gate.id]["validation"]
        assert (Path(folder) / controller.id / "attempt_02" / "previous_validation.json").exists()
    assert not (Path(folder) / controller.id / "attempt_02" / raw.id).exists()
    before, after = read_mesh(source, native=True), read_mesh(fixed["model"]["path"], native=True)
    boundary = [i for i in range(9) if i != 4]
    assert np.array_equal(before.points[boundary], after.points[boundary])
    assert [f.points for f in before.faces] == [f.points for f in after.faces]


def test_export_file_outline_accepts_direct_and_normalized_bundles(tmp_path, qt_app):
    from asset_factory.ui.viewer import PreviewPanel

    panel = PreviewPanel()
    for name, status in [("shirt.fbx", "ready"), ("shirt.usda", "geometry_ready"), ("incoming/raw.usdc", "actual")]:
        outline = {"path": str(tmp_path), "entries": [{"path": name, "directory": False, "status": "ready"}],
                   "status": status, "primary_file": name}
        panel.show_result({"asset_files": {"outline": outline} if status == "actual" else outline})
        assert panel.tabs.currentIndex() == panel.outline_tab
        assert panel.file_outline.outline["primary_file"] == name
        root = panel.file_outline.tree.topLevelItem(0)
        assert root.child(0).text(0) == name.split("/")[0]


@pytest.mark.parametrize("format_name", ["USD", "FBX"])
def test_polo_delivery_switch_only_calls_selected_export(format_name, tmp_path, monkeypatch):
    from asset_factory import engine

    directory = Path(__file__).parents[1] / "projects" / "men_s_polo_shirt_short_sleeve"
    path = directory / (directory.name + ".ozoo")
    if not path.is_file():
        pytest.skip("requires the local Polo project")
    graph = Graph.load(path)
    switch = next(node for node in graph.nodes.values() if node.name == "Switch · 交付格式")
    assert switch.params["condition"] is False
    switch.params["condition"] = format_name == "FBX"
    exported = {node.id for node in graph.nodes.values() if node.kind == "cloth_export"}
    reviews = {edge.target for edge in graph.edges if edge.source in exported and edge.output == "report"}
    selection = exported | reviews | {switch.id, "begin", "end"}
    graph.edges = [edge for edge in graph.edges if edge.source in selection and edge.target in selection]
    graph.nodes = {node.id: node for node in graph.nodes.values() if node.id in selection}
    graph.groups.clear()
    for name in list(graph.variables):
        graph.remove_variable(name)
    p = tmp_path / "model.obj"
    p.write_text(OBJ)
    source = graph.add("mesh_import", file=str(p))
    for node in graph.nodes.values():
        if node.kind == "cloth_export":
            for role in ("sim", "low", "high"):
                graph.connect(source.id, "model", node.id, role)
        elif node.id in reviews:
            node.params["offline_verdict"] = {"status": "pass", "findings": [], "repair": ""}
    calls = []
    original = engine.run_base_tool

    def run(kind, inputs, params, folder, **kwargs):
        if kind != "cloth_export":
            return original(kind, inputs, params, folder, **kwargs)
        selected = params["format"]
        calls.append(selected)
        return {"report": {f"native_{selected}_roundtrip_verified": True}}

    monkeypatch.setattr(engine, "run_base_tool", run)
    monkeypatch.setattr("asset_factory.cloth_fbx.sdk_paths", lambda: None)
    results, _ = Executor(graph, APIConfig(), tmp_path / "runs", demo=True).run()
    assert calls == [format_name.lower()]
    assert {graph.nodes[nid].name for nid in reviews & results.keys()} == {f"AI 校验 · {format_name} 回读"}


def test_uv_child_area_floor_enlarges_only_the_small_island():
    import numpy as np

    from asset_factory.cloth_mesh import Mesh, new_face
    from asset_factory.uv_packing import _child_triangle_area, enlarge_small_islands

    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]])
    uv = [(0., 0.), (.3, 0.), (0., .3), (.7, .7), (.7001, .7), (.7, .7001)]
    faces = [new_face([0, 1, 2]), new_face([3, 4, 5])]
    for face in faces:
        face.uv = tuple(face.points)
    mesh = Mesh(points, faces, uv.copy(), [])
    report = enlarge_small_islands(mesh, 3e-9)
    assert [item["first_face"] for item in report["enlarged_islands"]] == [1]
    assert faces[0].uv == (0, 1, 2)
    coordinates = np.array([mesh.uv[i] for i in faces[1].uv])
    assert _child_triangle_area(coordinates) == pytest.approx(3e-9)
    assert np.array_equal(mesh.points, points)


def test_cached_patch_invalidates_on_input_change_and_frozen_input_prunes_dependencies(tmp_path, monkeypatch):
    from asset_factory import engine

    original = tmp_path / "original.obj"
    original.write_text(OBJ)
    graph = Graph()
    source = graph.add("model_input", source_mode="file", file=str(original))
    inspection = graph.add("mesh_inspect", self_intersections=False)
    reduce = graph.add("reduce")
    reduce.ai_cap = settings("reduce", {"fields": ["keep_percent"]})
    tail = graph.add("mesh_inspect", self_intersections=False)
    graph.connect(source.id, "model", inspection.id, "model")
    graph.connect(inspection.id, "model", reduce.id, "model")
    graph.connect(inspection.id, "report", reduce.id, "ai_context")
    graph.connect(inspection.id, "exec", reduce.id, "exec")
    graph.connect(reduce.id, "model", tail.id, "model")
    calls = []

    def prompt(self, params, payload, images):
        calls.append(json.loads(payload))
        return '{"parameters":{"keep_percent":72},"reason":"fixture"}'

    def process(kind, model, parameters, folder, cancelled, log):
        assert kind == "reduce" and parameters["keep_percent"] == 72
        result = folder / "mesh.obj"
        result.write_bytes(Path(model["path"]).read_bytes())
        return {"path": str(result)}

    monkeypatch.setattr(Providers, "prompt", prompt)
    monkeypatch.setattr(engine, "process_geometry", process)
    config, output = APIConfig(), tmp_path / "output"
    first, _ = Executor(graph, config, output, demo=False).run()
    assert first[reduce.id]["ai_cap"]["source"] == "api"
    assert calls[0]["inputs"]["ai_context"]["polygons"] == 1
    second, _ = Executor(graph, config, output, demo=True).run()
    assert second[reduce.id]["ai_cap"]["source"] == "cache"
    assert len(calls) == 1

    original.write_text(OBJ.replace("v 1 0 0", "v 2 0 0"))
    with pytest.raises(ValueError, match="暂无匹配缓存"):
        Executor(graph, config, output, demo=True).run()
    original.unlink()
    reduce.ai_cap["frozen"] = True
    saved = tmp_path / "frozen.1011"
    graph.save(saved)
    reopened = Graph.load(saved)
    pinned = frozen_inputs(reopened, output, config)
    assert set(pinned) == {reduce.id}
    assert [edge.input for edge in reopened.edges if not reopened.active_edge(edge, pinned)] == [
        "model", "ai_context", "exec"
    ]
    results, _ = Executor(reopened, config, output, demo=True).run()
    assert set(results) == {"begin", reduce.id, tail.id, "end"}
    assert results[reduce.id]["ai_cap"]["source"] == "frozen"
    assert Path(results[reduce.id]["model"]["path"]).read_text() == OBJ
    assert len(calls) == 1


def test_ai_cap_routes_inputs_and_marks_parameters(qt_app):
    from asset_factory.ui.graph_view import GraphScene

    graph = Graph()
    upstream = graph.add("mesh_inspect")
    quad = graph.add("quad_remesh", 340, target_count=2800)
    quad.ai_cap = settings(quad.kind, {"fields": ["target_count", "adaptive"]})
    for output, inlet in (("exec", "exec"), ("model", "model"), ("report", "ai_context")):
        graph.connect(upstream.id, output, quad.id, inlet)
    scene = GraphScene()
    scene.load(graph)
    item = scene.node_items[quad.id]
    assert {edge.edge.input for edge in scene.edge_items} == {"exec", "model", "ai_context"}
    for edge in scene.edge_items:
        assert item.cap_rect.top() < edge.target.y() < item.cap_rect.bottom()
        assert edge.path().currentPosition() == edge.target.scenePos()
        assert scene.port_at(edge.target.scenePos()) is edge.target
    assert item.ports[(True, "model")].y() == item.body_input_y["model"]

    rows = item.parameters.rows
    assert rows["target_count"].property("aiParameter") == "planned"
    assert rows["adaptive"].property("aiParameter") == "planned"
    assert not rows["feature_boundaries"].property("aiParameter")
    item.result = {"ai_cap": {"source": "api", "parameters": {"target_count": 3600}}}
    item.refresh()
    assert rows["target_count"].property("aiParameter") == "applied"
    assert "3600" in item.parameters.fields["target_count"].toolTip()
    assert not rows["adaptive"].property("aiParameter")
    assert quad.params["target_count"] == 2800

    scene.set_frozen_nodes({quad.id})
    assert all(not edge.active for edge in scene.edge_items)
    scene.set_frozen_nodes(set())
    quad.ai_cap["enabled"] = False
    scene.load(graph)
    assert {edge.edge.input: edge.target.y() > 0 for edge in scene.edge_items} == {
        "exec": True, "model": True, "ai_context": False
    }
    assert {edge.edge.input for edge in scene.edge_items if edge.active} == {"exec", "model"}

    switch = graph.add("path_switch", 720)
    switch.ai_cap = settings(switch.kind, {})
    graph.connect(upstream.id, "report", switch.id, "ai_context")
    scene.load(graph)
    switch_edge = next(edge for edge in scene.edge_items if edge.edge.target == switch.id)
    assert switch_edge.active and switch_edge.target.y() < 0


def test_analysis_only_cap_round_trips_and_runs_before_a_regular_ai_node(tmp_path, monkeypatch):
    graph = Graph()
    source = graph.add("text_input", text="sample surface")
    node = graph.add("prompt_ai", provider="OpenAI")
    node.ai_cap = settings(node.kind, {"instruction": "Inspect input wording"})
    graph.connect(source.id, "text", node.id, "text")
    path = tmp_path / "analysis.1011"
    graph.save(path)
    graph = Graph.load(path)
    assert graph.nodes[node.id].ai_cap["fields"] == []
    calls = []

    def prompt(provider, params, text, images):
        calls.append(text)
        if len(calls) == 1:
            assert "Leave the node's parameters unchanged" in params["instruction"]
            assert json.loads(text)["inputs"] == {"text": "sample surface"}
            provider.record_billing({"cost_usd": .01})
            return '{"parameters":{},"reason":"Input has a surface description."}'
        assert text == "sample surface"
        provider.record_billing({"cost_usd": .02})
        return "native output"

    monkeypatch.setattr(Providers, "prompt", prompt)
    results, _ = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False).run([node.id])
    result = results[node.id]
    assert result["text"] == "native output"
    assert result["ai_cap"]["reason"] == "Input has a surface description."
    assert result["ai_cap"]["billing"]["amount"] == .01
    assert result["billing"]["amount"] == .02
    assert graph.nodes[node.id].params == node.params

    calls.clear()
    graph.nodes[node.id].ai_cap.update(enabled=False, skill_files=[str(tmp_path / "missing.md")])
    graph.save(path)
    bypassed = Graph.load(path)

    def original_prompt(provider, params, text, images):
        calls.append(text)
        return "original output"

    monkeypatch.setattr(Providers, "prompt", original_prompt)
    results, _ = Executor(bypassed, APIConfig(keys={"OpenAI": "test"}), tmp_path / "bypassed", demo=False).run([node.id])
    assert calls == ["sample surface"]
    assert results[node.id]["text"] == "original output"
    assert results[node.id]["ai_cap"] == {"source": "bypass", "parameters": {}}


def test_cloth_workflow_ports_and_3d_raw_selection(tmp_path):
    asset = tmp_path / "garment01"
    raw = asset / "3d_raw"
    raw.mkdir(parents=True)
    legacy = raw / "legacy.fbx"
    canonical = raw / "garment01_raw.usdc"
    legacy.touch()
    canonical.touch()
    assert local_raw(asset, "") == (canonical, "garment01")
    assert local_raw(asset, "3d_raw/legacy.fbx") == (legacy, "garment01")
    graph = cloth_production(str(asset))
    graph = Graph.from_dict(graph.to_dict())
    export, = (node for node in graph.nodes.values() if node.kind == "cloth_export")
    assert export.params["format"] == "fbx"
    assert set(graph.order([export.id])) == set(graph.nodes) - {"end"}
    assert set(graph.order([export.id], pinned={})) == {
        node.id for node in graph.nodes.values() if node.kind not in {"omniPath", "end"}
    }
    assert {"sim", "low", "high", "bind_sim", "bind_high", "raw"} == {
        edge.input for edge in graph.edges if edge.target == export.id
    }
    assert {"remesh", "quad_remesh", "mesh_fold", "uv_layout"} == {
        node.kind for node in graph.nodes.values() if node.ai_cap
    }


def test_cloth_switch_reads_only_the_selected_source(tmp_path, monkeypatch):
    from asset_factory import nucleus, tool_worker
    from asset_factory.base_tools import compute_tool

    asset = tmp_path / "local_asset"
    raw_dir = asset / "3d_raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "panel.obj").write_text(OBJ)
    graph = cloth_production(str(asset))
    for node in list(graph.nodes.values()):
        if node.kind not in {"file_path", "omniPath", "path_switch", "mesh_import"}:
            graph.remove(node.id)
    local, remote, switch, importer = (node for node in graph.nodes.values() if node.kind not in {"begin", "end"})
    remote.params["uri"] = "omniverse://nucleus.example/online_asset"
    credentials = ("session-user", "session-password")
    config = APIConfig(nucleus={"nucleus.example": credentials})
    calls = []

    def read_path(uri, login):
        assert login == credentials
        calls.append(uri)
        if uri.endswith("/panel.obj"):
            return {"uri": uri, "file": {"size": len(OBJ), "modified": "2026-11-23"}, "directory": False}
        entries = ([{"name": "3d_raw", "directory": True}] if uri == remote.params["uri"]
                   else [{"name": "panel.obj", "directory": False}])
        return {"uri": uri, "entries": entries, "directory": True}

    def download(uri, path, login):
        assert login == credentials
        calls.append("download:" + uri)
        path.write_text(OBJ)

    monkeypatch.setattr(nucleus, "read_path", read_path)
    monkeypatch.setattr(nucleus, "download", download)
    monkeypatch.setattr(tool_worker, "run_worker",
                        lambda kind, inputs, params, folder, login, *_: compute_tool(kind, inputs, params, folder, login))

    results, _ = Executor(graph, config, tmp_path / "runs").run()
    assert set(results) == {"begin", local.id, switch.id, importer.id, "end"}
    assert results[importer.id]["model"]["asset_id"] == "local_asset"
    assert calls == []

    local.params["file_path"] = ""
    switch.params["source"] = "nucleus"
    path = tmp_path / "cloth.1011"
    graph.save(path)
    reopened = Graph.load(path)
    assert reopened.nodes[switch.id].params["source"] == 1
    assert reopened.edges == graph.edges
    results, _ = Executor(reopened, config, tmp_path / "runs").run([importer.id])
    assert set(results) == {"begin", remote.id, switch.id, importer.id}
    assert results[importer.id]["model"]["asset_id"] == "online_asset"
    asset_uri = remote.params["uri"]
    raw_uri = asset_uri + "/3d_raw"
    model_uri = raw_uri + "/panel.obj"
    assert calls == [asset_uri, raw_uri, model_uri, raw_uri, "download:" + model_uri]
    calls.clear()
    cached, _ = Executor(reopened, config, tmp_path / "runs").run([importer.id])
    assert calls == [asset_uri, raw_uri, model_uri]
    assert Path(cached[importer.id]["model"]["path"]).is_file()


def test_invalid_ai_parameter_never_calls_native_tool(tmp_path, monkeypatch):
    from asset_factory import engine

    original = tmp_path / "original.obj"
    original.write_text(OBJ)
    graph = Graph()
    source = graph.add("model_input", source_mode="file", file=str(original))
    remesh = graph.add("remesh")
    remesh.ai_cap = settings("remesh", {"fields": ["target_size"]})
    graph.connect(source.id, "model", remesh.id, "model")
    monkeypatch.setattr(Providers, "prompt", lambda *_: '{"parameters":{"target_size":-1},"reason":"invalid"}')
    monkeypatch.setattr(engine, "process_geometry", lambda *_: pytest.fail("native tool ran with invalid parameters"))
    with pytest.raises(ValueError, match="target_size"):
        Executor(graph, APIConfig(), tmp_path / "output", demo=False).run()
    assert not list((tmp_path / "output").rglob("plan.json"))


def test_confirmed_seam_matching_only_emits_continuous_boundary_pairs():
    from asset_factory.cloth_mesh import Mesh, new_face
    from asset_factory.cloth_repair import match_seams
    from asset_factory.cloth_ops import inspect, sew
    import numpy as np

    model = Mesh(np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                           [1.01, 0., 0.], [0.01, 1., 0.], [1., 1., 0.]]),
                 [new_face((0, 1, 2)), new_face((4, 3, 5))], [], [])
    result = match_seams(model, {"source_face_ids": [14, 52]},
                         {"component_pairs": [[14, 52]], "minimum_pairs": 2, "tolerance": .08})
    assert result["pairs"] == [[1, 3], [2, 4]]
    sew(model, {"pairs": result["pairs"], "tolerance": .08, "bridge_chains": [], "fill_loops": []})
    report = inspect(model, {"self_intersections": True})
    assert len(report["components"]) == len(report["boundary_loops"]) == 1
    assert not report["nonmanifold_edges"] and not report["self_intersecting_faces"]


def test_quad_pairing_preserves_source_charts_and_contact_repair_keeps_indices():
    from asset_factory.cloth_mesh import Face, Mesh
    from asset_factory.cloth_repair import pair_quads, repair_contacts
    import numpy as np

    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    faces = [Face(ids, ids, (None,)*3) for ids in ((0, 1, 2), (0, 2, 3))]
    mesh = Mesh(points, faces, [(0., 0.), (1., 0.), (1., 1.), (0., 1.)], [])
    converted, report = pair_quads(mesh, 4)
    assert report == {"quads": 1, "triangles": 0, "source_uv_charts": 1}
    assert converted.faces[0].labels[1] == "source_chart_0"
    order = converted.faces[0].points
    outcome = repair_contacts(converted, {"iterations": 4, "max_displacement": .45})
    assert outcome["history"] == [0]
    assert converted.faces[0].points == order
    np.testing.assert_array_equal(converted.points, points)


def test_quad_pairing_preserves_uv_charts_next_to_an_untextured_patch():
    import numpy as np

    from asset_factory.cloth_mesh import Face, Mesh, new_face
    from asset_factory.cloth_repair import chart_seams, pair_quads

    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [.5, -1., 0.]])
    faces = [Face(ids, ids, (None,) * 3) for ids in ((0, 1, 2), (0, 2, 3))]
    faces.append(new_face((1, 0, 4)))
    mesh = Mesh(points, faces, [(0., 0.), (1., 0.), (1., 1.), (0., 1.)], [])

    converted, report = pair_quads(mesh, 4)

    assert report == {"quads": 1, "triangles": 1, "source_uv_charts": 2}
    assert chart_seams(converted) == [[0, 1]]

def test_measure_bind_contact_and_preserve_control_point_order():
    import numpy as np
    from asset_factory.cloth_binding import contact_sites, bind_pose
    from asset_factory.cloth_mesh import Mesh, new_face
    from asset_factory.cloth_ops import compare_topology
    from copy import deepcopy
    pts=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,.08],[1,0,.08],[0,1,.08]])
    m=Mesh(pts,[new_face([0,1,2]),new_face([5,4,3])],[],[])
    before=deepcopy(m)
    candidates=contact_sites(m)
    assert candidates and candidates[0]["gap_cm"]==pytest.approx(.08)
    report=bind_pose(m,[candidates[0]],.3,2,True)
    assert report["gap_increase_cm"][0]==pytest.approx(.3)
    assert compare_topology(before,m)["passed"]


def test_template_local_ai_and_fold_coverage():
    import numpy as np
    from asset_factory.cloth_pipeline import cloth_template
    from asset_factory.cloth_visual import make_returns
    from asset_factory.cloth_mesh import Mesh,new_face
    g=cloth_template()
    assert g.nodes[g.mesh_reference].kind=="mesh_preview"
    from asset_factory.task_supervision import supervisor_for

    supervisor = supervisor_for(g)
    overall = g.nodes[supervisor.params["planner"]]
    assert overall.name == "AI 任务规划"
    assert not g.variables
    assert not any(n.kind == "global_variables" for n in g.nodes.values())
    assert {"target_count","panels","shape_smoothing","decisions"}.isdisjoint(overall.params["outputs"])
    for kind,param in [("cloth_returns","decisions"),("cloth_quads","target_count"),("cloth_panel_uv","method")]:
        stage=next(n for n in g.nodes.values() if n.kind==kind)
        driver=next(e.source for e in g.edges if e.target==stage.id and e.input=="param_"+param)
        assert g.nodes[driver].kind=="ai_recognize" and driver!=overall.id
    with pytest.raises(ValueError,match="每个开口"):
        make_returns(Mesh(np.array([[0.,0,0],[1,0,0],[0,1,0]]),[new_face([0,1,2])],[],[]),[])


def test_cloth_work_nodes_are_between_begin_and_end_on_execution_edges():
    from asset_factory.cloth_pipeline import cloth_template

    graph = cloth_template()
    execution_edges = [edge for edge in graph.edges if edge.is_execution]

    def reachable(start, source, target):
        reached = {start}
        pending = [start]
        while pending:
            nid = pending.pop()
            for edge in execution_edges:
                if getattr(edge, source) == nid and (neighbor := getattr(edge, target)) not in reached:
                    reached.add(neighbor)
                    pending.append(neighbor)
        return reached

    work = {node.id for node in graph.nodes.values() if node.spec.executable} - {"begin", "end"}
    assert next(node.id for node in graph.nodes.values() if node.kind == "mesh_import") in work
    assert work <= reachable("begin", "source", "target")
    assert work <= reachable("end", "target", "source")


@pytest.mark.parametrize("bind, attachment, fmt", [
    (False, False, "FBX"),
    (True, False, "USD"),
    (False, True, "USD"),
    (True, True, "USD"),
])
def test_cloth_optional_switch_paths_rejoin_before_delivery(tmp_path, monkeypatch, bind, attachment, fmt):
    from asset_factory import engine
    from asset_factory.cloth_pipeline import cloth_template

    graph = cloth_template()
    nodes = {node.name: node for node in graph.nodes.values()}
    keep = {
        "Begin", "End", "导入 3d_raw", "AI 任务规划", "Switch · 汇总 Bind 与软连接需求",
        "Switch · 是否需要布层分离或软连接", "Bind / 软连接 · 实测非邻接层片",
        "AI · 分离姿态与软连接选区", "Switch · 是否制作 Bind", "Bind · sim 层片分离与点序验收",
        "Bind · high 层片分离与点序验收", "Switch · 是否制作软连接", "软连接 · 最终 Sim 顶点配对",
        "Switch · 交付格式", "交付 FBX · 原生回读", "交付 USD · 原生回读",
    }
    for node in list(graph.nodes.values()):
        if node.name not in keep:
            graph.remove(node.id)
    source = tmp_path / "panel.obj"
    source.write_text(OBJ)
    raw = nodes["导入 3d_raw"]
    raw.params.update(file=str(source), raw_asset=False)
    structure = nodes["AI 任务规划"]
    structure.params["offline_outputs"] = {"structure": "test", "needs_bind": bind, "needs_attachment": attachment,
                                           "source_front_axis": "unknown", "attachment_panels": []}
    planner = nodes["AI · 分离姿态与软连接选区"]
    planner.params["offline_outputs"] = {"bind_sites": [0] if bind else [],
                                         "attachments": [0] if attachment else [],
                                         "distance": 1, "stiffness": 100, "reason": "test"}
    graph.connect("begin", "exec", raw.id, "exec")
    graph.connect(raw.id, "exec", structure.id, "exec")
    graph.connect(structure.id, "exec", nodes["Switch · 是否需要布层分离或软连接"].id, "exec")
    for name in ("Bind / 软连接 · 实测非邻接层片", "Bind · sim 层片分离与点序验收",
                 "Bind · high 层片分离与点序验收", "软连接 · 最终 Sim 顶点配对"):
        graph.connect(raw.id, "model", nodes[name].id, "model")
    for mode in ("FBX", "USD"):
        for role in ("sim", "low", "high"):
            graph.connect(raw.id, "model", nodes[f"交付 {mode} · 原生回读"].id, role)
    nodes["Switch · 交付格式"].params["condition"] = fmt == "FBX"

    native = engine.run_base_tool
    calls = []

    def run_tool(kind, inputs, params, folder, **kwargs):
        calls.append(kind)
        if kind == "cloth_sites":
            assert (params["needs_bind"], params["needs_attachment"]) == (bind, attachment)
            return {"report": {"site_candidates": [{}]}}
        if kind in ("cloth_binding", "cloth_attachment"):
            assert params["required"] is True and params["site_ids"] == [0]
            return {"model": inputs["model"], "report": {"passed": True}}
        if kind == "cloth_export":
            assert params["format"] == fmt.lower()
            assert ("bind_sim" in inputs) == ("bind_high" in inputs) == bind
            assert ("attachment" in inputs) == attachment
            return {"report": {"passed": True}}
        return native(kind, inputs, params, folder, **kwargs)

    monkeypatch.setattr("asset_factory.cloth_fbx.sdk_paths", lambda: None)
    monkeypatch.setattr(engine, "run_base_tool", run_tool)
    results, _ = Executor(graph, APIConfig(), tmp_path / "runs", demo=True).run()
    assert "end" in results and (planner.id in results) == (bind or attachment)
    assert calls.count("cloth_sites") == int(bind or attachment)
    assert calls.count("cloth_binding") == (2 if bind else 0)
    assert calls.count("cloth_attachment") == int(attachment)
    assert calls[-1] == "cloth_export"


def test_conditional_attachment_usd_roundtrip(tmp_path):
    from pxr import Usd
    from asset_factory.base_specs import TOOLS
    from asset_factory.cloth_usd import export

    source = tmp_path / "layers.obj"
    source.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 0.1\nv 1 0 0.1\nv 0 1 0.1\n"
        "vt 0 0\nvt .4 0\nvt 0 .4\nvt .5 .5\nvt .9 .5\nvt .5 .9\nf 1/1 2/2 3/3\nf 6/6 5/5 4/4\n"
    )
    inputs = {role: {"path": str(source)} for role in ("sim", "low", "high")}
    inputs["attachment"] = {"required": True, "passed": True, "source_model": str(source),
                            "pairs": [[0, 3]], "stiffness": 12.5}
    result = export(inputs, {**TOOLS["cloth_export"].defaults, "asset_id": "sample"}, tmp_path)
    assert result["report"]["attachment"] == {"authored_pairs": 1, "native_roundtrip": True, "solver_tested": False}
    stage = Usd.Stage.Open(str(tmp_path / "delivery/sample.usdc"))
    prim = stage.GetPrimAtPath("/sample/Attachments/fold")
    assert prim.GetTypeName() == "OmniPhysicsVtxVtxAttachment"
    assert list(prim.GetAttribute("omniphysics:vtxIndicesSrc1").Get()) == [3]


def test_panel_selection_routes_a_point_contact_back_to_the_material_stage(tmp_path):
    from asset_factory.cloth_stages import construct

    source = tmp_path / "two_panels.obj"
    source.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv -1 0 0\nv 0 -1 0\n"
        "g left\nf 1 2 3\ng right\nf 1 4 5\n"
    )
    inputs = {"model": {"path": str(source)}}
    failed = construct("cloth_select", inputs, {"panels": [0, 1]}, tmp_path)
    assert failed["report"]["passed"] is False
    assert failed["report"]["branched_boundaries"] == 1
    assert "model" not in failed
    repaired = construct("cloth_select", inputs, {"panels": [0]}, tmp_path)
    assert repaired["report"]["passed"] is True
    assert repaired["report"]["branched_boundaries"] == 0


def test_invalid_connected_uv_padding_is_returned_to_its_stage_review(tmp_path):
    graph = Graph()
    uv = graph.add("cloth_panel_uv")
    check = graph.add("ai_validate")
    graph.connect(uv.id, "report", check.id, "report")
    executor = Executor(graph, APIConfig(), tmp_path, demo=True)
    result = executor.execute_node(uv, {"param_padding": 614}, {}, tmp_path)
    assert result["report"]["passed"] is False
    assert result["report"]["attempted_parameters"] == {"padding": 614}
    assert "1–64" in result["report"]["failure"]


def test_legacy_document_and_export_load_as_current_nodes(tmp_path):
    import json

    graph = Graph()
    document = graph.add("agent_skill")
    planner = graph.add("ai_recognize")
    graph.connect(document.id, "document", planner.id, "document")
    fbx = graph.add("cloth_export")
    usd = graph.add("cloth_export")
    review = graph.add("ai_validate")
    graph.connect(fbx.id, "report", review.id, "report")
    graph.connect(usd.id, "report", review.id, "secondary")
    data = graph.to_dict()
    old_doc = Path(__file__).parents[1] / "asset_factory/resources/cloth/cloth_plan.md"
    for node in data["nodes"]:
        if node["id"] == document.id:
            node.update(kind="markdown_input", params={"file": str(old_doc)})
        elif node["id"] in (fbx.id, usd.id):
            node["kind"] = "cloth_fbx" if node["id"] == fbx.id else "cloth_usd"
            node["params"].pop("format")
    path = tmp_path / "legacy.ozoo"
    path.write_text(json.dumps(data))
    restored = Graph.load(path)
    assert restored.edges == graph.edges
    assert restored.nodes[document.id].kind == "agent_skill"
    skill = Path(restored.nodes[document.id].params["file"])
    assert skill.name == "SKILL.md" and "服装结构约定" in skill.read_text()
    assert restored.nodes[fbx.id].kind == restored.nodes[usd.id].kind == "cloth_export"
    assert [restored.nodes[nid].params["format"] for nid in (fbx.id, usd.id)] == ["fbx", "usd"]
    restored.save(path)
    assert Graph.load(path).to_dict() == restored.to_dict()


def test_flat_towel_nested_shells_form_one_oriented_material_sheet():
    import numpy as np
    import trimesh
    from asset_factory.cloth_mesh import Mesh, new_face
    from asset_factory.towel_surface import midsurface

    outer = trimesh.creation.box(extents=(20, .3, 10))
    inner = trimesh.creation.box(extents=(19, .1, 9))

    def recover():
        raw = trimesh.util.concatenate((outer, inner))
        return midsurface(Mesh(raw.vertices, [new_face(f) for f in raw.faces], [], []))

    sheet = recover()
    assert np.max(np.abs(sheet.points[:, 1])) < 1e-8
    assert np.ptp(sheet.points, axis=0)[[0, 2]] == pytest.approx([19.92, 9.96])
    assert len(sheet.uv) == len(sheet.points)
    corners = sheet.points[list(sheet.faces[0].points)]
    assert np.cross(corners[1] - corners[0], corners[2] - corners[0])[1] > 0
    inner.apply_translation((20, 0, 0))
    with pytest.raises(ValueError, match="独立面片"):
        recover()

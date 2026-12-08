import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade

from asset_factory.engine import Executor
from asset_factory.graph import Graph, Node, SPECS
from asset_factory.normalization import PROMPT, default_outline, parse_plan, read_rules, validate_plan
from asset_factory.normalization_io import inventory
from asset_factory.providers import APIConfig
from asset_factory.raw_usd import convert, validate_usdc


@pytest.fixture
def external(tmp_path):
    root = tmp_path / "external"
    root.mkdir()
    Image.new("RGB", (8, 8), "red").save(root / "color.png")
    (root / "unused_broken.png").write_bytes(b"not an image")
    (root / "shirt.mtl").write_text("newmtl fabric\nKd 1 1 1\nmap_Kd color.png\n")
    obj = root / "shirt.obj"
    obj.write_text("mtllib shirt.mtl\no shirt\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
                   "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl fabric\nf 1/1 2/2 3/3 4/4\n")
    return obj


def plan(source="shirt.obj", asset_id="shirt"):
    return {"status": "ready", "asset_id": asset_id, "source_model": source, "message": ""}


def graph_for(source):
    graph = Graph("external intake")
    file = graph.add("file_path", file_path=str(source))
    normalize = graph.add("asset_normalize", 330, 0)
    importer = graph.add("mesh_import", 660, 0)
    graph.connect(file.id, "file_path", normalize.id, "target_file_path")
    graph.connect(normalize.id, "asset_files", importer.id, "asset_files")
    return graph, file, normalize, importer


def mock_ai(executor, monkeypatch, answer, calls):
    def request(*args, **kwargs):
        calls.append(kwargs["json"])
        return {"output": [{"content": [{"type": "output_text", "text": json.dumps(answer)}]}], "cost_usd": .004}
    monkeypatch.setattr(executor.providers, "request", request)


def test_file_path_to_ai_to_usdc_to_mesh_import(external, tmp_path, monkeypatch):
    graph, file, node, importer = graph_for(external)
    calls = []
    original = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in external.parent.iterdir()}
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False)
    mock_ai(executor, monkeypatch, plan(), calls)
    results, directory = executor.run()
    assert len(calls) == 1
    prompt = calls[0]["input"][0]["content"][0]["text"]
    assert prompt.startswith(PROMPT)
    assert "deformablecloth" in prompt
    assert results[file.id]["file_path"] == str(external)
    result = results[node.id]
    bundle = result["asset_files"]
    root = Path(bundle["path"])
    assert bundle["primary_file"] == "3d_raw/shirt_raw.usdc"
    output = root / bundle["primary_file"]
    assert output.read_bytes()[:8] == b"PXR-USDC"
    assert [path.name for path in root.iterdir()] == ["3d_raw"]
    assert len(list((root / "3d_raw/textures").iterdir())) == 1
    assert not list(root.rglob("*unused*"))
    assert not list(root.rglob("*.obj"))
    assert not any(term in str(path.relative_to(root)) for path in root.rglob("*") for term in ("_sim", "_high", "_low", "methodAgent", "methodDefault", "simready"))
    stage = Usd.Stage.Open(str(output))
    mesh = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [4]
    assert len(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()) == 4
    files = [attr.Get().path for prim in stage.Traverse() for attr in prim.GetAttributes()
             if attr.GetTypeName() == Sdf.ValueTypeNames.Asset and attr.Get() and attr.Get().path]
    assert len(files) == 1 and files[0].startswith("./textures/")
    assert result["report"]["status"] == "ready_for_processing"
    assert result["report"]["geometry_processing_performed"] is False
    assert result["billing"]["amount"] == .004
    assert results[importer.id]["model"]["polygon_count"] == 1
    assert original == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in external.parent.iterdir()}
    audit = Path(directory) / node.id / "normalization_audit"
    assert (audit / "rules.md").read_text() == read_rules(node.params)["content"]
    assert (audit / "prompt.txt").read_text() == PROMPT
    assert bundle["outline"]["prims"]


def test_ai_error_stops_pipeline_before_conversion(external, tmp_path, monkeypatch):
    graph, _, node, importer = graph_for(external)
    events, calls = [], []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False,
                        status=lambda *event: events.append(event))
    mock_ai(executor, monkeypatch, {"status": "error", "asset_id": "", "source_model": "", "message": "ambiguous model"}, calls)
    with pytest.raises(ValueError, match="AI 无法处理"):
        executor.run()
    assert len(calls) == 1
    assert not any(event[0] == importer.id for event in events)
    assert events[-1][0:2] == (node.id, "error")
    assert not list((tmp_path / "outputs").rglob("*.usdc"))


@pytest.mark.parametrize("problem", ["missing", "broken"])
def test_necessary_texture_failure_stops_without_publishing(external, tmp_path, monkeypatch, problem):
    texture = external.parent / "color.png"
    texture.unlink() if problem == "missing" else texture.write_bytes(b"corrupt")
    graph, _, _, importer = graph_for(external)
    calls, events = [], []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False,
                        status=lambda *event: events.append(event))
    mock_ai(executor, monkeypatch, plan(), calls)
    with pytest.raises(ValueError, match="贴图"):
        executor.run()
    assert not list((tmp_path / "outputs").rglob("*.usdc"))
    assert not list((tmp_path / "outputs").rglob("normalized.partial"))
    assert not any(event[0] == importer.id for event in events)


def test_bad_geometry_fails_without_repair(tmp_path, monkeypatch):
    source = tmp_path / "bad.obj"
    source.write_text("v 0 0 0\nf 1 2 3\n")
    graph, _, _, _ = graph_for(source)
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False)
    mock_ai(executor, monkeypatch, plan("bad.obj"), [])
    with pytest.raises(ValueError, match="索引|越界"):
        executor.run()
    assert not list((tmp_path / "outputs").rglob("*.usdc"))


def test_normalization_requires_ai_even_in_offline_mode(external, tmp_path):
    graph, _, _, _ = graph_for(external)
    with pytest.raises(ValueError, match="必须调用 AI"):
        Executor(graph, APIConfig(), tmp_path / "outputs", demo=True).run()
    assert not (tmp_path / "outputs").exists()


def test_custom_markdown_changes_paths_but_not_prompt(external, tmp_path, monkeypatch):
    rules = tmp_path / "custom.md"
    rules.write_text('Only convert raw files.\n```normalization\n' + json.dumps({
        "version": 1, "preset": "custom", "output_path": "incoming/{asset_id}.usdc", "texture_directory": "incoming/images"
    }) + '\n```\n')
    graph, _, node, _ = graph_for(external)
    node.params.update(preset="custom", rules_file=str(rules))
    calls = []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False)
    mock_ai(executor, monkeypatch, plan(), calls)
    results, _ = executor.run([node.id])
    assert results[node.id]["asset_files"]["primary_file"] == "incoming/shirt.usdc"
    assert calls[0]["input"][0]["content"][0]["text"].startswith(PROMPT)


def test_usd_input_preserves_current_geometry_and_relocates_textures(external, tmp_path):
    source = tmp_path / "source/3d_raw/a.usdc"
    convert(external, source, source.parent / "textures")
    result = tmp_path / "result/3d_raw/a_raw.usdc"
    report = convert(source, result, result.parent / "textures")
    assert report["meshes"] == 1 and report["polygons"] == 1
    assert report["texture_count"] == 1
    assert validate_usdc(result, result.parent.parent)["polygons"] == 1
    assert len(list((result.parent / "textures").iterdir())) == 1


def test_untextured_input_does_not_create_empty_texture_folder(tmp_path):
    source = tmp_path / "plain.obj"
    source.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    output = tmp_path / "output/3d_raw/plain_raw.usdc"
    report = convert(source, output, output.parent / "textures")
    assert report["texture_count"] == 0
    assert not (output.parent / "textures").exists()


@pytest.mark.parametrize("change", ["invented", "substitution", "traversal", "unexpected_code"])
def test_ai_plan_contract_rejects_unsafe_or_incorrect_plans(external, change):
    data = inventory(str(external))
    rules = read_rules({"preset": "deformablecloth"})
    candidate = plan()
    if change == "invented":
        candidate["source_model"] = "missing.obj"
    elif change == "substitution":
        data["files"].append({"path": "other.obj", "size": 1, "modified": ""})
        candidate["source_model"] = "other.obj"
    elif change == "traversal":
        candidate["asset_id"] = "../../escape"
    else:
        candidate["code"] = "print('unexpected')"
    with pytest.raises(ValueError):
        validate_plan(candidate, data, rules)
    with pytest.raises(ValueError):
        parse_plan("not JSON")


def test_file_path_save_roundtrip_and_node_outline(qt_app, external, tmp_path):
    from asset_factory.ui.main_window import MainWindow
    graph, file, normalize, _ = graph_for(external)
    project = tmp_path / "normalization.1011"
    graph.save(project)
    loaded = Graph.load(project)
    assert loaded.to_dict() == graph.to_dict()
    assert not SPECS["file_path"].executable
    assert SPECS["asset_normalize"].executable
    outline = default_outline(normalize.params)
    assert any(row["path"] == "3d_raw/<asset_id>_raw.usdc" for row in outline["entries"])
    assert not any("sim" in row["path"] or "high" in row["path"] for row in outline["entries"])
    window = MainWindow(restoring=True)
    try:
        window.reset_project(loaded)
        window.show()
        window.select_node(normalize.id)
        qt_app.processEvents()
        fields = window.scene.node_items[normalize.id].parameters.fields
        assert "target_file_path" in fields
        assert "instruction" not in fields
        assert window.preview.tabs.currentWidget() is window.preview.file_outline
        assert window.preview.file_outline.tree.topLevelItemCount() == 1
        assert (False, "exec") not in window.scene.node_items[file.id].ports
        assert not window.grab().isNull()
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        qt_app.processEvents()

import copy
import json
from pathlib import Path
import threading

import pytest
from PIL import Image

from asset_factory.graph import Graph, demo_graph
from asset_factory.engine import Executor, validate
from asset_factory.providers import APIConfig, Cancelled, png_bytes


def test_typed_connections_and_single_input():
    g = Graph()
    text = g.add("text_input")
    image = g.add("image_input")
    target = g.add("image_generate")
    with pytest.raises(ValueError, match="类型不匹配"):
        g.connect(text.id, "text", target.id, "images")
    g.connect(image.id, "images", target.id, "images")
    other = g.add("image_input")
    with pytest.raises(ValueError, match="已有连接"):
        g.connect(other.id, "images", target.id, "images")
    assert len(g.edges) == 1


def test_cycle_is_rejected_atomically():
    g = Graph()
    a, b = g.add("prompt_ai"), g.add("prompt_ai")
    g.connect(a.id, "text", b.id, "text")
    with pytest.raises(ValueError, match="循环"):
        g.connect(b.id, "text", a.id, "text")
    assert len(g.edges) == 1
    assert g.order() == ["begin", a.id, b.id, "end"]
    source = g.add("text_input")
    g.connect(source.id, "text", a.id, "text")
    original = list(g.edges)
    with pytest.raises(ValueError, match="循环"):
        g.connect(b.id, "text", a.id, "text", replace=True)
    assert g.edges == original


def test_model_bridge_orders_only_required_ancestors():
    g = demo_graph()
    unrelated = g.add("prompt_ai")
    bridge = next(n for n in g.nodes.values() if n.kind == "model_input")
    order = g.order([bridge.id])
    assert unrelated.id not in order
    assert len(order) == 6
    assert order.index(bridge.params["source_node"]) < order.index(bridge.id)
    g.remove(bridge.params["source_node"])
    assert bridge.params["source_node"] == ""


def test_project_relative_paths_and_independent_defaults(tmp_path):
    image = tmp_path / "reference.png"
    Image.new("RGB", (32, 32)).save(image)
    g = Graph("测试")
    a = g.add("image_input", files=[str(image)])
    b = g.add("image_input")
    assert b.params["files"] == []
    path = tmp_path / "scene.1011"
    g.save(path)
    saved = next(n for n in json.loads(path.read_text())["nodes"] if n["id"] == a.id)
    assert saved["params"]["files"] == ["reference.png"]
    loaded = Graph.load(path)
    assert loaded.to_dict() == g.to_dict()
    # Serializing doesn't mutate the live node's absolute paths.
    assert a.params["files"] == [str(image)]


def test_legacy_project_loads_both_old_stages_as_one_network():
    path = Path(__file__).parent / "fixtures" / "linen_surface.1011"
    legacy = json.loads(path.read_text(encoding="utf-8"))
    graph = Graph.load(path)
    assert graph.category == "deformable"
    assert [node.id for node in graph.nodes.values() if node.kind not in ("begin", "end")] == [node["id"] for node in legacy["nodes"]]
    assert {node.kind for node in graph.nodes.values()} >= {"begin", "end"}
    assert graph.to_dict()["edges"] == legacy["edges"]
    text = next(node for node in graph.nodes.values() if node.kind == "text_input")
    bridge = next(node for node in graph.nodes.values() if node.kind == "model_input")
    assert bridge.y > text.y
    assert Graph.from_dict(graph.to_dict()).to_dict() == graph.to_dict()


@pytest.mark.parametrize("suffix", ["png", "jpg", "webp", "bmp", "tiff", "gif"])
def test_mixed_image_formats_normalize_to_png(tmp_path, suffix):
    path = tmp_path / ("image." + suffix)
    Image.new("RGB", (40, 32), "#ad7855").save(path)
    assert png_bytes(path).startswith(b"\x89PNG\r\n\x1a\n")


def test_missing_key_prevents_any_execution(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "TRIPO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    statuses = []
    exe = Executor(demo_graph(), APIConfig(), tmp_path, demo=False, status=lambda *a: statuses.append(a))
    with pytest.raises(ValueError, match="缺少 OpenAI"):
        exe.run()
    assert statuses == []
    assert list(tmp_path.iterdir()) == []


def test_empty_reference_fails_before_upstream_api_runs(tmp_path):
    g = demo_graph()
    model = next(n for n in g.nodes.values() if n.kind == "model_generate")
    model.params.update(mode="multi")
    # Upstream image generator defaults to a single output, insufficient for Tripo multi-view.
    with pytest.raises(ValueError, match="2–4"):
        Executor(g, APIConfig(), tmp_path).run()
    assert list(tmp_path.iterdir()) == []


def test_demo_pipeline_exports_complete_geometry_and_metadata(tmp_path):
    g = demo_graph()
    image_gen = next(n for n in g.nodes.values() if n.kind == "image_generate")
    image_gen.params["count"] = 2
    physics = next(n for n in g.nodes.values() if n.kind == "surface_physics")
    physics.params["scale"] = .5
    statuses = []
    results, directory = Executor(g, APIConfig(), tmp_path, status=lambda *a: statuses.append(a)).run()
    assert len(results) == 9
    assert len(results[image_gen.id]["images"]) == 2
    assert all(Path(p).is_file() for p in results[image_gen.id]["images"])
    export = next(r["package"] for r in results.values() if "package" in r)
    package = Path(export)
    manifest = json.loads((package / "asset.json").read_text())
    assert manifest["category"] == "deformable_surface"
    assert manifest["simulation_ready"] is False
    assert manifest["physics"]["scale"] == .5
    assert (package / "source.obj").is_file()
    usd = (package / "asset.usda").read_text()
    assert 'metersPerUnit = 1' in usd
    assert 'faceVertexIndices' in usd
    assert len([s for s in statuses if s[1] == "done"]) == 9
    assert (Path(directory)/"pipeline.json").is_file()


def test_cancellation_never_reports_success(tmp_path):
    g = demo_graph()
    stop = threading.Event()
    stop.set()
    statuses = []
    with pytest.raises(Cancelled):
        Executor(g, APIConfig(), tmp_path, cancelled=stop, status=lambda *a: statuses.append(a)).run()
    assert not any(s[1] == "done" for s in statuses)


def test_invalid_physics_blocks_run(tmp_path):
    g = demo_graph()
    physics = next(n for n in g.nodes.values() if n.kind == "surface_physics")
    physics.params["poisson_ratio"] = .5
    with pytest.raises(ValueError, match="物理参数"):
        Executor(g, APIConfig(), tmp_path).run()
    assert not list(tmp_path.iterdir())

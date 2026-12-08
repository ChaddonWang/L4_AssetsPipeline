import json
from pathlib import Path

import pytest

from asset_factory.engine import Executor
from asset_factory.foreach import asset_items, execution_plan
from asset_factory.graph import Graph
from asset_factory.normalization_pipeline import normalization_pipeline

WEBSITE_ROOT = "omniverse://nucleus.example/cloth/"
from asset_factory.providers import APIConfig, Cancelled


OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


def configured_pipeline(tmp_path, *, count=0):
    graph = normalization_pipeline()
    loop = next(node for node in graph.nodes.values() if node.kind == "foreach")
    loop.params["count"] = count
    source = tmp_path / "source"
    source.mkdir()
    for name in ("b", "a"):
        directory = source / name
        directory.mkdir()
        (directory / "mesh.obj").write_text(OBJ)
    switch = next(edge.source for edge in graph.edges if edge.target == loop.id and edge.input == "array")
    graph.nodes[switch].params["source"] = 0
    local = next(edge.source for edge in graph.edges if edge.target == switch and edge.input == "file_path")
    graph.nodes[local].params["file_path"] = str(source)
    graph.nodes[next(edge.source for edge in graph.edges if edge.input == "file_path" and edge.target != switch)].params["file_path"] = str(source / "a" / "mesh.obj")
    return graph, source


@pytest.mark.parametrize("count, expected", [(0, ["a", "b"]), (1, ["a"]), (5, ["a", "b"])])
def test_template_batch_count_limits_the_work_items(tmp_path, monkeypatch, count, expected):
    graph, source = configured_pipeline(tmp_path, count=count)
    graph_path = tmp_path / "project.1011"
    graph.save(graph_path)
    graph = Graph.load(graph_path)
    loop = next(node.id for node in graph.nodes.values() if node.kind == "foreach")
    manager = next(node.id for node in graph.nodes.values() if node.kind == "foreach_manager")
    _, bodies = execution_plan(graph, [manager])
    normalize, importer = bodies[loop]
    statuses, calls = [], []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False,
                        status=lambda nid, state, result: statuses.append((nid, state, result)))

    def prompt(params, request, images):
        calls.append(json.loads(request)["inventory"])
        return json.dumps({"status": "ready", "asset_id": "same_name", "source_model": "mesh.obj", "message": ""})

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    results, output = executor.run([manager])
    items = results[manager]["work_items"]
    elements = [source / name for name in expected]
    assert [item["element"] for item in items] == list(map(str, elements))
    assert [item["index"] for item in items] == list(range(len(elements)))
    assert len(calls) == len(elements)
    for index, item in enumerate(items):
        assert item["state"] == "done"
        assert item["nodes"][normalize]["inputs"] == {"target_file_path": str(elements[index])}
        assert item["nodes"][normalize]["parameters"]["preset"] == "deformablecloth"
        assert item["nodes"][importer]["result"]["model"]["polygon_count"] == 1
        directory = Path(output) / loop / f"item_{index:04d}"
        assert directory == Path(item["directory"])
        assert json.loads((directory / "work_item.json").read_text()) == item
        assert (directory / normalize / "same_name/3d_raw/same_name_raw.usdc").read_bytes()[:8] == b"PXR-USDC"
    assert all((src / "mesh.obj").read_text() == OBJ for src in (source / "a", source / "b"))
    assert [nid for nid, state, _ in statuses if state == "running" and nid in (normalize, importer, manager)] == (
        [normalize, importer] * len(items) + [manager])
    first_snapshot = next(result for nid, _, result in statuses if nid == loop and result)
    assert all(item["state"] == "idle" for item in first_snapshot["work_items"])
    assert importer not in results


def test_single_lane_runs_independently_above_the_batch(tmp_path, monkeypatch):
    graph, source = configured_pipeline(tmp_path)
    normalizer, batch_normalizer = (node for node in graph.nodes.values() if node.kind == "asset_normalize")
    loop = next(node for node in graph.nodes.values() if node.kind == "foreach")
    importer = next(edge.target for edge in graph.edges if edge.source == normalizer.id)
    assert normalizer.y < loop.y == batch_normalizer.y
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False)

    def prompt(params, request, images):
        inventory = json.loads(request)["inventory"]
        assert inventory["source_root"] == str(source / "a")
        assert inventory["selected_file"] == "mesh.obj"
        return json.dumps({"status": "ready", "asset_id": "single", "source_model": "mesh.obj", "message": ""})

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    results, directory = executor.run([importer])
    assert results[importer]["model"]["polygon_count"] == 1
    assert loop.id not in results and batch_normalizer.id not in results
    assert (Path(directory) / normalizer.id / "single/3d_raw/single_raw.usdc").is_file()


def test_previous_single_mode_template_loads_as_two_lanes():
    graph = normalization_pipeline()
    loop = next(node for node in graph.nodes.values() if node.kind == "foreach")
    manager = next(node for node in graph.nodes.values() if node.kind == "foreach_manager")
    single, batch = (node for node in graph.nodes.values() if node.kind == "asset_normalize")
    source = next(edge.source for edge in graph.edges if edge.target == single.id)
    importer = next(edge.target for edge in graph.edges if edge.source == single.id)
    graph.remove(single.id)
    graph.remove(importer)
    batch.params["model"] = "custom-model"
    data = graph.to_dict()
    next(node for node in data["nodes"] if node["id"] == loop.id)["params"] = {"mode": "single"}
    data["edges"].extend([
        {"source": source, "output": "asset_source", "target": loop.id, "input": "single"},
        {"source": loop.id, "output": "completed", "target": manager.id, "input": "exec"},
    ])
    updated = Graph.from_dict(data)
    direct = next(node for node in updated.nodes.values() if node.kind == "asset_normalize" and node.id != batch.id)
    target = next(edge.target for edge in updated.edges if edge.source == direct.id)
    assert updated.nodes[loop.id].params == {"count": 0}
    assert direct.params["model"] == "custom-model" and direct.y < updated.nodes[loop.id].y
    assert execution_plan(updated, [target])[1] == {}
    assert updated.to_dict() == Graph.from_dict(updated.to_dict()).to_dict()


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_or_cancelled_items_are_inspectable(tmp_path, monkeypatch, cancel):
    graph, _ = configured_pipeline(tmp_path)
    loop = next(node.id for node in graph.nodes.values() if node.kind == "foreach")
    manager = next(node.id for node in graph.nodes.values() if node.kind == "foreach_manager")
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False)
    calls = []

    def prompt(params, request, images):
        calls.append(request)
        if len(calls) == 1:
            if cancel:
                executor.cancelled.set()
                executor.providers.check()
            return json.dumps({"status": "error", "asset_id": "", "source_model": "", "message": "ambiguous"})
        return json.dumps({"status": "ready", "asset_id": "second", "source_model": "mesh.obj", "message": ""})

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    with pytest.raises(Cancelled if cancel else ValueError, match="已停止" if cancel else "1 项失败"):
        executor.run([manager])
    output = executor.run_dir
    result = json.loads((output / loop / "result.json").read_text())
    assert [item["state"] for item in result["work_items"]] == (["cancelled", "idle"] if cancel else ["error", "done"])
    assert (output / manager / "result.json").exists() is not cancel
    assert len(calls) == (1 if cancel else 2)


def test_remote_directory_uses_direct_assets_and_escapes_names():
    entries = [{"name": name, "directory": directory} for name, directory in [
        ("z.OBJ", False), ("Skirt 26", True), ("textures", True), (".thumbs", True), ("image.png", False)]]
    location = {"uri": WEBSITE_ROOT.rstrip("/"), "directory": True, "entries": entries}
    assert asset_items({"omni_path": location}) == [
        WEBSITE_ROOT + "Skirt%2026", WEBSITE_ROOT + "z.OBJ"]
    assert asset_items({"omni_path": {**location, "entries": []}}) == []


def test_completed_branch_cannot_feed_its_own_loop_body():
    graph = Graph()
    loop = graph.add("foreach")
    after = graph.add("prompt_ai")
    body = graph.add("prompt_ai")
    graph.connect(loop.id, "completed", after.id, "exec")
    graph.connect(loop.id, "exec", body.id, "exec")
    graph.connect(after.id, "text", body.id, "text")
    with pytest.raises(ValueError, match="依赖循环结束后"):
        execution_plan(graph)

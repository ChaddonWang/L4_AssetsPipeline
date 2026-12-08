import copy

import pytest

from asset_factory.engine import Executor
from asset_factory.graph import Graph, SPECS
from asset_factory.providers import APIConfig
from asset_factory.ui.main_window import MainWindow


def boundaries(graph):
    return {kind: [n for n in graph.nodes.values() if n.kind == kind]
            for kind in ("begin", "end")}


def test_default_boundaries_are_unique_protected_and_directional(tmp_path):
    graph = Graph()
    assert {kind: len(nodes) for kind, nodes in boundaries(graph).items()} == {"begin": 1, "end": 1}
    assert SPECS["begin"].input_ports == {}
    assert SPECS["begin"].output_ports == {"exec": "exec"}
    assert SPECS["end"].input_ports == {"exec": "exec"}
    assert SPECS["end"].output_ports == {}
    graph.connect("begin", "exec", "end", "exec")
    before = graph.to_dict()
    for kind in ("begin", "end"):
        assert graph.remove(kind) is False
        with pytest.raises(ValueError, match="不能重复"):
            graph.add(kind)
    assert graph.to_dict() == before
    events = []
    results, _ = Executor(graph, APIConfig(), tmp_path, status=lambda nid, state, _: events.append((nid, state))).run()
    assert results == {"begin": {}, "end": {}}
    assert events == [("begin", "running"), ("begin", "done"), ("end", "running"), ("end", "done")]


def test_old_projects_get_missing_boundaries_without_changing_existing_network(tmp_path):
    graph = Graph()
    source = graph.add("text_input", 0, 40, text="cloth")
    target = graph.add("prompt_ai", 350, 40)
    graph.connect(source.id, "text", target.id, "text")
    legacy = graph.to_dict()
    legacy["nodes"] = [n for n in legacy["nodes"] if n["kind"] not in ("begin", "end")]
    loaded = Graph.from_dict(legacy)
    assert {kind: len(nodes) for kind, nodes in boundaries(loaded).items()} == {"begin": 1, "end": 1}
    assert loaded.edges == graph.edges
    assert loaded.nodes[source.id].params == source.params
    assert loaded.nodes["begin"].x < source.x < target.x < loaded.nodes["end"].x
    path = tmp_path / "upgraded.1011"
    loaded.save(path)
    assert Graph.load(path).to_dict() == loaded.to_dict()
    missing_end = loaded.to_dict()
    missing_end["nodes"] = [n for n in missing_end["nodes"] if n["kind"] != "end"]
    assert len(boundaries(Graph.from_dict(missing_end))["end"]) == 1
    duplicated = copy.deepcopy(loaded.to_dict())
    duplicated["nodes"].append({**duplicated["nodes"][-2], "id": "extra_begin", "kind": "begin"})
    with pytest.raises(ValueError, match="只能有一个 Begin"):
        Graph.from_dict(duplicated)


def test_full_run_end_target_and_partial_run_keep_boundary_meaning(tmp_path):
    graph = Graph()
    last = graph.add("prompt_ai", prompt="last")
    first = graph.add("prompt_ai", prompt="first")
    unrelated = graph.add("text_input", text="unrelated")
    graph.connect("begin", "exec", first.id, "exec")
    graph.connect(first.id, "exec", last.id, "exec")
    graph.connect(last.id, "exec", "end", "exec")
    order = graph.order()
    assert order[0] == "begin" and order[-1] == "end"
    assert order.index(first.id) < order.index(last.id)
    assert graph.order([last.id]) == ["begin", first.id, last.id]
    assert graph.order(["begin"]) == ["begin"]
    assert graph.order(["end"]) == order
    assert graph.order([]) == []
    with pytest.raises(ValueError, match="目标节点不存在"):
        graph.order(["end", "missing"])
    results, _ = Executor(graph, APIConfig(), tmp_path).run(["end"])
    assert list(results) == order and unrelated.id in results
    assert graph.inputs(last.id, results) == {}


def test_failure_does_not_execute_end(tmp_path, monkeypatch):
    graph = Graph()
    broken = graph.add("text_input")
    graph.connect("begin", "exec", "end", "exec")
    native = Executor._execute_node

    def execute(self, node, *args):
        if node.id == broken.id:
            raise ValueError("fixture failure")
        return native(self, node, *args)

    monkeypatch.setattr(Executor, "_execute_node", execute)
    events = []
    with pytest.raises(ValueError, match="fixture failure"):
        Executor(graph, APIConfig(), tmp_path, status=lambda nid, state, _: events.append((nid, state))).run()
    assert ("begin", "done") in events
    assert (broken.id, "error") in events
    assert not any(nid == "end" for nid, _ in events)


def test_ui_delete_duplicate_undo_and_reload_preserve_required_pair(qt_app):
    window = MainWindow(restoring=True)
    graph = Graph()
    source = graph.add("text_input", text="cloth")
    window.reset_project(graph)
    try:
        assert set(window.scene.node_items["begin"].ports) == {(True, "exec")}
        assert set(window.scene.node_items["end"].ports) == {(False, "exec")}
        for item in window.scene.node_items.values():
            item.setSelected(True)
        window.duplicate()
        assert len(window.graph.nodes) == 4
        assert all(len(nodes) == 1 for nodes in boundaries(window.graph).values())
        window.undo()
        assert len(window.graph.nodes) == 3
        window.redo()
        for item in window.scene.node_items.values():
            item.setSelected(True)
        window.delete_selected()
        assert {n.kind for n in window.graph.nodes.values()} == {"begin", "end"}
        assert source.id not in window.graph.nodes
        assert set(window.scene.node_items) == {"begin", "end"}
        window.undo()
        assert len(window.graph.nodes) == 4
        assert all(len(nodes) == 1 for nodes in boundaries(window.graph).values())
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        qt_app.processEvents()

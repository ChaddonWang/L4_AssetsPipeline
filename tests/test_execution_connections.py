import copy

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from asset_factory.engine import Executor, validate
from asset_factory.graph import Graph, SPECS
from asset_factory.providers import APIConfig
from asset_factory.ui.graph_view import GraphScene, NodeItem, PORT_COLORS
from asset_factory.ui.main_window import MainWindow


def test_only_processing_node_types_expose_execution_ports(qt_app):
    pure_kinds = {"image_input", "text_input", "model_input", "omniPath", "mesh_import", "omniLibPreview", "mesh_preview"}
    assert all(not SPECS[kind].executable for kind in pure_kinds)
    assert all(SPECS[kind].executable for kind in ("prompt_ai", "image_generate", "model_generate", "remesh", "reduce", "tetmesh", "coacd", "polyhole", "surface_physics", "export_asset"))
    scene = GraphScene()
    for kind, spec in SPECS.items():
        graph = Graph()
        node = graph.nodes[kind] if kind in ("begin", "end") else graph.add(kind)
        item = NodeItem(node)
        scene.addItem(item)
        inspector_settings = {"api_profile", "outputs", "offline_outputs", "datatype", "variable", "recovery_points"}
        expected = spec.defaults.keys() - inspector_settings
        if kind == "tripo":
            from asset_factory.ui.tripo_fields import FIELDS
            expected.update("native." + key for key in FIELDS)
        assert item.parameters.fields.keys() == expected
        assert "exec" not in spec.inputs and "exec" not in spec.outputs
        if not spec.executable:
            assert "exec" not in spec.input_ports and "exec" not in spec.output_ports
            assert (False, "exec") not in item.ports and (True, "exec") not in item.ports
        else:
            assert spec.executable
            assert ("exec" in spec.input_ports) == spec.execution_input
            assert ("exec" in spec.output_ports) == spec.execution_output
            for output, present in [(False, spec.execution_input), (True, spec.execution_output)]:
                assert ((output, "exec") in item.ports) == present
                if present:
                    assert item.ports[(output, "exec")].datatype == "exec"
            for output in (False, True):
                ports = [port for (is_output, _), port in item.ports.items() if is_output == output]
                execution = [port.y() for port in ports if port.datatype == "exec"]
                if execution:
                    assert all(port.y() > max(execution) + 20 for port in ports if port.datatype != "exec")
    scene.clear()


def test_execution_gate_forwards_independent_lane_before_both_are_done(tmp_path, monkeypatch, qt_app):
    import threading

    graph = Graph()
    a = graph.add("prompt_ai", prompt="lane A")
    b = graph.add("prompt_ai", prompt="lane B")
    gate = graph.add("exec_gate")
    a_consumer = graph.add("prompt_ai", prompt="A independently")
    joined = graph.add("prompt_ai", prompt="Both finished")
    graph.connect("begin", "exec", a.id, "exec")
    graph.connect("begin", "exec", b.id, "exec")
    graph.connect(a.id, "exec", gate.id, "exec_a")
    graph.connect(b.id, "exec", gate.id, "exec_b")
    graph.connect(gate.id, "exec_a", a_consumer.id, "exec")
    graph.connect(gate.id, "exec", joined.id, "exec")
    graph.connect(joined.id, "exec", "end", "exec")
    graph = Graph.from_dict(graph.to_dict())
    ports = NodeItem(graph.nodes[gate.id]).ports
    assert ports[(True, "exec")].label == "两路完成"
    assert ports[(True, "exec_a")].label == "A 独立"
    assert b.id not in graph.order([a_consumer.id])

    a_advanced = threading.Event()
    b_finished = threading.Event()
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False)

    def prompt(_params, text, _images):
        if text == "A independently":
            assert not b_finished.is_set()
            a_advanced.set()
        elif text == "lane B":
            assert a_advanced.wait(5), "Gate 等了 B，阻塞了 A 的独立出口"
            b_finished.set()
        elif text == "Both finished":
            assert a_advanced.is_set() and b_finished.is_set()
        return text

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    results, _ = executor.run()
    assert {"end", gate.id, a_consumer.id, joined.id} <= results.keys()


def test_gate_blocks_both_output_when_switch_skips_one_lane(tmp_path):
    graph = Graph()
    switch = graph.add("exec_switch", condition=False)
    gate = graph.add("exec_gate")
    a = graph.add("prompt_ai", prompt="A independently")
    joined = graph.add("prompt_ai", prompt="Both finished")
    graph.connect("begin", "exec", switch.id, "exec")
    graph.connect("begin", "exec", gate.id, "exec_a")
    graph.connect(switch.id, "exec_true", gate.id, "exec_b")
    graph.connect(gate.id, "exec_a", a.id, "exec")
    graph.connect(gate.id, "exec", joined.id, "exec")
    results, _ = Executor(graph, APIConfig(), tmp_path / "runs", demo=True).run()
    assert a.id in results and "end" in results
    assert gate.id not in results and joined.id not in results


def test_execution_edges_control_actual_run_order_without_input_payload(tmp_path):
    graph = Graph()
    last = graph.add("prompt_ai", prompt="last")
    first = graph.add("prompt_ai", prompt="first")
    middle = graph.add("prompt_ai", prompt="middle")
    unrelated = graph.add("prompt_ai", prompt="unrelated")
    graph.connect(first.id, "exec", middle.id, "exec")
    graph.connect(middle.id, "exec", last.id, "exec")
    events = []
    results, _ = Executor(graph, APIConfig(), tmp_path, status=lambda nid, state, result: events.append((nid, state))).run([last.id])
    assert [nid for nid, state in events if state == "running"] == ["begin", first.id, middle.id, last.id]
    assert unrelated.id not in results
    assert graph.inputs(last.id, results) == {}
    assert results[last.id]["text"] == "last"
    assert set(results[last.id]) == {"text", "billing"}


def test_data_and_execution_edges_can_share_nodes_and_roundtrip(tmp_path):
    graph = Graph()
    source = graph.add("prompt_ai", prompt="linen")
    target = graph.add("prompt_ai")
    graph.connect(source.id, "text", target.id, "text")
    graph.connect(source.id, "exec", target.id, "exec")
    path = tmp_path / "execution.1011"
    graph.save(path)
    loaded = Graph.load(path)
    assert loaded.to_dict() == graph.to_dict()
    assert [edge.is_execution for edge in loaded.edges] == [False, True]
    assert loaded.inputs(target.id, {source.id: {"text": "linen"}}) == {"text": "linen"}
    legacy = copy.deepcopy(graph.to_dict())
    legacy["edges"] = [edge for edge in legacy["edges"] if edge["output"] != "exec"]
    assert Graph.from_dict(legacy).order() == graph.order()


def test_exec_and_data_pins_cannot_be_mixed_and_combined_cycles_are_rejected():
    graph = Graph()
    a, b, c = graph.add("prompt_ai"), graph.add("prompt_ai"), graph.add("prompt_ai")
    for output, input in [("exec", "text"), ("text", "exec")]:
        with pytest.raises(ValueError, match="类型不匹配"):
            graph.connect(a.id, output, b.id, input)
    graph.connect(a.id, "text", b.id, "text")
    graph.connect(b.id, "exec", c.id, "exec")
    before = list(graph.edges)
    with pytest.raises(ValueError, match="循环"):
        graph.connect(c.id, "exec", a.id, "exec")
    assert graph.edges == before


def test_execution_exit_can_fork_and_execution_entry_can_join():
    graph = Graph()
    a, b, c = [graph.add("prompt_ai") for _ in range(3)]
    graph.connect(a.id, "exec", c.id, "exec")
    graph.connect(a.id, "exec", c.id, "exec")  # Idempotent duplicate.
    graph.connect(a.id, "exec", b.id, "exec")
    graph.connect(b.id, "exec", c.id, "exec")
    assert len(graph.edges) == 3
    restored = Graph.from_dict(graph.to_dict())
    assert restored.edges == graph.edges
    assert restored.order([c.id]) == ["begin", a.id, b.id, c.id]


def test_execution_line_does_not_satisfy_missing_data_input():
    graph = Graph()
    source = graph.add("prompt_ai", prompt="linen")
    target = graph.add("reduce")
    graph.connect(source.id, "exec", target.id, "exec")
    with pytest.raises(ValueError, match="缺少 model"):
        validate(graph, graph.order(), APIConfig(), True)


def test_execution_wire_is_white_and_thicker_than_data_wire(qt_app):
    graph = Graph()
    a, b = graph.add("prompt_ai", 0, 0), graph.add("prompt_ai", 350, 0)
    graph.connect(a.id, "text", b.id, "text")
    graph.connect(a.id, "exec", b.id, "exec")
    scene = GraphScene()
    scene.load(graph)
    data, execution = scene.edge_items
    assert execution.pen().color().name() == PORT_COLORS["exec"]
    assert execution.pen().widthF() >= data.pen().widthF() * 2
    execution.setSelected(True)
    execution.refresh()
    assert execution.pen().color().name() == PORT_COLORS["exec"]


def test_mouse_execution_connection_undo_copy_and_delete(qt_app):
    window = MainWindow()
    graph = Graph()
    a, b = graph.add("prompt_ai", 0, 0), graph.add("prompt_ai", 350, 0)
    graph.connect(a.id, "text", b.id, "text")
    window.reset_project(graph)
    window.show()
    qt_app.processEvents()
    window.view.fit_nodes()
    start = window.view.mapFromScene(window.scene.node_items[a.id].ports[(True, "exec")].scenePos())
    end = window.view.mapFromScene(window.scene.node_items[b.id].ports[(False, "exec")].scenePos())
    QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(window.view.viewport(), end, 20)
    QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    qt_app.processEvents()
    assert len(window.graph.edges) == 2
    assert window.graph.edges[-1].is_execution
    window.undo()
    assert len(window.graph.edges) == 1
    window.redo()
    assert len(window.graph.edges) == 2
    for item in window.scene.node_items.values():
        item.setSelected(True)
    window.duplicate()
    assert len(window.graph.nodes) == 6
    assert sum(edge.is_execution for edge in window.graph.edges) == 2
    window.scene.clearSelection()
    execution = next(edge for edge in window.scene.edge_items if edge.edge.is_execution)
    execution.setSelected(True)
    window.delete_selected()
    assert sum(edge.is_execution for edge in window.graph.edges) == 1
    assert sum(not edge.is_execution for edge in window.graph.edges) == 2
    window.dirty = False
    window.close()
    window.deleteLater()
    qt_app.processEvents()


@pytest.mark.parametrize("kind", ["image_input", "text_input", "model_input", "omniPath", "mesh_import"])
def test_data_only_nodes_reject_execution_connections(kind):
    graph = Graph()
    pure, processing = graph.add(kind), graph.add("prompt_ai")
    with pytest.raises(ValueError, match="端口不存在"):
        graph.connect(pure.id, "exec", processing.id, "exec")
    with pytest.raises(ValueError, match="端口不存在"):
        graph.connect(processing.id, "exec", pure.id, "exec")
    assert graph.edges == []


def test_old_pure_execution_pins_are_removed_and_processing_order_is_preserved(qt_app):
    graph = Graph()
    first = graph.add("prompt_ai", prompt="first")
    source1, source2 = graph.add("text_input"), graph.add("text_input")
    last = graph.add("prompt_ai")
    graph.connect(source1.id, "text", last.id, "text")
    snapshot = graph.to_dict()
    snapshot["edges"] += [
        {"source": first.id, "output": "exec", "target": source1.id, "input": "exec"},
        {"source": source1.id, "output": "exec", "target": source2.id, "input": "exec"},
        {"source": source2.id, "output": "exec", "target": last.id, "input": "exec"},
    ]
    migrated = Graph.from_dict(snapshot)
    assert len(migrated.edges) == 2
    execution = next(edge for edge in migrated.edges if edge.is_execution)
    assert (execution.source, execution.target) == (first.id, last.id)
    assert migrated.edges[0] == graph.edges[0]
    order = migrated.order([last.id])
    assert order.index(first.id) < order.index(last.id)
    assert source2.id not in order
    scene = GraphScene()
    scene.load(migrated)
    assert len(scene.edge_items) == 2


def test_old_data_source_execution_line_is_dropped_but_data_still_prepares(tmp_path):
    graph = Graph()
    pure = graph.add("text_input", text="linen")
    processing = graph.add("prompt_ai")
    graph.connect(pure.id, "text", processing.id, "text")
    snapshot = graph.to_dict()
    snapshot["edges"].append({"source": pure.id, "output": "exec", "target": processing.id, "input": "exec"})
    migrated = Graph.from_dict(snapshot)
    assert migrated.edges == graph.edges
    results, _ = Executor(migrated, APIConfig(), tmp_path).run([processing.id])
    assert results[pure.id] == {"text": "linen"}
    assert results[processing.id]["text"] == "linen"


def test_legacy_pure_execution_cycle_is_rejected_before_migration():
    graph = Graph()
    a, b = graph.add("text_input"), graph.add("text_input")
    snapshot = graph.to_dict()
    snapshot["edges"] = [
        {"source": a.id, "output": "exec", "target": b.id, "input": "exec"},
        {"source": b.id, "output": "exec", "target": a.id, "input": "exec"},
    ]
    with pytest.raises(ValueError, match="循环"):
        Graph.from_dict(snapshot)


def test_same_data_type_keeps_its_color_when_selected_or_inactive(qt_app):
    graph = Graph()
    text = graph.add("text_input")
    switch = graph.add("switch", datatype="text", condition=True)
    graph.connect(text.id, "text", switch.id, "true")
    graph.connect(text.id, "text", switch.id, "false")
    scene = GraphScene()
    scene.load(graph)
    selected, inactive = scene.edge_items
    selected.setSelected(True)
    selected.refresh()
    assert selected.pen().color().name() == inactive.pen().color().name() == PORT_COLORS["text"]
    assert selected.pen().widthF() > inactive.pen().widthF()
    assert inactive.pen().style() == Qt.PenStyle.DashLine

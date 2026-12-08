from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from asset_factory.graph import Graph
from asset_factory.ui.graph_view import GraphScene, GroupVariableItem, PORT_COLORS
from asset_factory.ui.main_window import MainWindow


def shared_network():
    graph = Graph()
    source = graph.add("text_input", 0, 0, text="Shared cloth description")
    other = graph.add("text_input", 0, 420, text="Independent description")
    receivers = [graph.add("prompt_ai", 620, 80), graph.add("prompt_ai", 620, 430),
                 graph.add("prompt_ai", 1100, 80)]
    unrelated = graph.add("prompt_ai", 1100, 430)
    graph.set_group("Sources", "#4586aa", [source.id, other.id])
    graph.set_group("Consumers A", "#8864aa", [n.id for n in receivers[:2]])
    graph.set_group("Consumers B", "#568b7f", [receivers[2].id, unrelated.id])
    for receiver in receivers:
        graph.connect(source.id, "text", receiver.id, "text")
    graph.connect(other.id, "text", unrelated.id, "text")
    return graph, source, other, receivers, unrelated


def test_shared_references_focus_one_input_or_all_direct_outputs(qt_app):
    graph, source, other, receivers, unrelated = shared_network()
    scene = GraphScene()
    scene.load(graph)
    a, b, c, independent = scene.edge_items
    outgoing, incoming = a.group_variables
    assert outgoing is b.group_variables[0] is c.group_variables[0]
    assert incoming is b.group_variables[1]
    assert c.group_variables[1] is not incoming
    assert independent.group_variables[0] is not outgoing
    assert len(scene.group_variables) == 5
    assert len(outgoing.edges) == 3 and len(outgoing.peers) == 2
    assert not outgoing.expanded
    port = scene.node_items[source.id].ports[(True, "text")]
    assert port.reference is outgoing and port.rect().width() > port.rect().height()
    assert outgoing.anchor() == port.scenePos()
    # The shared output sits by its source, rather than the group corner.
    assert outgoing.y() < scene.node_items[other.id].y()
    assert all(not link.isVisible() for link in scene.reference_links.values())
    before = graph.to_dict()
    incoming.setSelected(True)
    assert a.link_highlight and not b.link_highlight and not c.link_highlight
    assert outgoing.highlighted and incoming.highlighted
    assert a.target.connection_highlight and not b.target.connection_highlight and not c.target.connection_highlight
    assert [link.target_port for link in scene.reference_links.values() if link.isVisible()] == [a.target]
    assert scene.node_items[receivers[0].id].connection_colors
    assert not scene.node_items[receivers[1].id].connection_colors
    assert not scene.node_items[receivers[2].id].connection_colors
    scene.clearSelection()
    outgoing.setSelected(True)
    for edge in (a, b, c):
        assert edge.link_highlight
        assert all(endpoint.highlighted for endpoint in edge.group_variables)
    assert not independent.link_highlight
    assert sum(link.isVisible() for link in scene.reference_links.values()) == 3
    assert {link.target_port.node.node.id for link in scene.reference_links.values() if link.isVisible()} == {n.id for n in receivers}
    assert all(link.pen().color().name() == PORT_COLORS["text"] for link in scene.reference_links.values())
    assert all(scene.node_items[n.id].connection_colors for n in [source, *receivers])
    assert not scene.node_items[other.id].connection_colors
    assert not scene.node_items[unrelated.id].connection_colors
    assert a.pen().widthF() > independent.pen().widthF()
    assert graph.to_dict() == before
    scene.clearSelection()
    assert all(not link.isVisible() for link in scene.reference_links.values())
    assert all(not item.connection_colors for item in scene.node_items.values())
    # A consumer selection follows only the edge attached to that consumer.
    scene.node_items[receivers[0].id].setSelected(True)
    assert [wire for wire in scene.edge_items if wire.link_highlight] == [a]
    assert [link.target_port for link in scene.reference_links.values() if link.isVisible()] == [a.target]


def test_clicking_shared_input_pins_highlight_to_the_clicked_port(qt_app):
    graph, source, _, receivers, _ = shared_network()
    window = MainWindow(restoring=True)
    try:
        window.reset_project(graph)
        window.show()
        qt_app.processEvents()
        scene, view = window.scene, window.view
        view.fit_nodes()
        first, second, other, _ = scene.edge_items
        shared = first.group_variables[1]
        assert shared is second.group_variables[1]
        before = graph.to_dict()
        for wire in (second, first):
            port = view.mapFromScene(wire.target.scenePos())
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=port)
            assert scene.selectedItems() == [shared]
            assert [item for item in (first, second, other) if item.link_highlight] == [wire]
            assert [link.target_port for link in scene.reference_links.values() if link.isVisible()] == [wire.target]

        view.resetTransform()
        view.centerOn(receivers[1].x + 300, receivers[1].y + 70)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=view.mapFromScene(second.target.scenePos()))
        assert [card.endpoint.node.node.id for card in view.connection_previews()] == [source.id]
        assert graph.to_dict() == before
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_selecting_preview_or_ai_cap_keeps_highlights_local(qt_app):
    from asset_factory.ai_cap import settings
    from asset_factory.ui.graph_view import GraphView

    graph = Graph()
    upstream = graph.add("mesh_inspect", 0, 100)
    tool = graph.add("quad_remesh", 400, 100)
    tool.ai_cap = settings(tool.kind, {"fields": ["target_count"]})
    preview = graph.add("mesh_preview")
    peer = graph.add("reduce", 1100, -80)
    later = graph.add("reduce", 1500, 100)
    graph.connect(upstream.id, "model", tool.id, "model")
    graph.connect(upstream.id, "report", tool.id, "ai_context")
    graph.connect(upstream.id, "model", peer.id, "model")
    graph.connect(tool.id, "model", later.id, "model")
    graph.attach_view(tool.id, preview.id)

    scene = GraphScene()
    scene.load(graph)
    view = GraphView(scene)
    try:
        view.resize(1100, 600)
        view.show()
        view.centerOn(400, 130)
        qt_app.processEvents()
        inputs, context, sibling, downstream, binding = scene.edge_items
        node = scene.node_items[tool.id]
        preview_item = scene.node_items[preview.id]

        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                         pos=view.mapFromScene(preview_item.pos() + QPointF(90, 18)))
        assert preview_item.isSelected()
        assert binding.link_highlight and not downstream.link_highlight
        assert later.id not in {card.endpoint.node.node.id for card in view.connection_previews()}

        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                         pos=view.mapFromScene(node.mapToScene(node.cap_rect.center())))
        assert node.isSelected() and node.cap_focused
        assert inputs.link_highlight and context.link_highlight
        assert not any(edge.link_highlight for edge in (sibling, downstream, binding))

        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                         pos=view.mapFromScene(node.pos() + QPointF(90, 18)))
        assert node.isSelected() and not node.cap_focused
        assert downstream.link_highlight and binding.link_highlight
        assert later.id in {card.endpoint.node.node.id for card in view.connection_previews()}
    finally:
        view.close()
        view.deleteLater()
        qt_app.processEvents()


def test_selected_reference_middle_click_drag_reload_and_shared_delete_undo(qt_app):
    graph, source, _, _, _ = shared_network()
    window = MainWindow(restoring=True)
    window.reset_project(graph)
    window.show()
    qt_app.processEvents()
    window.view.fit_nodes()
    key = ("out", source.id, "text")
    try:
        view, scene = window.view, window.scene
        endpoint = scene.group_variables[key]
        compact = endpoint.boundingRect().size()
        position = view.mapFromScene(endpoint.sceneBoundingRect().center())
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=position)
        before, transform = graph.to_dict(), view.transform()
        node_shape = scene.node_items[source.id].boundingRect()
        QTest.mouseClick(view.viewport(), Qt.MouseButton.MiddleButton, pos=position)
        assert endpoint.expanded and endpoint.boundingRect().size().width() > compact.width()
        assert endpoint.anchor() == endpoint.pos() + QPointF(0, endpoint.H / 2)
        assert scene.node_items[source.id].boundingRect() == node_shape
        assert endpoint.highlighted and view.transform() == transform
        assert sum(link.isVisible() for link in scene.reference_links.values()) == 3
        assert graph.to_dict() == before
        assert len(window.inspector.value_rows) == 4

        # The expanded reference can be placed freely without changing the graph.
        position = view.mapFromScene(endpoint.pos() + QPointF(80, 18))
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=position)
        QTest.mouseMove(view.viewport(), position + QPoint(2, 2))
        QTest.mouseMove(view.viewport(), position + QPoint(55, 35), 20)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=position + QPoint(55, 35))
        assert endpoint.offset is not None
        assert graph.to_dict() == before
        placed = endpoint.pos()
        scene.node_items[source.id].moveBy(45, 25)
        assert endpoint.pos() == placed + QPointF(45, 25)
        window.commit()
        placed = endpoint.pos()
        window.reload_scene()
        endpoint = scene.group_variables[key]
        assert endpoint.expanded and endpoint.pos() == placed
        endpoint.setSelected(True)
        position = view.mapFromScene(endpoint.sceneBoundingRect().center())
        QTest.mouseClick(view.viewport(), Qt.MouseButton.MiddleButton, pos=position)
        assert not endpoint.expanded and endpoint.highlighted
        assert endpoint.anchor() == scene.node_items[source.id].ports[(True, "text")].scenePos()
        assert view.pan is None
        assert all(isinstance(item, GroupVariableItem) for item in scene.group_variables.values())
        window.delete_selected()
        assert all(edge.source != source.id for edge in graph.edges)
        assert key not in scene.group_variables
        window.undo()
        assert len(scene.group_variables[key].edges) == 3
        assert not scene.group_variables[key].expanded
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        qt_app.processEvents()

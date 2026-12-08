from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtTest import QTest

from asset_factory.graph import Graph
from asset_factory.ui.graph_view import GraphScene, GraphView
from asset_factory.ui.offscreen_connections import viewport_exit


def test_crossing_follows_wire_and_respects_endpoint_direction():
    bounds = QRectF(0, 0, 100, 100)
    spanning = [[QPointF(-50, 40), QPointF(150, 60)]]
    assert viewport_exit(spanning, bounds, source=True) == ("left", QPointF(0, 45))
    assert viewport_exit(spanning, bounds, source=False) == ("right", QPointF(100, 55))
    spanning = [[QPointF(25, -20), QPointF(25, 120)]]
    assert viewport_exit(spanning, bounds, source=True) == ("top", QPointF(25, 0))
    assert viewport_exit(spanning, bounds, source=False) == ("bottom", QPointF(25, 100))
    assert viewport_exit([[QPointF(-10, 0), QPointF(-10, 120)]], bounds, source=False) is None


def test_highlighted_offscreen_nodes_show_distinct_previews_and_scopes(qt_app):
    graph = Graph()
    source = graph.add("text_input", 0, 0)
    first = graph.add("prompt_ai", 1120, -140)
    second = graph.add("prompt_ai", 1550, 150)
    downstream = graph.add("prompt_ai", 1900, -140)
    loop = graph.add("foreach", 960, 150)
    loop.name = "逐件服装"
    graph.set_group("输入", "#4586aa", [source.id])
    graph.set_group("材质", "#568b7f", [first.id])
    graph.set_group("版片", "#885f9f", [second.id])
    graph.set_group("输出", "#8864aa", [downstream.id])
    graph.connect(source.id, "text", first.id, "text")
    graph.connect(source.id, "text", second.id, "text")
    graph.connect(first.id, "text", downstream.id, "text")
    graph.connect(loop.id, "exec", second.id, "exec")

    scene = GraphScene()
    scene.load(graph)
    view = GraphView(scene)
    try:
        view.resize(1040, 610)
        view.show()
        view.centerOn(300, 100)
        qt_app.processEvents()
        assert view.connection_previews() == []
        before = graph.to_dict()
        scene.group_variables["out", source.id, "text"].setSelected(True)
        first_card, second_card = view.connection_previews()
        assert first_card.endpoint.node.node is first
        assert second_card.endpoint.node.node is second
        assert not first_card.bounds.intersects(second_card.bounds)
        for card in (first_card, second_card):
            assert card.endpoint.side == "right"
            assert card.endpoint.exit.x() == QRectF(view.viewport().rect()).right()
            assert card.endpoint.ports[0].name == "text"
            assert not card.bounds.intersects(QRectF(view.minimap.geometry()))
        assert [title for title, _ in first_card.endpoint.scopes] == ["组 · 材质"]
        assert [title for title, _ in second_card.endpoint.scopes] == ["组 · 版片", "循环体 · 逐件服装"]
        assert not view.viewport().grab().isNull()

        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=first_card.bounds.center().toPoint())
        assert scene.node_items[first.id].isSelected()
        assert {card.endpoint.node.node.id for card in view.connection_previews()} == {source.id, downstream.id}
        assert graph.to_dict() == before

        scene.clearSelection()
        assert view.connection_previews() == []
        scene.node_items[source.id].setSelected(True)
        view.fit_nodes()
        assert view.connection_previews() == []
        view.resetTransform()
        view.centerOn(300, 100)
        scene.set_frozen_nodes([second.id])
        assert [card.endpoint.node.node.id for card in view.connection_previews()] == [first.id]

        scene.set_frozen_nodes([])
        view.resize(730, 340)
        view.centerOn(360, 150)
        a, b = view.connection_previews()
        assert a.endpoint.side == b.endpoint.side == "right"
        assert not a.bounds.intersects(b.bounds)
    finally:
        view.close()
        view.deleteLater()
        qt_app.processEvents()

from itertools import combinations

from PySide6.QtCore import QPointF

from asset_factory.graph import Graph
from asset_factory.ui.main_window import MainWindow


def test_network_labels_stay_readable_at_overview_zoom(qt_app):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QTransform
    from asset_factory.ui.graph_view import GraphScene, GraphView
    from asset_factory.ui.network_labels import layout_labels

    graph = Graph()
    first = graph.add("ai_validate", 0, 120, api_profile="sol_medium")
    second = graph.add("ai_validate", 400, 120, api_profile="sol_high")
    scene = GraphScene()
    scene.load(graph)
    view = GraphView(scene)
    view.resize(850, 600)
    view.show()
    scene.set_network_view_mode("validation")

    def labels_at(zoom):
        view.setTransform(QTransform.fromScale(zoom, zoom))
        view.centerOn(400, 120)
        bounds = QRectF(view.viewport().rect())
        return list(layout_labels(view.network_labels(bounds), bounds))

    far = [(rect, rows) for label, rect, rows in labels_at(.10) if label.above]
    near = [(rect, rows) for label, rect, rows in labels_at(1.1) if label.above]
    assert len(far) == len(near) == 2
    assert not far[0][0].intersects(far[1][0])
    assert all(rows[-1][0] == "OpenAI · gpt-6.2-sol" for _, rows in far)
    assert {rows[-1][1].pixelSize() for _, rows in far} == {18}
    assert all(rows[-1][1].pixelSize() > 18 for _, rows in near)
    assert len(far[0][1]) == 2 and len(near[0][1]) == 1

    for mode in ("full", "modules"):
        scene.set_network_view_mode(mode)
        labels_at(.10)
        labels = view.network_labels(QRectF(view.viewport().rect()))
        assert any(label.rows == ((first.name, 14),) for label in labels)
        assert all(not label.above for label in labels)
    view.close()


def test_auto_layout_button_preserves_rows_scopes_and_results(qt_app):
    graph = Graph()
    source = graph.add("text_input", 420, 10)
    sim = graph.add("prompt_ai", 110, 5)
    visual = graph.add("prompt_ai", 110, 320)
    loop = graph.add("foreach", 650, 300)
    viewer = graph.add("foreach_manager")
    graph.set_group("Sim", "#4586aa", [sim.id])
    visual_group = graph.set_group("Visual", "#568b7f", [loop.id, visual.id])
    graph.connect(source.id, "text", sim.id, "text")
    graph.connect(source.id, "text", visual.id, "text")
    graph.connect(loop.id, "exec", visual.id, "exec")
    graph.attach_view(loop.id, viewer.id)
    window = MainWindow(restoring=True)
    try:
        window.reset_project(graph)
        window.results, window.states = {sim.id: {"text": "preserved"}}, {sim.id: "done"}
        before = graph.to_dict()
        history = window.history_index
        window.layout_button.click()
        arranged = graph.to_dict()
        assert arranged != before and window.history_index == history + 1
        assert window.semantic(arranged) == window.semantic(before)
        assert arranged["groups"] == before["groups"] and arranged["edges"] == before["edges"]
        assert graph.nodes["begin"].x < source.x < sim.x < graph.nodes["end"].x
        assert loop.x < visual.x and sim.y < visual.y
        assert window.scene.loop_frames[loop.id].members == (loop.id, visual.id)
        assert set(window.scene.group_items[visual_group].members) == {loop.id, visual.id}
        items = window.scene.node_items
        assert items[viewer.id].view_owner is items[loop.id]
        assert viewer.x == loop.x and viewer.y > loop.y + items[loop.id].H
        assert not any(a.sceneBoundingRect().intersects(b.sceneBoundingRect()) for a, b in combinations(items.values(), 2)
                       if a.view_owner is not b and b.view_owner is not a)

        window.layout_button.click()
        assert graph.to_dict() == arranged and window.history_index == history + 1
        window.undo()
        assert window.graph.to_dict() == before
        assert window.results[sim.id]["text"] == "preserved"
        window.redo()
        assert window.graph.to_dict() == arranged
        assert window.scene.node_items[sim.id].pos() == QPointF(sim.x, sim.y)
        assert window.scene.node_items[sim.id].state == "done"
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_network_view_modes_keep_the_graph_editable_and_restore_detail(qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from asset_factory.ai_cap import settings

    graph = Graph()
    analysis = graph.add("ai_recognize", 0, 0, api_profile="", provider="Claude", model="claude-sonnet-test")
    work = graph.add("mesh_inspect", 348, 0)
    review = graph.add("ai_validate", 696, 0)
    guided = graph.add("remesh", 348, 250)
    guided.ai_cap = settings("remesh", {})
    image = graph.add("image_generate", 696, 250, model="gpt-image-1")
    model = graph.add("model_generate", 1044, 250, provider="Tripo", model="v3.1-test")
    graph.connect("begin", "exec", analysis.id, "exec")
    graph.connect("begin", "exec", guided.id, "exec")
    graph.connect(analysis.id, "exec", work.id, "exec")
    graph.connect(work.id, "exec", review.id, "exec")
    graph.connect(work.id, "report", review.id, "report")
    graph.connect(review.id, "exec", "end", "exec")
    group = graph.set_group("版片制作", "#678dbe", [analysis.id, work.id, guided.id])
    window = MainWindow()
    window.reset_project(graph)
    window.resize(1400, 850)
    window.show()
    qt_app.processEvents()
    saved = graph.to_dict()
    history = tuple(window.history)
    combo = window.network_view
    for mode, ids in (("validation", {review.id}), ("analysis", {analysis.id, guided.id, image.id, model.id}),
                      ("functions", {work.id})):
        combo.setCurrentIndex(combo.findData(mode))
        for key, node in window.scene.node_items.items():
            if key in ids:
                assert node.network_presentation == "focus" and node.scale() > 1
            else:
                assert node.network_presentation == "compact" and node.scale() < 1
                assert not node.parameters.fields or not node.parameter_proxy.isVisible()
                assert not node.network_api_models
        if mode == "analysis":
            items = window.scene.node_items
            assert items[analysis.id].network_api_models == ("Claude · claude-sonnet-test",)
            assert items[guided.id].network_api_models == ("OpenAI · gpt-4.1",)
            assert items[guided.id].boundingRect().top() < items[guided.id].cap_rect.top() - 20
            assert items[image.id].network_api_models == ("OpenAI · gpt-image-1",)
            assert items[model.id].network_api_models == ("Tripo · v3.1-test",)
    combo.setCurrentIndex(combo.findData("modules"))
    qt_app.processEvents()
    scene = window.scene
    assert all(not node.isVisible() for node in scene.node_items.values())
    assert all(not item.isVisible() for item in scene.edge_items)
    assert len(scene.module_cards) == 6
    assert len(scene.module_links) == len(graph.edges) - 1
    assert {link.original.source.datatype for link in scene.module_links} == {"exec", "report"}
    card = scene.module_cards[("group", group)]
    assert card.title == "版片制作"
    QTest.mouseDClick(window.view.viewport(), Qt.MouseButton.LeftButton,
                      pos=window.view.mapFromScene(card.sceneBoundingRect().center()))
    qt_app.processEvents()
    assert combo.currentData() == "full"
    assert not scene.module_cards and not scene.module_links
    assert {node.node.id for node in scene.selectedItems()} == {analysis.id, work.id, guided.id}
    assert all(node.scale() == 1 and node.isVisible() for node in scene.node_items.values())
    assert all(not node.network_api_models for node in scene.node_items.values())
    assert graph.to_dict() == saved and tuple(window.history) == history and not window.dirty
    window.close()

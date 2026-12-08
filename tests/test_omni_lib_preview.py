from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent
from PySide6.QtTest import QTest

from asset_factory.graph import Graph
from asset_factory.ui.main_window import MainWindow
from asset_factory.ui.nucleus_preview import NucleusPreviewPage


def test_connected_preview_uses_node_path_without_running_pipeline(qt_app, monkeypatch, tmp_path):
    graph = Graph()
    source = graph.add("omniPath", uri="omniverse://example/Clothes")
    preview = graph.add("omniLibPreview", 340, 0)
    window = MainWindow(restoring=True)
    calls = []
    monkeypatch.setattr(window.preview.nucleus, "show_source", lambda *args: calls.append(args))
    try:
        window.reset_project(graph)
        window.show()
        qt_app.processEvents()
        window.view.fit_nodes()
        window.select_node(preview.id)
        assert calls[-1] == (preview.id, None, None)
        assert window.preview.tabs.currentWidget() is window.preview.nucleus

        window.select_node(source.id)
        a = window.scene.node_items[source.id].ports[(True, "omni_path")]
        b = window.scene.node_items[preview.id].ports[(False, "omni_path")]
        start, end = (window.view.mapFromScene(port.scenePos()) for port in (a, b))
        QTest.mousePress(window.view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(window.view.viewport(), end)
        QTest.mouseRelease(window.view.viewport(), Qt.MouseButton.LeftButton, pos=end)
        assert window.inspector.node.id == preview.id
        assert calls[-1] == (preview.id, source.params["uri"], None)
        assert window.worker is None
        owner, viewer = [window.scene.node_items[node.id] for node in (source, preview)]
        assert viewer.view_owner is owner and viewer.y() > owner.y() + owner.H
        offset = viewer.pos() - owner.pos()
        owner.moveBy(31, 19)
        assert viewer.pos() - owner.pos() == offset
        file = tmp_path / "preview.1011"
        graph.save(file)
        assert Graph.load(file).edges == graph.edges

        graph.edges.clear()
        window.commit()
        assert viewer.view_owner is None
        assert calls[-1] == (preview.id, None, None)
        window.select_node(source.id)
        assert not window.preview.tabs.isTabVisible(window.preview.nucleus_tab)
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_dropping_preview_on_source_attaches_or_rebinds_it(qt_app, monkeypatch):
    graph = Graph()
    first = graph.add("omniPath", 0, 40)
    second = graph.add("omniPath", 390, 40)
    window = MainWindow(restoring=True)
    monkeypatch.setattr(window.preview.nucleus, "show_source", lambda *_: None)
    try:
        window.reset_project(graph)
        window.show()
        qt_app.processEvents()
        window.view.fit_nodes()
        scene, view = window.scene, window.view
        mime = QMimeData()
        mime.setData("application/x-1011-node", b"omniLibPreview")
        start = scene.node_items[first.id].pos() + QPointF(95, 22)
        event = QDropEvent(QPointF(view.mapFromScene(start)), Qt.DropAction.CopyAction, mime,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        view.dropEvent(event)
        assert event.isAccepted()
        owner = scene.node_items[first.id]
        viewer = next(item for item in scene.node_items.values() if item.node.kind == "omniLibPreview")
        assert viewer.view_owner is owner
        assert viewer.x() == owner.x() and viewer.y() > owner.y() + owner.H

        next_owner = scene.node_items[second.id]
        view.fit_nodes()
        qt_app.processEvents()
        origin, end = (view.mapFromScene(item.pos() + QPointF(95, 22)) for item in (viewer, next_owner))
        QTest.mouseMove(view.viewport(), origin)
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=origin)
        QTest.mouseMove(view.viewport(), end, 20)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
        assert viewer.view_owner is next_owner
        assert [(edge.source, edge.target) for edge in graph.edges] == [(second.id, viewer.node.id)]
        offset = viewer.pos() - next_owner.pos()
        next_owner.moveBy(26, 35)
        assert viewer.pos() - next_owner.pos() == offset
        window.commit()
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_switching_nodes_retains_each_preview_until_project_reset(qt_app, monkeypatch):
    graph = Graph()
    source = graph.add("omniPath", uri="omniverse://example/Clothes")
    first = graph.add("omniLibPreview", 340, 0)
    second = graph.add("omniLibPreview", 340, 300)
    for node in (first, second):
        graph.connect(source.id, "omni_path", node.id, "omni_path")
    stopped = []
    monkeypatch.setattr(NucleusPreviewPage, "show_source", lambda *_: None)
    monkeypatch.setattr(NucleusPreviewPage, "stop", lambda page: stopped.append(page))
    window = MainWindow(restoring=True)
    try:
        window.reset_project(graph)
        panel = window.preview.nucleus
        window.select_node(first.id)
        first_page = panel.currentWidget()
        window.select_node(second.id)
        second_page = panel.currentWidget()
        window.select_node(source.id)
        window.select_node(first.id)
        assert panel.currentWidget() is first_page
        assert first_page is not second_page and stopped == []
        window.reset_project(Graph())
        assert panel.count() == 0
        assert set(stopped) == {first_page, second_page}
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()

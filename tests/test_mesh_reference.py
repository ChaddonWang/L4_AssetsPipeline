import threading

import pytest
import trimesh
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QSignalBlocker, Qt
from PySide6.QtGui import QContextMenuEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QMessageBox

from asset_factory.graph import Graph
from asset_factory.ui.mesh_playback import FADE_ANGLE, MIN_FRAME_ANGLE, MeshFrame, MeshPlayback


def test_reference_context_menu_and_manual_camera_sync(qt_app, tmp_path, monkeypatch):
    from asset_factory.ui import graph_view
    from asset_factory.ui.main_window import MainWindow

    mesh = tmp_path / "reference.obj"
    trimesh.creation.box().export(mesh)
    graph = Graph()
    source = graph.add("model_input", 340, 0, source_mode="file", file=str(mesh))
    reference = graph.add("mesh_preview", 340, 130)
    active = graph.add("mesh_preview", 340, 300)
    graph.attach_view(source.id, reference.id)
    graph.attach_view(source.id, active.id)
    w = MainWindow(restoring=True)
    try:
        w.reset_project(graph)
        w.show()
        qt_app.processEvents()
        item = w.scene.node_items[reference.id]
        pos = w.view.mapFromScene(item.mapToScene(QPointF(70, 20)))

        class Menu(QMenu):
            def exec(self, *_):
                action = next(action for action in self.actions() if action.text() == "Reference")
                assert action.isCheckable()
                assert action.isChecked() == (graph.mesh_reference == reference.id)
                action.trigger()

        monkeypatch.setattr(graph_view, "QMenu", Menu)
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, w.view.viewport().mapToGlobal(pos))
        w.view.contextMenuEvent(event)
        preview = w.preview
        assert item.mesh_reference and graph.mesh_reference == reference.id
        assert preview.reference.vertices is not None
        assert preview.mesh.vertices is None and preview.branch.isHidden()
        assert preview.tabs.currentIndex() == preview.mesh_tab
        saved = tmp_path / "compare.ozoo"
        graph.save(saved)
        assert Graph.load(saved).mesh_reference == reference.id
        assert w.semantic(graph.to_dict()) == w.semantic(w.history[0])

        w.select_node(active.id)
        qt_app.processEvents()
        assert preview.mesh.vertices is not None
        assert preview.mesh.comparison_frame is preview.reference.comparison_frame
        pane = preview.reference
        center = pane.rect().center()
        QTest.mousePress(pane, Qt.MouseButton.LeftButton, pos=center)
        QTest.mouseMove(pane, center + QPoint(26, 13))
        QTest.mouseRelease(pane, Qt.MouseButton.LeftButton, pos=center + QPoint(26, 13))
        assert preview.mesh.yaw == pane.yaw != -.62
        assert preview.mesh.pitch == pane.pitch != .40
        wheel = QWheelEvent(QPointF(center), QPointF(pane.mapToGlobal(center)), QPoint(), QPoint(0, 120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase,
                            False)
        qt_app.sendEvent(pane, wheel)
        assert preview.mesh.zoom == pane.zoom == pytest.approx(1.1)
        QTest.mouseDClick(preview.mesh, Qt.MouseButton.LeftButton)
        assert (pane.yaw, pane.pitch, pane.zoom) == (-.62, .40, 1.)
        assert w.scene.node_items[active.id].mesh_preview_color

        w.view.contextMenuEvent(event)
        assert graph.mesh_reference is None
        assert preview.reference.isHidden()
        assert preview.mesh_node_id == active.id
    finally:
        w.dirty = False
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(w, QEvent.Type.DeferredDelete)


def test_run_plays_parallel_geometry_through_join(qt_app, tmp_path, monkeypatch):
    from asset_factory.engine import Executor
    from asset_factory.ui import viewer
    from asset_factory.ui.main_window import MainWindow

    mesh = tmp_path / "reference.obj"
    trimesh.creation.box().export(mesh)
    graph = Graph()
    source = graph.add("model_input", source_mode="file", file=str(mesh))
    reference = graph.add("mesh_preview")
    graph.attach_view(source.id, reference.id)
    graph.mesh_reference = reference.id
    left = graph.add("mesh_extract", 800, -240, keep_all_if_empty=True)
    right = graph.add("mesh_extract", 2900, 240, keep_all_if_empty=True)
    joined = graph.add("mesh_midpoint", 5000, 0)
    graph.connect(source.id, "model", left.id, "model")
    graph.connect(source.id, "model", right.id, "model")
    graph.connect(left.id, "model", joined.id, "model")
    graph.connect(right.id, "model", joined.id, "reference")

    barrier = threading.Barrier(2)
    original = Executor.execute_node

    def execute(self, node, *args):
        if node.id in (left.id, right.id):
            barrier.wait(timeout=5)
        return original(self, node, *args)

    monkeypatch.setattr(Executor, "execute_node", execute)
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: pytest.fail(message))
    tick = [0.]
    monkeypatch.setattr(viewer, "monotonic", lambda: tick[0])
    w = MainWindow(restoring=True)
    try:
        w.reset_project(graph)
        w.output_dir = tmp_path / "output"
        w.show()
        preview = w.preview
        w.view.resetTransform()
        w.view.centerOn(w.scene.node_items[source.id])
        pan = w.view.preview_pan
        with QSignalBlocker(preview.mesh_timer):
            w.run_pipeline()
            assert w.worker.wait(8000)
            qt_app.processEvents()
            assert joined.id in w.results
            assert preview.mesh_timer.isActive()
            assert preview.reference.vertices is not None
            assert not preview.branch.isHidden()
            assert set(w.scene.mesh_preview_nodes) == {left.id, right.id}
            assert preview.mesh.features is not None and preview.branch.features is not None
            target = w.scene.node_items[preview.playback.lanes[1].frame.node_id].sceneBoundingRect().center()
            assert pan.endValue() == target
            pan.setCurrentTime(pan.duration() // 2)
            assert (w.view.mapFromScene(target) - w.view.viewport().rect().center()).manhattanLength() > 5
            pan.setCurrentTime(pan.duration())
            assert (w.view.mapFromScene(target) - w.view.viewport().rect().center()).manhattanLength() < 4
            assert w.view.minimap.progress == 100

            def turn(ticks):
                for _ in range(ticks):
                    tick[0] += .04
                    preview.advance_mesh_playback()

            turn(2)
            assert 0 < preview.mesh.fade < 1
            assert preview.branch.yaw == preview.reference.yaw == preview.mesh.yaw
            assert not preview.tabs.grab().isNull()
            turn(27)
            assert preview.mesh_angle == pytest.approx(104.4)
            assert set(w.scene.mesh_preview_nodes) == {left.id, right.id}
            turn(2)
            assert preview.branch.isHidden()
            assert set(w.scene.mesh_preview_nodes) == {joined.id}
            assert preview.mesh.previous_geometry is not None
            target = w.scene.node_items[joined.id].sceneBoundingRect().center()
            assert pan.endValue() == target
            pan.setCurrentTime(pan.duration())
            assert (w.view.mapFromScene(target) - w.view.viewport().rect().center()).manhattanLength() < 4
            assert w.view.transform().m11() == 1.
            turn(73)
            assert preview.mesh_angle >= 360
            assert not preview.mesh_timer.isActive()
            assert preview.mesh_node_id == joined.id
            w.view.fit_nodes()
            fit_zoom = w.view.transform().m11()
            w.view.follow_mesh_preview([joined.id])
            pan.setCurrentTime(pan.duration())
            assert (w.view.mapFromScene(target) - w.view.viewport().rect().center()).manhattanLength() < 4
            assert w.view.transform().m11() == fit_zoom
    finally:
        w.dirty = False
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(w, QEvent.Type.DeferredDelete)


def test_extra_parallel_outputs_wait_for_one_of_two_lanes():
    graph = Graph()
    nodes = [graph.add("mesh_import") for _ in range(3)]
    playback = MeshPlayback(graph)
    playback.pending.extend(MeshFrame(node.id, node.name, {}, 0., 1.) for node in nodes)
    assert playback.advance(0) == {0, 1}
    assert playback.pending[0].node_id == nodes[2].id
    assert not playback.advance(FADE_ANGLE + MIN_FRAME_ANGLE - 1)
    assert playback.advance(FADE_ANGLE + MIN_FRAME_ANGLE) == {0}
    assert not playback.pending


def test_minimap_draws_run_status_progress_and_preview_dashes(qt_app):
    from asset_factory.ui.graph_view import GraphScene, GraphView

    graph = Graph()
    done = graph.add("mesh_import", 700, 100)
    running = graph.add("mesh_extract", 2100, 100)
    scene = GraphScene()
    scene.load(graph, {done.id: "done", running.id: "running"})
    scene.set_mesh_preview_nodes({running.id: "#e8b979"})
    view = GraphView(scene)
    view.resize(840, 510)
    view.show()
    qt_app.processEvents()
    try:
        minimap = view.minimap
        minimap.set_progress(60)
        transform = minimap.map_transform(minimap.map_rect())
        image = minimap.grab().toImage()

        def color_at(x, y):
            ratio = image.devicePixelRatio()
            return image.pixelColor(round(x * ratio), round(y * ratio))

        def marker(node):
            item = scene.node_items[node.id]
            return transform.map(item.pos() + QPointF(item.W / 2, item.H / 2))

        completed = color_at(marker(done).x(), marker(done).y())
        assert completed.green() > completed.red() + 40
        current = marker(running)
        operating = color_at(current.x(), current.y())
        assert operating.blue() > operating.red() + 100
        neighborhood = (color_at(x, y)
                        for x in range(round(current.x()) - 12, round(current.x()) + 13)
                        for y in range(round(current.y()) - 10, round(current.y()) + 11))
        assert any(color.red() > 170 and color.red() > color.blue() + 60 for color in neighborhood)
        fill = color_at(25, minimap.height() - 15)
        empty = color_at(126, minimap.height() - 15)
        assert fill.green() > empty.green() + 100
    finally:
        view.close()
        view.deleteLater()
        QCoreApplication.sendPostedEvents(view, QEvent.Type.DeferredDelete)


def test_running_glow_and_preview_dashes_stay_visible_across_zoom(qt_app, monkeypatch):
    from asset_factory.ui import graph_view

    monkeypatch.setattr(graph_view, "monotonic", lambda: .45)
    graph = Graph()
    node = graph.add("model_generate", 200, 150)
    scene = graph_view.GraphScene()
    scene.load(graph)
    item = scene.node_items[node.id]
    view = graph_view.GraphView(scene)
    view.resize(850, 620)
    view.show()
    qt_app.processEvents()

    def pixel(image, x, y):
        ratio = image.devicePixelRatio()
        return image.pixelColor(round(x * ratio), round(y * ratio))

    try:
        for zoom in (.18, 1., 2.2):
            view.resetTransform()
            view.scale(zoom, zoom)
            view.centerOn(item)
            body = view.viewportTransform().mapRect(item.mapRectToScene(0., 0., item.W, item.H))

            item.state = "running"
            item.refresh()
            scene.set_mesh_preview_nodes({})
            glow = view.viewport().grab().toImage()
            color = pixel(glow, body.center().x(), body.top() - 13)
            assert color.blue() - color.red() >= 35

            scene.set_mesh_preview_nodes({node.id: "#e8b979"})
            active = view.viewport().grab().toImage()
            y = body.top() - 8
            count = 0
            for x in range(round(body.left()) + 3, round(body.right()) - 3):
                color = pixel(active, x, y)
                count += color.red() > 170 and color.red() - color.blue() > 40
            assert 0 < count < body.width() * .9

        scene.set_mesh_preview_nodes({})
        for width, height in ((740, 420), (1280, 930)):
            view.resize(width, height)
            view.resetTransform()
            view.centerOn(item)
            body = view.viewportTransform().mapRect(item.mapRectToScene(0., 0., item.W, item.H))
            color = pixel(view.viewport().grab().toImage(), body.center().x(), body.top() - 24)
            assert (color.blue() - color.red() >= 25) == (height == 930)
        monkeypatch.setattr(graph_view, "monotonic", lambda: 1.35)
        contracted = pixel(view.viewport().grab().toImage(), body.center().x(), body.top() - 24)
        assert color.blue() - color.red() > contracted.blue() - contracted.red()
    finally:
        view.close()
        view.deleteLater()
        QCoreApplication.sendPostedEvents(view, QEvent.Type.DeferredDelete)


def test_parallel_branches_can_overlap_before_a_mesh_is_ready():
    graph = Graph()
    first = graph.add("mesh_import")
    source = graph.add("file_path")
    second = graph.add("mesh_import")
    graph.connect(source.id, "file_path", second.id, "file_path")
    playback = MeshPlayback(graph)
    playback.step_times[source.id] = 1., 4.
    playback.pending.extend((
        MeshFrame(first.id, first.name, {}, 2., 3.),
        MeshFrame(second.id, second.name, {}, 4., 5.),
    ))
    assert playback.advance(0) == {0, 1}

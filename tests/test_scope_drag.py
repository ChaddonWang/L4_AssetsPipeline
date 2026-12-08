from copy import deepcopy

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

from asset_factory.graph import Graph
from asset_factory.ui.graph_view import GraphScene, GraphView
from asset_factory.ui.main_window import MainWindow


def drag(view, point):
    start = view.mapFromScene(point)
    end = start + QPoint(63, 42)
    delta = view.mapToScene(end) - view.mapToScene(start)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(23, 15))
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    return delta


def positions(graph):
    return {nid: QPointF(node.x, node.y) for nid, node in graph.nodes.items()}


def assert_translation(graph, before, moved, delta):
    for nid, point in positions(graph).items():
        expected = before[nid] + delta if nid in moved else before[nid]
        assert (point.x(), point.y()) == pytest.approx((expected.x(), expected.y()))


def test_group_frame_moves_members_as_one_undoable_edit(qt_app, tmp_path):
    graph = Graph()
    source = graph.add("text_input", 20, 150)
    prompt = graph.add("prompt_ai", 400, 150)
    outside = graph.add("prompt_ai", 780, 150)
    group_id = graph.set_group("阶段一", "#568baf", [source.id, prompt.id])
    graph.connect(source.id, "text", prompt.id, "text")
    graph.connect(prompt.id, "exec", outside.id, "exec")
    window = MainWindow(restoring=True)
    try:
        window.reset_project(graph)
        window.show()
        qt_app.processEvents()
        window.view.fit_nodes()
        scene = window.scene
        frame = scene.group_items[group_id]
        title = frame.rect.topLeft() + QPointF(50, 18)
        before, edges, groups = positions(graph), list(graph.edges), deepcopy(graph.groups)
        history = window.history_index
        QTest.mouseClick(window.view.viewport(), Qt.MouseButton.LeftButton, pos=window.view.mapFromScene(title))
        assert frame.isSelected() and window.history_index == history
        delta = drag(window.view, title)
        assert_translation(graph, before, {source.id, prompt.id}, delta)
        assert frame.rect.topLeft() == title - QPointF(50, 18) + delta
        edge = next(item for item in scene.edge_items if item.edge.is_execution)
        assert edge.path().pointAtPercent(0) == edge.source.scenePos()
        assert edge.path().pointAtPercent(1) == edge.target.scenePos()
        assert graph.edges == edges and graph.groups == groups
        assert window.history_index == history + 1

        project = tmp_path / "moved.1011"
        graph.save(project)
        assert positions(Graph.load(project)) == positions(graph)
        window.undo()
        assert positions(window.graph) == before
        window.redo()
        assert_translation(window.graph, before, {source.id, prompt.id}, delta)
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        qt_app.processEvents()


@pytest.mark.parametrize("from_header", [False, True])
def test_foreach_drag_keeps_manager_and_body_together(qt_app, from_header):
    graph = Graph()
    loop = graph.add("foreach", 0, 240)
    body = graph.add("prompt_ai", 390, 235)
    consumer = graph.add("prompt_ai", 760, 235)
    completed = graph.add("prompt_ai", 650, -220)
    manager = graph.add("foreach_manager")
    graph.connect(loop.id, "exec", body.id, "exec")
    graph.connect(body.id, "exec", consumer.id, "exec")
    graph.connect(loop.id, "completed", completed.id, "exec")
    graph.attach_view(loop.id, manager.id)

    scene = GraphScene()
    view = GraphView(scene)
    try:
        scene.load(graph)
        view.resize(1100, 720)
        view.show()
        qt_app.processEvents()
        view.fit_nodes()
        frame = scene.loop_frames[loop.id]
        controller = scene.node_items[loop.id]
        point = (controller.pos() if from_header else frame.rect.topLeft()) + QPointF(65, 20)
        before, edges = positions(graph), list(graph.edges)
        commits = []
        scene.changed_graph.connect(lambda: commits.append(True))
        delta = drag(view, point)
        assert_translation(graph, before, {loop.id, body.id, consumer.id, manager.id}, delta)
        assert scene.node_items[manager.id].view_owner is controller
        assert graph.edges == edges and len(commits) == 1
    finally:
        view.close()
        view.deleteLater()
        qt_app.processEvents()


def test_inner_validation_frame_moves_only_its_scope(qt_app):
    graph = Graph()
    loop = graph.add("foreach", 0, 225)
    candidate = graph.add("prompt_ai", 390, 225)
    review = graph.add("ai_validate", 760, 225, retry_attempts=2, recovery_points={"retry": candidate.id})
    followup = graph.add("prompt_ai", 1110, 225)
    graph.connect(loop.id, "exec", candidate.id, "exec")
    graph.connect(candidate.id, "exec", review.id, "exec")
    graph.connect(review.id, "exec", followup.id, "exec")

    scene = GraphScene()
    view = GraphView(scene)
    try:
        scene.load(graph)
        view.resize(1200, 720)
        view.show()
        qt_app.processEvents()
        view.fit_nodes()
        outer, inner = scene.loop_frames[loop.id], scene.loop_frames[review.id]
        assert outer.rect.top() < inner.rect.top()
        before = positions(graph)
        delta = drag(view, inner.rect.topLeft() + QPointF(65, 18))
        assert_translation(graph, before, {candidate.id, review.id}, delta)
    finally:
        view.close()
        view.deleteLater()
        qt_app.processEvents()
def test_polo_groups_do_not_overlap_or_intercept_unrelated_execution_lines(qt_app):
    from itertools import combinations
    from pathlib import Path

    from asset_factory.graph import Graph
    from asset_factory.ui.graph_view import GraphScene

    path = Path(__file__).parents[1] / "projects" / "men_s_polo_shirt_short_sleeve" / "men_s_polo_shirt_short_sleeve.ozoo"
    if not path.is_file():
        pytest.skip("requires the local Polo project")
    graph = Graph.load(path)
    scene = GraphScene()
    scene.load(graph)
    assert all(not a.rect.intersects(b.rect) for a, b in combinations(scene.group_items.values(), 2))
    for owner, members in scene.loop_scopes.items():
        assert graph.nodes[owner].kind == "foreach"
        assert sum(graph.nodes[nid].kind == "null" for nid in members) == 2
    for item in scene.edge_items:
        if not item.edge.is_execution:
            continue
        samples = [item.path().pointAtPercent(step / 150) for step in range(151)]
        for gid, group in graph.groups.items():
            if {item.edge.source, item.edge.target}.intersection(group["members"]):
                continue
            rect = scene.group_items[gid].rect.adjusted(12, 12, -12, -12)
            assert not any(rect.contains(point) for point in samples)
        if item.edge.output == "completed":
            for member in scene.loop_scopes.get(item.edge.source, ())[1:]:
                node = scene.node_items[member]
                if not node.is_null:
                    assert not any(node.sceneBoundingRect().contains(point) for point in samples)

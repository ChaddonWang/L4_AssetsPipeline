from pathlib import Path
import shutil

from PIL import Image
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QFileDialog, QMessageBox

from asset_factory.engine import Executor
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig, Providers
from asset_factory.result_cache import cache_root, node_slots
from asset_factory.ui.main_window import MainWindow, PROJECT_SUFFIX


def test_project_keeps_previous_results_after_save_and_parameter_revert(qt_app, tmp_path, monkeypatch):
    graph = Graph()
    prompt = graph.add("prompt_ai", provider="OpenAI", prompt="Cloth")
    images = graph.add("image_generate", count=3)
    downstream = graph.add("model_generate")
    graph.connect(prompt.id, "text", images.id, "text")
    graph.connect(images.id, "images", downstream.id, "images")
    config = APIConfig(keys={"OpenAI": "test"})
    calls = []

    def generate(self, params, text, refs, folder):
        count = params["count"]
        calls.append(count)
        paths = [folder / f"ref_{i}.png" for i in range(count)]
        for path in paths:
            Image.new("RGB", (8, 8), "red").save(path)
        return list(map(str, paths))

    def describe(self, params, text, refs):
        calls.append("prompt")
        return text

    monkeypatch.setattr(Providers, "images", generate)
    monkeypatch.setattr(Providers, "prompt", describe)
    monkeypatch.setattr(Providers, "model", lambda *args: (_ for _ in ()).throw(AssertionError("ran downstream")))
    original_output = tmp_path / "first_run"
    first, _ = Executor(graph, config, original_output, demo=False).run([images.id])
    assert calls == ["prompt", 3]

    window = MainWindow(restoring=True)
    try:
        project = (tmp_path / "workspace").with_suffix(PROJECT_SUFFIX)
        window.output_dir = original_output
        window.reset_project(graph)
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(project), ""))
        assert window.save_project()
        assert cache_root(project, original_output).is_dir()
        shutil.rmtree(original_output)
        loaded = Graph.load(project)
        second_output = tmp_path / "second_run"

        for count in (4, 3):
            loaded.nodes[images.id].params["count"] = count
            run_config = config if count == 4 else APIConfig()
            results, _ = Executor(loaded, run_config, second_output, demo=False, project_file=project).run([images.id])
            assert len(results[images.id]["images"]) == count
            assert all(Path(file).is_file() for file in results[images.id]["images"])
            assert results[prompt.id]["billing"]["amount"] == 0
            assert downstream.id not in results
        assert results[images.id]["billing"]["amount"] == 0
        assert calls == ["prompt", 3, 4]
        assert not Path(first[images.id]["images"][0]).exists()
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_run_to_button_and_cache_deletion_scope(qt_app, tmp_path, monkeypatch):
    graph = Graph()
    a, b, c, unrelated = [graph.add("prompt_ai", prompt=str(i)) for i in range(4)]
    for source, target in ((a, b), (b, c)):
        graph.connect(source.id, "text", target.id, "text")
    project = tmp_path / "cache_actions.1011"
    window = MainWindow(restoring=True)
    try:
        window.output_dir = tmp_path / "runs"
        window.reset_project(graph, str(project))
        primary = cache_root(project, window.output_dir)
        slots = {node.id: node_slots(primary, node.id)[0] for node in (a, b, c, unrelated)}
        for slot in slots.values():
            slot.mkdir(parents=True)
        runs = []
        monkeypatch.setattr(window, "run_pipeline", lambda targets: runs.append(targets))
        window.select_node(b.id)
        window.run_to_button.click()
        assert runs == [[b.id]]
        window.set_running(True)
        assert window.scene.status_timer.isActive() and not window.run_to_button.isEnabled()
        window.set_running(False)
        assert not window.scene.status_timer.isActive()

        answered = []
        decisions = iter((QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Yes))

        def question(*args):
            answered.append(args[2])
            return next(decisions)

        monkeypatch.setattr(QMessageBox, "question", question)
        window.view.cache_requested.emit(b.id, "upstream")
        assert slots[a.id].is_dir()
        window.view.cache_requested.emit(b.id, "upstream")
        assert not slots[a.id].exists()
        window.view.cache_requested.emit(b.id, "downstream")
        assert not slots[c.id].exists() and slots[unrelated.id].is_dir()
        assert slots[b.id].is_dir() and len(answered) == 3
        window.view.cache_requested.emit(b.id, "node")
        assert not slots[b.id].exists() and len(answered) == 3
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()


def test_run_to_node_inside_foreach_reuses_completed_iterations(tmp_path, monkeypatch):
    graph = Graph()
    src = tmp_path / "sources"
    src.mkdir()
    for name in ("a.obj", "b.obj", "c.obj", "d.obj"):
        (src / name).write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    file = graph.add("file_path", file_path=str(src))
    switch = graph.add("path_switch")
    loop = graph.add("foreach")
    target = graph.add("prompt_ai", provider="OpenAI", prompt="stop here")
    later = graph.add("prompt_ai", provider="OpenAI", prompt="too far")
    graph.connect(file.id, "file_path", switch.id, "file_path")
    graph.connect(switch.id, "asset_source", loop.id, "array")
    graph.connect(loop.id, "exec", target.id, "exec")
    graph.connect(target.id, "exec", later.id, "exec")
    calls = []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False)
    monkeypatch.setattr(executor.providers, "prompt", lambda params, text, images: calls.append(text) or text)
    for count, expected_calls in ((3, 3), (4, 4), (3, 4)):
        loop.params["count"] = count
        results, _ = executor.run([target.id])
        assert calls == ["stop here"] * expected_calls
        items = results[loop.id]["work_items"]
        assert len(items) == count
        assert all(set(item["nodes"]) == {target.id} for item in items)


def test_completed_and_warning_node_glows_use_status_color(qt_app):
    from asset_factory.ui import graph_view

    graph = Graph()
    item = graph_view.NodeItem(graph.add("prompt_ai"))

    def glow(state):
        item.state = state
        image = QImage(280, item.H + 32, QImage.Format.Format_ARGB32)
        image.fill(0)
        painter = QPainter(image)
        painter.translate(16, 16)
        item.paint_status_glow(painter)
        painter.end()
        return image.pixelColor(10, 16 + item.H // 2)

    green = glow("done")
    yellow = glow("warning")
    assert green.green() > green.red() and yellow.red() > yellow.blue()

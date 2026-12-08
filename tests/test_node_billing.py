import json
import os
import threading
from decimal import Decimal
from shutil import copytree

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from asset_factory.billing import read_project_billing
from asset_factory.engine import Executor
from asset_factory.graph import Graph, Node
from asset_factory.providers import APIConfig, Providers
from asset_factory.ui.graph_view import GraphScene, NodeItem


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_live_prompt_cost_reaches_saved_result_and_node(tmp_path, monkeypatch, app):
    graph = Graph()
    text = graph.add("text_input")
    ai = graph.add("prompt_ai", provider="OpenAI")
    graph.connect(text.id, "text", ai.id, "text")
    project = tmp_path / "linen.1011"
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path, demo=False, project_file=project)
    monkeypatch.setattr(executor.providers, "request", lambda *a, **kw: {
        "output": [{"content": [{"type": "output_text", "text": "A linen cloth."}]}],
        "billing": {"amount": "0.0123", "currency": "USD"},
    })

    results, run_dir = executor.run([ai.id])
    saved = json.loads((tmp_path / run_dir / ai.id / "result.json").read_text())
    assert saved["text"] == "A linen cloth."
    assert saved["billing"]["amount"] == .0123
    assert json.loads((tmp_path / run_dir / "billing.json").read_text())["project_file"] == str(project)
    scene = GraphScene()
    scene.load(graph, results=results, states={ai.id: "done"})
    assert scene.node_items[ai.id].cost_label() == "$0.0123"


def test_token_usage_and_credits_are_not_reported_as_dollars():
    providers = Providers(APIConfig(), threading.Event())
    for payload in ({"usage": {"input_tokens": 1000}}, {"cost": 25},
                    {"billing": {"amount": 25, "currency": "credits"}},
                    {"cost_usd": "NaN"}, {"cost_usd": -1}):
        providers.reset_billing()
        providers.record_billing(payload)
        assert providers.billing["amount"] is None


def test_multi_step_task_costs_are_counted_once(monkeypatch):
    providers = Providers(APIConfig(), threading.Event())
    responses = iter([
        {"status": "SUCCEEDED", "cost_usd": "0.1"},
        {"status": "SUCCEEDED", "cost_usd": "0.2"},
    ])
    monkeypatch.setattr(providers, "request", lambda *a, **kw: next(responses))
    providers.wait_task("Meshy", "/v2/text-to-3d", "preview")
    providers.wait_task("Meshy", "/v2/text-to-3d", "refine")
    assert providers.billing["amount"] == .3
    providers.record_billing({"usage": {"credits": 10}})
    assert providers.billing["amount"] is None
    providers.reset_billing()
    assert providers.billing["amount"] is None


def test_unfinished_refinement_does_not_show_partial_cost_as_total():
    providers = Providers(APIConfig(), threading.Event())
    providers.begin_billing()
    providers.record_billing({"cost_usd": .1})
    providers.begin_billing()
    assert providers.billing["amount"] is None
    providers.record_billing({"cost_usd": .2})
    assert providers.billing["amount"] == .3


def test_demo_cost_is_zero(tmp_path):
    executor = Executor(Graph(), APIConfig(), tmp_path, demo=True)
    result = executor.execute_node(Node("prompt_ai"), {"text": "linen"}, {}, tmp_path)
    assert result["billing"] == {"amount": 0, "currency": "USD", "demo": True}


def test_failed_output_keeps_reported_cost(tmp_path, monkeypatch):
    graph = Graph()
    ai = graph.add("prompt_ai", provider="OpenAI", prompt="linen")
    events = []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path,
                        demo=False, status=lambda *args: events.append(args))
    monkeypatch.setattr(executor.providers, "request", lambda *a, **kw: {
        "output": [], "cost_usd": .01,
    })
    with pytest.raises(ValueError, match="没有返回提示词"):
        executor.run([ai.id])
    assert events[-1] == (ai.id, "error", {"billing": {
        "amount": .01, "currency": "USD", "demo": False,
    }})


def test_badges_render_for_all_ai_nodes(app):
    scene = GraphScene()
    for index, kind in enumerate(("prompt_ai", "image_generate", "model_generate")):
        item = NodeItem(Node(kind, x=index * 270, name="很长的 AI 节点名称，用来检查金额是否遮挡"))
        assert item.cost_label() == "$0.00"
        item.state = "running"
        assert item.cost_label() == "计费中…"
        item.state = "done"
        item.result = {"billing": {"amount": .000012, "currency": "USD"}}
        item.refresh()
        assert item.cost_label() == "<$0.0001"
        scene.addItem(item)
    image = QImage(810, 260, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    scene.render(painter, QRectF(0, 0, 810, 260), QRectF(-8, -8, 810, 260))
    painter.end()
    assert not image.isNull()


def test_parallel_requests_share_the_same_run_budget(tmp_path, monkeypatch):
    graph = Graph()
    graph.budget_usd = .06
    for _ in range(2):
        graph.add("prompt_ai", api_profile="sol_medium", prompt="Summarize.")
    blocked = threading.Event()
    calls = []

    def budget_status(summary):
        if summary["blocked_calls"]:
            blocked.set()

    executor = Executor(Graph.from_dict(graph.to_dict()), APIConfig(keys={"OpenAI": "test"}), tmp_path,
                        demo=False, budget_status=budget_status)

    def request(provider, method, path, **kwargs):
        calls.append(kwargs["json"])
        assert blocked.wait(5)
        return {"output": [{"content": [{"type": "output_text", "text": "cloth"}]}],
                "usage": {"input_tokens": 100, "output_tokens": 50}}

    monkeypatch.setattr(executor.providers, "request", request)
    with pytest.raises(ValueError, match="单次预算拦截"):
        executor.run()
    assert len(calls) == 1
    assert calls[0]["max_output_tokens"] == 4096
    summary = json.loads((executor.run_dir / "billing.json").read_text())
    assert summary["limit_usd"] == .06
    assert summary["spent_usd"] == .0007
    assert summary["reserved_usd"] == 0
    assert summary["blocked_calls"] == summary["estimated_calls"] == 1


def test_budget_blocks_unpriced_model_without_sending_request(tmp_path, monkeypatch):
    graph = Graph()
    graph.budget_usd = .25
    node = graph.add("prompt_ai", provider="OpenAI", model="custom-model", prompt="Analyze.")
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path, demo=False)
    monkeypatch.setattr(executor.providers, "request", lambda *a, **kw: pytest.fail("请求已经发送"))
    with pytest.raises(ValueError, match="无法估算请求上限"):
        executor.run()
    failure = json.loads((executor.run_dir / node.id / "failure.json").read_text())
    assert failure["billing"]["blocked"]
    assert failure["billing"]["amount"] == 0
    assert json.loads((executor.run_dir / "billing.json").read_text())["blocked_calls"] == 1


def test_capped_node_keeps_separate_costs_when_native_execution_fails(tmp_path, monkeypatch):
    graph = Graph()
    graph.budget_usd = .25
    node = graph.add("prompt_ai", api_profile="sol_medium", prompt="Find the cloth.")
    node.ai_cap = {"api_profile": "sol_medium", "fields": [], "enabled": True, "frozen": False}
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path, demo=False)
    responses = iter([
        {"output": [{"content": [{"type": "output_text", "text": '{"parameters": {}, "reason": "sample"}'}]}],
         "usage": {"input_tokens": 200, "output_tokens": 50}},
        {"output": [], "cost_usd": .01},
    ])
    monkeypatch.setattr(executor.providers, "request", lambda *a, **kw: next(responses))
    with pytest.raises(ValueError, match="没有返回提示词"):
        executor.run()
    failure = json.loads((executor.run_dir / node.id / "failure.json").read_text())
    assert failure["ai_cap"]["billing"]["amount"] == .0009
    assert failure["ai_cap"]["billing"]["estimated"]
    assert failure["billing"]["amount"] == .01
    assert json.loads((executor.run_dir / "billing.json").read_text())["spent_usd"] == .0109


def test_settled_project_cost_survives_interruption_reopen_and_rerun(tmp_path, monkeypatch):
    project, moved = tmp_path / "cloth.ozoo", tmp_path / "cloth-renamed.ozoo"
    output = tmp_path / "runs"
    graph = Graph()
    first = graph.add("prompt_ai", provider="OpenAI", prompt="Find the cloth.")
    second = graph.add("prompt_ai", provider="OpenAI", prompt="Describe the cloth.")
    graph.connect(first.id, "exec", second.id, "exec")
    graph.save(project)
    config = APIConfig(keys={"OpenAI": "test"})

    def request(*args, **kwargs):
        return {"output": [{"content": [{"type": "output_text", "text": "Cloth"}]}], "cost_usd": .0123}

    interrupted = output / "interrupted"

    def capture_interruption(summary):
        if summary["pending_calls"] and summary["spent_usd"] and not interrupted.exists():
            interrupted.mkdir()
            ledger = executor.run_dir / "billing.json"
            (interrupted / "billing.json").write_bytes(ledger.read_bytes())

    executor = Executor(Graph.load(project), config, output, demo=False, project_file=project,
                        budget_status=capture_interruption)
    monkeypatch.setattr(executor.providers, "request", request)
    _, finished = executor.run()
    partial = read_project_billing([interrupted], Graph.load(project), project)
    assert (partial.spent, partial.runs, partial.unknown) == (Decimal(".0123"), 1, 1)

    copytree(finished, output / "copy")
    Graph.load(project).save(moved)
    reopened = Graph.load(moved)
    rerun = Executor(reopened, config, output, demo=False, project_file=moved)
    rerun.cache.force_nodes = {first.id}
    monkeypatch.setattr(rerun.providers, "request", request)
    rerun.run([first.id])
    total = read_project_billing([output], reopened, moved)
    assert (total.spent, total.runs, total.unknown) == (Decimal(".0369"), 2, 0)


def test_project_billing_reads_each_run_once_and_keeps_projects_separate(tmp_path, qt_app):
    from asset_factory.ui.main_window import MainWindow
    from asset_factory.ui.theme import application_stylesheet

    graph = Graph("same name")
    graph.add("prompt_ai")
    other = Graph(graph.name)
    other.add("prompt_ai")
    project = tmp_path / "project.1011"
    root = tmp_path / "runs"

    def ledger(name, snapshot, amount, **fields):
        folder = root / "batch" / name
        folder.mkdir(parents=True)
        (folder / "pipeline.json").write_text(json.dumps(snapshot.to_dict()))
        summary = {"spent_usd": amount, "estimated_calls": 0, "unknown_calls": 0,
                   "reserved_usd": .30, "unconfirmed_usd": .15, "blocked_calls": 0, **fields}
        (folder / "billing.json").write_text(json.dumps(summary))
        return summary

    ledger("old", graph, .1123, estimated_calls=1)
    ledger("unrelated", other, 1)
    ledger("other-project", graph, 2, project_file=str(tmp_path / "other.1011"))
    # A tagged run stays with the saved project even after its nodes change.
    ledger("new", other, .0877, unknown_calls=1, project_file=str(project))
    total = read_project_billing([root, root / "batch"], graph, project)
    assert (total.spent, total.runs, total.estimated, total.unknown) == (Decimal(".20"), 2, 1, 1)

    window = MainWindow(restoring=True)
    try:
        window.output_dir = root
        window.reset_project(graph, str(project))
        assert window.project_cost.text() == "项目 AI 开销 · ≈$0.2000 + 未知"
        window.setStyleSheet(application_stylesheet())
        window.project_cost.ensurePolished()
        assert window.project_cost.font().bold()
        assert window.project_cost.palette().windowText().color().name() == "#efb65e"
        window.billing_running = True
        current = ledger("current", graph, .0321, project_file=str(project), run_id="active")
        window.on_budget_status(current)
        live_label = "项目 AI 开销 · ≈$0.2321 + 未知"
        assert window.project_cost.text() == live_label
        window.refresh_project_cost()
        assert window.project_cost.text() == live_label
        window.on_finished()
        assert window.project_cost.text() == live_label
        assert "3 次运行" in window.project_cost.toolTip()
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()

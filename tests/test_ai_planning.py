import json
import threading

import pytest

from asset_factory.engine import Executor
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig


def test_execution_fork_runs_both_branches_before_join(tmp_path, monkeypatch):
    graph = Graph()
    left, right, join = [graph.add("prompt_ai", prompt="text") for _ in range(3)]
    for branch in (left, right):
        graph.connect("begin", "exec", branch.id, "exec")
        graph.connect(branch.id, "exec", join.id, "exec")
    executor = Executor(graph, APIConfig(), tmp_path)
    native = executor._execute_node
    barrier = threading.Barrier(2)
    completed = set()
    lock = threading.Lock()

    def step(node, inputs, results, folder):
        if node.id in (left.id, right.id):
            barrier.wait(timeout=5)
            with lock:
                completed.add(node.id)
        if node.id == join.id:
            assert completed == {left.id, right.id}
        return native(node, inputs, results, folder)

    monkeypatch.setattr(executor, "_execute_node", step)
    results, _ = executor.run()
    assert list(results) == graph.order()


def test_typed_plan_drives_saved_variable_and_lazily_selects_switch(tmp_path):
    rules = tmp_path / "rules.md"
    rules.write_text("# Use the supplied asset evidence", encoding="utf-8")
    graph = Graph()
    document = graph.add("markdown_input", file=str(rules))
    planner = graph.add("ai_recognize", outputs={"use_bind": "boolean", "note": "text"},
                        offline_outputs={"use_bind": False, "note": "base geometry"})
    graph.define_variable("Bind", planner.id, "use_bind")
    variable = graph.add_variable_reference("Bind")
    text_switch = graph.add("switch", datatype="text")
    unusable = graph.add("prompt_ai")  # No prompt. Only reachable when true.
    graph.connect(document.id, "document", planner.id, "document")
    graph.connect(planner.id, "note", text_switch.id, "false")
    graph.connect(unusable.id, "text", text_switch.id, "true")
    graph.connect(variable.id, "value", text_switch.id, "condition")
    with pytest.raises(ValueError, match="循环"):
        graph.connect(text_switch.id, "value", planner.id, "text")
    project = tmp_path / "planning.1011"
    graph.save(project)
    assert str(rules) not in project.read_text()
    loaded = Graph.load(project)
    assert loaded.nodes[document.id].kind == "agent_skill"
    executor = Executor(loaded, APIConfig(), tmp_path / "output")
    results, _ = executor.run()
    assert results[text_switch.id] == {"value": "base geometry"}
    assert unusable.id not in results
    loaded.nodes[planner.id].params["offline_outputs"]["use_bind"] = True
    with pytest.raises(ValueError, match="请连接文本"):
        executor.run()


@pytest.mark.parametrize(("profile", "model", "effort"), [
    ("deepseek_fast", "deepseek-flash", "none"),
    ("deepseek_medium", "deepseek-flash", "high"),
    ("deepseek_high", "deepseek-v4-pro", "high"),
])
def test_node_uses_selected_deepseek_template_and_rejects_wrong_types(tmp_path, monkeypatch, profile, model, effort):
    graph = Graph()
    graph.add("ai_recognize", api_profile=profile, instruction="Recognize",
              outputs={"needs_bind": "boolean"})
    executor = Executor(graph, APIConfig(keys={"DeepSeek": "test"}), tmp_path, demo=False)
    requests = []

    def request(provider, method, path, **kwargs):
        requests.append((provider, method, path, kwargs["json"]))
        return {"choices": [{"message": {"content": json.dumps({"needs_bind": "no"})}}]}

    monkeypatch.setattr(executor.providers, "request", request)
    with pytest.raises(ValueError, match="needs_bind 需要 boolean"):
        executor.run()
    (provider, method, path, payload), = requests
    assert (provider, method, path) == ("DeepSeek", "POST", "/chat/completions")
    assert payload["model"] == model
    assert payload["reasoning_effort"] == effort
    assert payload["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("second", ['```json\n{"needs_bind":false}\n```', "{still invalid"])
def test_recognition_retries_malformed_json_once(tmp_path, monkeypatch, second):
    graph = Graph()
    planner = graph.add("ai_recognize", instruction="Recognize", outputs={"needs_bind": "boolean"})
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path, demo=False)
    replies = iter(["{malformed", second])
    instructions = []

    def prompt(params, *_):
        instructions.append(params["instruction"])
        return next(replies)

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    if second.startswith("```"):
        results, _ = executor.run()
        assert results[planner.id]["needs_bind"] is False
    else:
        with pytest.raises(ValueError, match="两次未返回有效 JSON"):
            executor.run()
    assert len(instructions) == 2
    assert "Correct the output format" in instructions[1]


def test_execution_switch_skips_actions_and_joins_selected_branch(tmp_path):
    graph = Graph()
    planner = graph.add("ai_recognize", instruction="Pick branch",
                        outputs={"use_bind": "boolean"}, offline_outputs={"use_bind": False})
    branch = graph.add("exec_switch")
    separate = graph.add("prompt_ai")  # Invalid until the true branch is enabled.
    check = graph.add("prompt_ai")
    export = graph.add("prompt_ai", prompt="export")
    graph.connect(planner.id, "use_bind", branch.id, "condition")
    graph.connect("begin", "exec", branch.id, "exec")
    graph.connect(branch.id, "exec_true", separate.id, "exec")
    graph.connect(branch.id, "exec_false", export.id, "exec")
    graph.connect(separate.id, "text", check.id, "text")
    graph.connect(separate.id, "exec", check.id, "exec")
    graph.connect(check.id, "exec", export.id, "exec")
    graph.connect(export.id, "exec", "end", "exec")

    restored = Graph.from_dict(graph.to_dict())
    calls = []
    executor = Executor(restored, APIConfig(), tmp_path, status=lambda nid, state, _: calls.append((nid, state)))
    results, run = executor.run()
    assert results[branch.id]["branch"] == "exec_false"
    assert export.id in results and "end" in results
    for node in (separate, check):
        assert node.id not in results and (node.id, "running") not in calls
        assert (node.id, "skipped") in calls

    restored.nodes[planner.id].params["offline_outputs"]["use_bind"] = True
    restored.nodes[separate.id].params["prompt"] = "generate"
    calls.clear()
    results, _ = executor.run([export.id])
    assert results[branch.id]["branch"] == "exec_true"
    assert check.id in results
    assert calls.index((check.id, "done")) < calls.index((export.id, "running"))

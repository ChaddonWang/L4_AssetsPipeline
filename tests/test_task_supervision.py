import json
from pathlib import Path

import pytest

from asset_factory import engine
from asset_factory.engine import Executor
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig


@pytest.mark.parametrize("correct_plan", [True, False])
def test_supervised_run_returns_native_failure_and_keeps_validated_work(tmp_path, monkeypatch, correct_plan):
    source = tmp_path / "panel.obj"
    source.write_text("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
    graph = Graph()
    mesh = graph.add("mesh_import", file=str(source))
    inspected = graph.add("mesh_inspect", name="Sim inspection")
    planner = graph.add("ai_recognize", name="AI task planner", instruction="Plan",
                        outputs={"attachment": "boolean", "objects": "array", "geometry": "text"})
    branch = graph.add("exec_switch")
    guard = graph.add("task_supervisor", planner=planner.id, retained_field="selected_panels",
                      revisable=["attachment", "objects"])
    graph.connect(mesh.id, "model", inspected.id, "model")
    graph.connect(planner.id, "attachment", branch.id, "condition")
    for output in ("exec_true", "exec_false"):
        graph.connect(branch.id, output, guard.id, "exec")
    graph.connect(planner.id, "attachment", guard.id, "required")
    graph.connect(planner.id, "objects", guard.id, "requested")
    graph.connect(inspected.id, "report", guard.id, "report")
    graph.connect(guard.id, "exec", "end", "exec")

    real_tool = engine.run_base_tool
    inspections = []

    def run_tool(kind, inputs, params, folder, **kwargs):
        if kind == "mesh_inspect":
            inspections.append(inputs["model"]["path"])
            return {"report": {"passed": True, "selected_panels": [0, 1, 2]}}
        return real_tool(kind, inputs, params, folder, **kwargs)

    monkeypatch.setattr(engine, "run_base_tool", run_tool)
    logs, requests = [], []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False, log=logs.append)

    def prompt(params, message, _images):
        requests.append(json.loads(message))
        if len(requests) == 1:
            return '{"attachment":true,"objects":[17,19],"geometry":"unchanged"}'
        if correct_plan:
            return '{"attachment":false,"objects":[],"revision_reason":"17 and 19 are absent"}'
        return '{"attachment":true,"objects":[17,19],"revision_reason":"Same plan"}'

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    if correct_plan:
        results, _ = executor.run()
        assert results[planner.id]["geometry"] == "unchanged"
        assert results[planner.id]["attachment"] is False
        assert results[guard.id]["report"]["passed"]
        assert (executor.run_dir / "supervision/revision_01/end/result.json").is_file()
    else:
        with pytest.raises(ValueError, match="未给出新的有效字段变更"):
            executor.run()
        assert not list(executor.run_dir.rglob("end/result.json"))

    assert len(requests) == 2
    feedback = requests[1]["planning_feedback"]
    failure = feedback["failures"][0]["evidence"]["report"]
    assert failure["missing"] == [17, 19] and failure["retained"] == [0, 1, 2]
    assert feedback["failures"][0]["native_reports"]["input.report"]["selected_panels"] == [0, 1, 2]
    audit = executor.run_dir / "supervision"
    assert json.loads((audit / "failure_00.json").read_text()) == feedback
    assert len(inspections) == 1
    if correct_plan:
        actions = json.loads((audit / "node_actions.json").read_text())
        assert {(row["node"], row["action"]) for row in actions if row["revision"] == 1} >= {
            (inspected.id, "reused"), (branch.id, "rerun"), (guard.id, "rerun"), ("end", "first")}
        assert sum("复用" in row and inspected.name in row for row in logs) == 1
        assert any("重跑" in row and guard.name in row for row in logs)
        assert not (audit / "revision_01" / inspected.id).exists()

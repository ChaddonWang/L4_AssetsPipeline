import json

import pytest

from asset_factory.engine import Executor
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig
from asset_factory.stage_validation import stage_verdict, validate_recovery_points
from asset_factory.ui.graph_view import GraphScene
from asset_factory.ui.inspector import Inspector


def test_native_failure_blocks_stage_even_when_ai_passes_and_independent_stage_finishes(tmp_path, monkeypatch):
    source = tmp_path / "panel.obj"
    source.write_text("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
    markdown = tmp_path / "policy.md"
    markdown.write_text("# Standard\nNo disconnected cloth surfaces.")
    graph = Graph()
    graph.budget_usd = 4
    model = graph.add("mesh_import", file=str(source))
    standard = graph.add("markdown_input", file=str(markdown))
    checks = []
    for expected in (2, 1):
        native = graph.add("mesh_inspect", expected_components=expected, report_failures=True,
                           self_intersections=False)
        gate = graph.add("ai_validate", recovery_points={"fix mesh": model.id}, api_profile="sol_medium")
        graph.connect(model.id, "model", native.id, "model")
        graph.connect(native.id, "report", gate.id, "report")
        graph.connect(standard.id, "document", gate.id, "document")
        checks.append(gate)
    export = graph.add("prompt_ai", prompt="Should not run.")
    for gate in checks:
        graph.connect(gate.id, "exec", export.id, "exec")
    requests = []
    events = []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "outputs", demo=False,
                        status=lambda *detail: events.append(detail))

    def fake(provider, method, path, **kwargs):
        prompt = kwargs["json"]["input"][0]["content"][0]["text"]
        assert "No disconnected cloth surfaces." in prompt
        requests.append(prompt)
        return {"cost_usd": .01, "output": [{"content": [{"type": "output_text", "text":
                '{"status":"pass","findings":["AI sees a usable surface"],"repair":""}'}]}]}

    monkeypatch.setattr(executor.providers, "request", fake)
    with pytest.raises(ValueError, match="连通块数量为 1"):
        executor.run()
    assert len(requests) == 2
    failed, passed = checks
    failure = json.loads((executor.run_dir / failed.id / "failure.json").read_text())
    assert failure["validation"]["status"] == "fail"
    assert failure["validation"]["repair_node"] == model.id
    assert failure["validation"]["verify_node"] == failed.id
    assert failure["billing"]["amount"] == .01
    assert any(nid == passed.id and state == "done" for nid, state, _ in events)
    assert not (executor.run_dir / export.id).exists()
    assert not (executor.run_dir / "end").exists()


def test_markdown_standard_and_group_roundtrip(tmp_path, qt_app):
    document_path = tmp_path / "standard.md"
    document_path.write_text("# Cloth\n保留袖口")
    graph = Graph()
    document = graph.add("markdown_input", file=str(document_path))
    validator = graph.add("ai_validate", 350, 0, instruction="确认网格绕序。")
    graph.connect(document.id, "document", validator.id, "document")
    key = graph.set_group("基面验收", "#4586aa", [document.id, validator.id])
    project = tmp_path / "grouped.1011"
    graph.save(project)
    loaded = Graph.load(project)
    inspector = Inspector()
    inspector.show_node(loaded.nodes[validator.id], loaded)
    assert "保留袖口" in inspector.context_preview.toPlainText()
    assert "确认网格绕序" in inspector.prompt_preview.toPlainText()
    scene = GraphScene()
    scene.load(loaded)
    group = scene.group_items[key]
    assert group.zValue() < 0 and group.color.name() == "#4586aa"
    right = group.boundingRect().right()
    scene.node_items[validator.id].setX(680)
    assert group.boundingRect().right() > right
    loaded.remove(document.id)
    assert loaded.groups[key]["members"] == [validator.id]


@pytest.mark.parametrize("repair_changes_candidate", [True, False])
def test_dowhile_feeds_previous_review_to_repair_and_only_publishes_pass(
    tmp_path, monkeypatch, repair_changes_candidate
):
    source = tmp_path / "panel.obj"
    source.write_text("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
    graph = Graph()
    model = graph.add("mesh_import", file=str(source))
    report = graph.add("mesh_inspect", self_intersections=False)
    candidate = graph.add("prompt_ai", provider="OpenAI", prompt="Produce a candidate")
    gate = graph.add("ai_validate", instruction="Check the candidate and report.", retry_attempts=4,
                     recovery_points={"repair": candidate.id})
    downstream = graph.add("prompt_ai", provider="OpenAI", instruction="Consume approved candidate")
    graph.connect(model.id, "model", report.id, "model")
    graph.connect(report.id, "report", gate.id, "report")
    graph.connect(candidate.id, "text", gate.id, "text")
    graph.connect(candidate.id, "text", downstream.id, "text")
    calls, reviews = [], []
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False)

    def prompt(params, text, images):
        if params["instruction"] == "Consume approved candidate":
            calls.append("downstream")
            assert len(reviews) == 2 and text == "repaired"
            return text
        if params.get("json_output"):
            calls.append("review")
            payload = json.loads(text)
            reviews.append(payload)
            if payload["context"] == "repaired":
                return '{"status":"pass","findings":["fixed"],"repair":""}'
            return '{"status":"fail","findings":["repair the edge"],"repair":"repair"}'
        calls.append("candidate")
        return "repaired" if repair_changes_candidate and "repair the edge" in text else "initial"

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    if repair_changes_candidate:
        results, _ = executor.run([downstream.id])
        assert results[downstream.id]["text"] == "repaired"
        assert results[candidate.id]["text"] == "repaired"
        assert results[gate.id]["validation"]["passed"]
        assert calls == ["candidate", "review", "candidate", "review", "downstream"]
    else:
        with pytest.raises(ValueError, match="连续两轮"):
            executor.run([downstream.id])
        assert calls == ["candidate", "review", "candidate", "review"]
        assert not (executor.run_dir / downstream.id).exists()
    assert "previous_validation" not in reviews[0]
    previous = reviews[1]["previous_validation"]
    assert previous["findings"] == ["repair the edge"] and previous["repair_node"] == candidate.id
    context = executor.run_dir / gate.id / "attempt_02" / "previous_validation.json"
    assert json.loads(context.read_text()) == previous


def test_validation_feedback_is_scoped_to_each_foreach_item(tmp_path, monkeypatch):
    source = tmp_path / "inputs"
    source.mkdir()
    for name in ("one.obj", "two.obj"):
        (source / name).write_text("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
    graph = Graph()
    path = graph.add("file_path", file_path=str(source))
    select = graph.add("path_switch")
    batch = graph.add("foreach")
    model = graph.add("mesh_import")
    report = graph.add("mesh_inspect", self_intersections=False)
    candidate = graph.add("prompt_ai", provider="OpenAI", prompt="Produce a candidate")
    gate = graph.add("ai_validate", instruction="Check this asset.", retry_attempts=3,
                     recovery_points={"repair": candidate.id})
    graph.connect(path.id, "file_path", select.id, "file_path")
    graph.connect(select.id, "asset_source", batch.id, "array")
    graph.connect(batch.id, "array_element", model.id, "file_path")
    graph.connect(model.id, "model", report.id, "model")
    graph.connect(report.id, "report", gate.id, "report")
    graph.connect(batch.id, "exec", candidate.id, "exec")
    graph.connect(candidate.id, "text", gate.id, "text")
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False)
    payloads = []

    def prompt(params, text, images):
        if not params.get("json_output"):
            return "repaired" if "fix current candidate" in text else "first version"
        payload = json.loads(text)
        payloads.append(payload)
        if payload["context"] == "repaired":
            return '{"status":"pass","findings":["fixed"],"repair":""}'
        return '{"status":"fail","findings":["fix current candidate"],"repair":"repair"}'

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    results, _ = executor.run([batch.id])
    items = results[batch.id]["work_items"]
    assert [item["state"] for item in items] == ["done", "done"]
    assert [("previous_validation" in payload) for payload in payloads] == [False, True, False, True]
    assert [item["nodes"][candidate.id]["result"]["text"] for item in items] == ["repaired", "repaired"]


def test_skipped_supervisor_withholds_data_from_direct_consumers(tmp_path, monkeypatch):
    source = tmp_path / "panel.obj"
    source.write_text("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
    graph = Graph()
    model = graph.add("mesh_import", file=str(source))
    report = graph.add("mesh_inspect", self_intersections=False)
    branch = graph.add("exec_switch", condition=False)
    candidate = graph.add("prompt_ai", provider="OpenAI", prompt="Produce a candidate")
    gate = graph.add("ai_validate", instruction="Check the candidate.", retry_attempts=3,
                     recovery_points={"repair": candidate.id})
    consumer = graph.add("prompt_ai", provider="OpenAI")
    graph.connect(model.id, "model", report.id, "model")
    graph.connect(report.id, "report", gate.id, "report")
    graph.connect(branch.id, "exec_true", gate.id, "exec")
    graph.connect(candidate.id, "text", gate.id, "text")
    graph.connect(candidate.id, "text", consumer.id, "text")
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False)
    monkeypatch.setattr(executor.providers, "prompt", lambda *_: pytest.fail("inactive stage called AI"))
    results, _ = executor.run([consumer.id])
    assert not {candidate.id, gate.id, consumer.id}.intersection(results)


@pytest.mark.parametrize("secondary, passes", [({"size": 4}, True), ({"size": 5}, False), ({}, False)])
def test_report_checks_control_release_and_keep_ai_review(monkeypatch, secondary, passes):
    graph = Graph()
    primary = graph.add("mesh_inspect")
    comparison = graph.add("mesh_inspect")
    gate = graph.add("ai_validate", recovery_points={"recheck": comparison.id},
                     report_checks=[{"field": "report.size", "equals": "secondary.size", "repair": "recheck"}])
    graph.connect(primary.id, "report", gate.id, "report")
    graph.connect(comparison.id, "report", gate.id, "secondary")
    validate_recovery_points(graph, gate)
    answers = iter(["{}", '{"status":"needs_evidence","findings":["目视复核"],"repair":"recheck"}'])
    providers = Executor(graph, APIConfig(), ".", demo=False).providers
    monkeypatch.setattr(providers, "prompt", lambda *args: next(answers))
    result = stage_verdict(gate, {"report": {"size": 4}, "secondary": secondary}, providers, False, graph)["validation"]
    assert result["passed"] is passes
    assert result["ai_review"]["findings"] == ["目视复核"]
    assert result["report_checks"][0]["missing"] is (not secondary)
    assert result["repair_node"] == (None if passes else comparison.id)


@pytest.mark.parametrize("counts, expected, limit, adaptive, stop", [
    ([9, 7, 5, 3, 0], 5, 3, True, "校验通过"),
    ([9, 7, 5, 5, 0], 4, 3, True, "未检测到持续改善"),
    ([9, 7, 8, 0], 3, 3, True, "未检测到持续改善"),
    ([9, 7, 8, 0], 3, 5, False, "未检测到持续改善"),
    ([9, 8, 7, 6, 5, 0], 5, 3, True, "已达到最大校验轮数"),
    ([10, 9, 8, 7, 6, 5, 4, 3, 0], 8, 8, True, "已达到最大校验轮数"),
])
def test_repair_round_limits_and_measured_progress(tmp_path, monkeypatch, counts, expected, limit, adaptive, stop):
    from asset_factory import engine

    source = tmp_path / "panel.obj"
    source.write_text("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
    graph = Graph()
    model = graph.add("mesh_import", file=str(source))
    inspection = graph.add("mesh_inspect")
    check = graph.add("ai_validate", instruction="Check the surface.", continue_on_progress=adaptive,
                      retry_attempts=limit, recovery_points={"repair": inspection.id},
                      report_checks=[{"field": "report.passed", "value": True, "repair": "repair"}],
                      offline_verdict={"status": "pass", "findings": [], "repair": ""})
    graph.connect(model.id, "model", inspection.id, "model")
    graph.connect(inspection.id, "report", check.id, "report")
    native = engine.run_base_tool
    seen = []

    def report(kind, inputs, parameters, folder, **kwargs):
        if kind != inspection.kind:
            return native(kind, inputs, parameters, folder, **kwargs)
        defects = counts[len(seen)]
        seen.append(defects)
        return {"report": {"passed": defects == 0,
                           "issue_counts": {"self_intersecting_faces": defects} if defects else {}}}

    monkeypatch.setattr(engine, "run_base_tool", report)
    executor = Executor(graph, APIConfig(), tmp_path / "runs", demo=True)
    if counts[expected - 1] == 0:
        results, _ = executor.run()
        loop = results[check.id]["validation_loop"]
        assert loop["stop_reason"] == "校验通过"
    else:
        with pytest.raises(ValueError, match=stop):
            executor.run()
        loop = json.loads((executor.run_dir / check.id / "result.json").read_text())["validation_loop"]
        assert not (executor.run_dir / "end").exists()
    assert seen == counts[:expected]
    assert len(loop["attempts"]) == expected
    if expected > 3:
        assert loop["attempts"][2]["strategy_assessment"] == "原生指标改善且无新增问题"
        previous = json.loads((executor.run_dir / check.id / "attempt_04" / "previous_validation.json").read_text())
        assert [item["number"] for item in previous["recent_attempts"]] == [1, 2, 3]


def test_skill_mount_and_library_document_reach_provider_and_inspector(tmp_path, monkeypatch, qt_app):
    skill = tmp_path / "SKILL.md"
    skill.write_text("# 版片技能\n测量当前折返截面。")
    rule = tmp_path / "rules.md"
    rule.write_text("# 当前要求\n保留真正穿衣开口。")
    graph = Graph()
    document = graph.add("agent_skill", file=str(rule))
    planner = graph.add("ai_recognize", instruction="当前工序使用厘米。", skill_files=[str(skill)],
                        outputs={"accepted": "boolean"})
    graph.connect(document.id, "document", planner.id, "document")
    project = tmp_path / "cloth.ozoo"
    graph.save(project)
    saved = next(item for item in json.loads(project.read_text())["nodes"] if item["id"] == planner.id)
    assert saved["params"]["skill_files"] == ["SKILL.md"]
    graph = Graph.load(project)
    inspector = Inspector()
    inspector.show_node(graph.nodes[planner.id], graph)
    assert inspector.prompt_preview.toPlainText() == "当前工序使用厘米。"
    assert "测量当前折返截面" in inspector.context_preview.toPlainText()
    assert "保留真正穿衣开口" in inspector.context_preview.toPlainText()
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path / "runs", demo=False)

    def prompt(params, text, _images):
        assert params["instruction"].startswith(inspector.prompt_preview.toPlainText())
        assert json.loads(text)["markdown"] == inspector.context_preview.toPlainText()
        return '{"accepted": true}'

    monkeypatch.setattr(executor.providers, "prompt", prompt)
    results, _ = executor.run([planner.id])
    assert results[planner.id]["accepted"]

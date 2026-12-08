"""Evidence-based stage validation and bounded repair scopes."""
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from .ai_cap import _bounded, _file_digest
from .personal_paths import is_absolute_path
from .recognition import document_context, parse_outputs

VERDICT_FIELDS = {"status": "text", "findings": "array", "repair": "text"}
REPORT_PORTS = ("report", "secondary", "provenance", "construction")
REVIEW_AFTER_ATTEMPT = 3
NORMAL_RETRY_ATTEMPTS = 5
MAX_RETRY_ATTEMPTS = 8
PREVIOUS_VALIDATION = "previous_validation"
MISSING = object()


def repair_measurements(reports, checks):
    """Read comparable defect counts from native reports, independent of AI prose."""
    numbers = {}
    measured = []
    for port, report in reports.items():
        metrics = report.get("repair_metrics", report.get("issue_counts", {}))
        if not isinstance(metrics, dict):
            metrics = {}
        if "repair_metrics" in report or "issue_counts" in report:
            measured.append(f"{port}.{'repair_metrics' if 'repair_metrics' in report else 'issue_counts'}")
        for name, value in metrics.items():
            if type(value) in (int, float) and isfinite(value) and value >= 0:
                numbers[f"{port}.{name}"] = value
        for actual, expected in (("component_count", "expected_components"),
                                 ("boundary_loop_count", "expected_boundary_loops")):
            if type(report.get(actual)) is int and type(report.get(expected)) is int and report[expected] >= 0:
                measured.append(f"{port}.{actual}")
                numbers[f"{port}.{actual}"] = abs(report[actual] - report[expected])
        if "bad_face_count" in report and "allowed_bad_faces" in report:
            measured.append(f"{port}.bad_faces")
            numbers[f"{port}.bad_faces"] = max(0, report["bad_face_count"] - report["allowed_bad_faces"])
    blocked = [f"{port}.passed" for port, report in reports.items() if report.get("passed") is False]
    blocked.extend(check["field"] for check in checks if not check["passed"])
    return {"numbers": numbers, "measured": measured, "blocked": sorted(set(blocked))}


def measured_progress(previous, current):
    if not previous or not current:
        return False
    if (set(previous["measured"]) != set(current["measured"])
            or not set(current["blocked"]).issubset(previous["blocked"])):
        return False
    before, after = previous["numbers"], current["numbers"]
    keys = before.keys() | after.keys()
    deltas = [before.get(key, 0) - after.get(key, 0) for key in keys]
    return all(delta >= 0 for delta in deltas) and any(delta > 1e-6 for delta in deltas)


class StageValidationFailed(ValueError):
    def __init__(self, node, result):
        self.result = result
        verdict = result["validation"]
        reason = verdict["findings"][0] if verdict["findings"] else verdict["status"]
        if not verdict["native_failures"] and verdict.get("repair_key"):
            reason = f"{verdict['status']}，建议回到「{verdict['repair_key']}」"
        if loop := result.get("validation_loop"):
            reason = f"{loop['stop_reason']} · {reason}"
        super().__init__(f"{node.name} · {reason}")


def validate_recovery_points(graph, node, attempts=None):
    points = node.params["recovery_points"]
    attempts = node.params["retry_attempts"] if attempts is None else attempts
    if type(attempts) is not int or not 1 <= attempts <= MAX_RETRY_ATTEMPTS:
        raise ValueError(f"{node.name}: 最大校验轮数须为 1–{MAX_RETRY_ATTEMPTS} 的整数")
    if type(node.params["continue_on_progress"]) is not bool:
        raise ValueError(f"{node.name}: 持续改善时继续须为布尔值")
    if node.params["continue_on_progress"] and attempts < 2:
        raise ValueError(f"{node.name}: 改善续跑至少需要两轮实测以比较差异")
    if attempts > NORMAL_RETRY_ATTEMPTS and not node.params["continue_on_progress"]:
        raise ValueError(f"{node.name}: 超过 {NORMAL_RETRY_ATTEMPTS} 轮须启用实测改善续跑")
    if not isinstance(points, dict) or len(points) > 16:
        raise ValueError(f"{node.name}: 修复候选须为最多 16 项的 JSON 对象")
    if (attempts > 1 or node.params["continue_on_progress"]) and not points:
        raise ValueError(f"{node.name}: 开启校验重试后需指定至少一个修复入口")
    ancestors = set(graph.order([node.id])) - {node.id}
    for key, target in points.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(target, str) or target not in ancestors:
            raise ValueError(f"{node.name}: 修复候选必须指向当前校验的上游节点")
    checks = node.params["report_checks"]
    if not isinstance(checks, list) or len(checks) > 32:
        raise ValueError(f"{node.name}: 报告硬检查须为最多 32 项的 JSON 数组")
    connected = {edge.input for edge in graph.edges if edge.target == node.id}
    for check in checks:
        if (not isinstance(check, dict) or set(check) not in (
            {"field", "value", "repair"}, {"field", "equals", "repair"}
        ) or not isinstance(check["repair"], str) or (check["repair"] and check["repair"] not in points)):
            raise ValueError(f"{node.name}: 硬检查需要字段、预期值或对照字段，以及有效的修复入口")
        for path in (check["field"], *([check["equals"]] if "equals" in check else [])):
            parts = path.split(".") if isinstance(path, str) else []
            if (len(parts) < 2 or parts[0] not in REPORT_PORTS or parts[0] not in connected or not all(parts)):
                raise ValueError(f"{node.name}: 硬检查字段必须来自已连接的报告")


@dataclass(frozen=True)
class ValidationLoop:
    gate: str
    limit: int
    members: tuple
    retries: dict
    external: tuple
    relays: tuple

    def owned(self, controller):
        return (*self.members, self.gate, *self.relays) if self.gate != controller else self.members


def execution_with_validation_loops(graph, targets=None, pinned=()):
    from .foreach import execution_plan, validation_routes
    from .graph import BOUNDARY_KINDS

    requested = None if targets is None else list(targets)
    stop_at = requested[0] if requested and len(requested) == 1 else None
    order, foreach = execution_plan(graph, requested, pinned, stop_at=stop_at)
    routes = validation_routes(graph)
    explicit = {controller: source for controller, (source, _) in routes.items()}
    if len(explicit) != len(set(explicit.values())):
        raise ValueError("每个校验节点只能连接一个 ForEach 校验循环")
    for controller, gate in explicit.items():
        if graph.nodes[gate].kind != "ai_validate":
            raise ValueError("ForEach 的校验输入需要连接 AI 阶段校验的 validation")
        if any((e.target == controller and e.input == "array") or
               (e.source == controller and e.output in {"array_element", "array_index"}) for e in graph.edges):
            raise ValueError("ForEach 校验模式使用 Loop Body、校验结果与 Completed，资产数组模式请使用独立节点")
    gates = {**{node.id: node.id for node in graph.nodes.values() if node.kind == "ai_validate"
                and (node.params["retry_attempts"] != 1 or node.params["continue_on_progress"])
                and node.id not in explicit.values()}, **explicit}
    if not gates:
        return order, foreach, {}

    _, all_foreach = execution_plan(graph, pinned=pinned)
    topological = graph.order(pinned=pinned)
    foreach_owners = {nid: loop for loop, members in all_foreach.items() for nid in members}
    dependencies = {nid: graph.dependencies(nid, pinned) for nid in graph.nodes}
    loops, owners = {}, {}
    for controller, gate_id in gates.items():
        gate = graph.nodes[gate_id]
        limit = gate.params["retry_attempts"]
        if controller != gate_id:
            count = graph.nodes[controller].params["count"]
            if type(count) is not int or not 0 <= count <= MAX_RETRY_ATTEMPTS:
                raise ValueError(f"{graph.nodes[controller].name}: 校验次数须为 0–{MAX_RETRY_ATTEMPTS} 的整数")
            limit = count or 3
        validate_recovery_points(graph, gate, limit)
        ancestors = {nid for nid in graph.order([gate.id], pinned)
                     if nid not in {gate.id, controller} and graph.nodes[nid].kind not in BOUNDARY_KINDS}
        retries, all_members = {}, set()
        for key, entry in gate.params["recovery_points"].items():
            if entry not in ancestors:
                raise ValueError(f"{gate.name}: 修复入口「{key}」无法在当前执行范围内到达")
            path = {entry}
            for nid in topological:
                if nid in ancestors and path.intersection(dependencies[nid]):
                    path.add(nid)
            retries[key] = frozenset(path)
            all_members.update(path)
        if controller != gate_id:
            entries = {e.target for e in graph.edges if e.source == controller and e.output == "exec"}
            if entries - (ancestors | {gate_id}):
                raise ValueError(f"{gate.name}: ForEach 的 Loop Body 应连接通向当前校验的入口")
            body = entries - {gate_id}
            for nid in topological:
                if nid in ancestors and body.intersection(dependencies[nid]):
                    body.add(nid)
            if entries and all_members - body:
                raise ValueError(f"{gate.name}: 修复入口应位于 ForEach 的 Loop Body 内")
            all_members.update(body)
        if controller != gate_id and foreach_owners.get(controller) != foreach_owners.get(gate_id):
            raise ValueError(f"{gate.name}: ForEach 与校验节点必须属于同一个外层循环")
        relays = routes.get(controller, (None, ()))[1]
        controlled = all_members | {gate_id, *relays} if controller != gate_id else all_members
        for nid in controlled:
            member = graph.nodes[nid]
            if ((nid != gate_id and member.kind in {"foreach", "foreach_manager", "ai_validate"})
                    or foreach_owners.get(nid) != foreach_owners.get(gate.id)):
                raise ValueError(f"{gate.name}: 修复入口必须位于同一阶段和循环体内（{member.name}）")
            if member.ai_cap and member.ai_cap["frozen"]:
                raise ValueError(f"{gate.name}: 请取消修复节点 {member.name} 的固定 AI 输入")
            if nid in owners:
                raise ValueError(f"{gate.name}: {member.name} 已属于另一校验循环")
            owners[nid] = controller
        members = tuple(nid for nid in topological if nid in all_members)
        external = tuple(dict.fromkeys(dep for nid in (*members, gate_id, controller) for dep in dependencies[nid]
                                       if dep not in controlled and dep not in {controller, gate_id}))
        loops[controller] = ValidationLoop(gate_id, limit, members, retries, external, relays)

    # A dependency from a candidate is satisfied by its supervisor. Check that
    # sealing the scopes has not made two otherwise acyclic stages wait on each other.
    visited, visiting = set(), set()

    def visit(nid):
        nid = owners.get(nid, nid)
        if nid in visiting:
            raise ValueError(f"{graph.nodes[nid].name}: 校验循环与外部依赖形成回路")
        if nid in visited:
            return
        visiting.add(nid)
        for dep in loops[nid].external if nid in loops else dependencies[nid]:
            visit(dep)
        visiting.remove(nid)
        visited.add(nid)

    for controller in gates:
        visit(controller)
    if stop_at in owners:
        controller = owners[stop_at]
        if stop_at in loops[controller].members:
            # A direct request for a candidate stops before its review gate.
            del loops[controller]
            owners = {nid: owner for nid, owner in owners.items() if owner != controller}
    if requested is not None:
        while True:
            included = set(order)
            related = dict.fromkeys(owners.get(nid, nid) for nid in order)
            missing = list(dict.fromkeys(nid for controller in related if controller in loops
                                         for nid in (controller, *loops[controller].owned(controller)) if nid not in included))
            if not missing:
                break
            requested.extend(missing)
            order, foreach = execution_plan(graph, requested, pinned, stop_at=stop_at)
    return order, foreach, {nid: loops[nid] for nid in order if nid in loops}


def evidence_fingerprint(values, run_dir):
    roots = (run_dir, run_dir.resolve())

    def stable(value):
        if isinstance(value, dict):
            return {key: stable(item) for key, item in value.items() if key not in ("billing", "ai_cap")}
        if isinstance(value, (list, tuple)):
            return [stable(item) for item in value]
        path = Path(value) if is_absolute_path(value) else None
        if path is not None and any(root in path.parents for root in roots):
            return {"sha256": _file_digest(path)} if path.is_file() else {"output": path.name}
        return value

    return json.dumps(stable(values), sort_keys=True, ensure_ascii=False)


def _field(reports, path):
    value = reports
    for key in path.split("."):
        value = value.get(key, MISSING) if isinstance(value, dict) else MISSING
    return value


def _report_checks(checks, reports):
    results = []
    for check in checks:
        actual = _field(reports, check["field"])
        expected = _field(reports, check["equals"]) if "equals" in check else check["value"]
        present = actual is not MISSING and expected is not MISSING
        passed = present and type(actual) is type(expected) and actual == expected
        results.append({**check, "passed": passed, "missing": not present})
    return results


def _parse_verdict(value, points):
    verdict = parse_outputs(value, VERDICT_FIELDS)
    if (verdict["status"] not in {"pass", "fail", "needs_evidence"}
        or any(not isinstance(item, str) or not item.strip() for item in verdict["findings"])
        or verdict["repair"] and verdict["repair"] not in points):
        raise ValueError("AI 校验状态、结论或修复候选无效")
    return verdict


def stage_verdict(node, inputs, providers, demo, graph):
    params = node.params
    points = params["recovery_points"]
    reports = {key: inputs[key] for key in REPORT_PORTS if key in inputs}
    if any(not isinstance(report, dict) for report in reports.values()):
        raise ValueError(f"{node.name}: 校验报告必须为对象")
    evidence = {key: _bounded(report) for key, report in reports.items()}
    for key, report in reports.items():
        for field in ("coordinates", "largest_components", "boundary_geometry", "component_seeds", "face_shape_counts",
                      "component_count", "expected_components", "boundary_loop_count", "expected_boundary_loops",
                      "issue_counts", "passed", "seams", "history", "max_displacement",
                      "distance_limit", "minimum_pairs", "method", "face_count", "bad_face_count", "allowed_bad_faces",
                      "edge_ratio_p95", "min_angle_p05_deg", "repair_attempted", "repair_applied", "before_bad_faces",
                      "stage_errors", "branches", "opening_center_offsets_cm", "attachment_required", "repair_metrics"):
            if field in report:
                evidence[key][field] = report[field]
        if "source_components" in report:
            evidence[key]["source_components"] = [
                {**component,
                 "source_face_ranges": component["source_face_ranges"][:12],
                 "range_count": len(component["source_face_ranges"])}
                for component in report["source_components"][:32]
            ]
    checks = _report_checks(params["report_checks"], reports)
    request = {
        "requirements": params["instruction"],
        "rules": document_context(inputs),
        "context": inputs.get("text", ""),
        "reports": evidence,
        "recovery_choices": {key: graph.nodes[nid].name for key, nid in points.items()},
    }
    if checks:
        request["hard_checks"] = checks
    if PREVIOUS_VALIDATION in inputs:
        request[PREVIOUS_VALIDATION] = inputs[PREVIOUS_VALIDATION]
    if demo:
        if params["offline_verdict"] is None:
            raise ValueError(f"{node.name}: 请切换至 API 实时，或配置离线校验样例")
        verdict = _parse_verdict(params["offline_verdict"], points)
    else:
        instruction = (
            'Evaluate only the supplied facts against this stage’s requirements, in Chinese. Return exactly '
            'one JSON object with exactly three keys, for example {"status":"pass","findings":["说明"],"repair":""}. '
            'Use status pass, fail or needs_evidence. Findings must be an array of short strings with evidence. '
            'Set repair to exactly one key from recovery_choices or an empty string. '
            'A native report with passed=false must fail. Mark missing evidence explicitly. '
            'Do not invent measurements, mesh IDs, or additional actions.'
        )
        if checks:
            instruction += (' Explain the supplied hard_checks and report qualitative or missing evidence as advice. '
                            'Do not import requirements from other branches.')
        if PREVIOUS_VALIDATION in inputs:
            instruction += ' Use previous_validation as repair history and judge only the current evidence for release.'
        for attempt in range(2):
            reply = providers.prompt({**params, "instruction": instruction, "max_tokens": 4096, "json_output": True},
                                     json.dumps(request, ensure_ascii=False), inputs.get("images", []))
            try:
                verdict = _parse_verdict(json.loads(reply), points)
                break
            except ValueError as exc:
                instruction += ' Correct the response format. Do not include extra fields or nested finding objects.'
                if attempt == 1:
                    if not checks:
                        raise ValueError(f"{node.name}: AI 校验两次返回的 JSON 均不符合定义") from exc
                    verdict = {"status": "unavailable", "findings": ["AI 校验两次返回的 JSON 均不符合定义。"], "repair": ""}
    status, findings, repair = verdict["status"], verdict["findings"], verdict["repair"]
    if checks:
        failures = [check for check in checks if not check["passed"]]
        status = "fail" if failures else "pass"
        repair = failures[0]["repair"] if failures else ""
        findings = [f"{check['field']} {'缺少报告证据' if check['missing'] else '未通过报告硬检查'}。" for check in failures]
        if not failures:
            findings = [f"{len(checks)} 项报告硬检查通过。"]
    failed_reports = {key: report for key, report in reports.items() if report.get("passed") is False}
    native_failures = {
        key: {name: report[name] for name in ("issue_counts", "component_count", "expected_components", "boundary_loop_count",
                                               "expected_boundary_loops", "face_count", "bad_face_count", "allowed_bad_faces",
                                               "stage_errors") if name in report}
        for key, report in failed_reports.items()
    }
    if native_failures:
        status = "fail"
        native_findings = []
        for key, report in failed_reports.items():
            if isinstance(report.get("failure"), str):
                native_findings.append(f"{key} · {report['failure'][:2400]}")
            expected, actual = report.get("expected_components"), report.get("component_count")
            if type(expected) is int and expected >= 0 and actual != expected:
                native_findings.append(f"{key} 的连通块数量为 {actual}，预期 {expected}。")
            expected_loops = report.get("expected_boundary_loops")
            actual_loops = report.get("boundary_loop_count")
            if type(expected_loops) is int and expected_loops >= 0 and actual_loops != expected_loops:
                native_findings.append(f"{key} 的自由边界数为 {actual_loops}，预期 {expected_loops}。")
            for issue, count in report.get("issue_counts", {}).items():
                native_findings.append(f"{key} 的 {issue} 数量为 {count}。")
            for stage, error in report.get("stage_errors", {}).items():
                native_findings.append(f"{stage} · {error}")
            if "bad_face_count" in report:
                native_findings.append(f"{key} 领区异常面为 {report['bad_face_count']}，允许 {report['allowed_bad_faces']}。"
                                       if report["face_count"] else f"{key} 的领区没有可检查的面。")
        findings = [*(native_findings or [f"原生检查未通过（{', '.join(native_failures)}）。"]), *findings]
    if status != "pass" and not checks and params["retry_attempts"] == 1:
        repair = repair or next(iter(points), "")
    elif status == "pass":
        repair = ""
    return {"validation": {"status": status, "passed": status == "pass", "findings": findings,
                           **({"report_checks": checks, "ai_review": verdict} if checks else {}),
                           "native_failures": native_failures, "repair_key": repair,
                           "repair_measurements": repair_measurements(reports, checks),
                           "repair_node": points.get(repair), "verify_node": node.id}}

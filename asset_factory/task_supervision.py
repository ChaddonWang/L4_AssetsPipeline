"""Opt-in replanning and reusable checkpoints for a single pipeline run."""
from collections import defaultdict, deque
import json
from threading import Lock

from .api_profiles import resolve_profile
from .recognition import recognize, skill_context
from .stage_validation import MAX_RETRY_ATTEMPTS, REPORT_PORTS


class PlanRejected(ValueError):
    def __init__(self, node, result):
        self.result = result
        super().__init__(f"{node.name} · {result['report']['failure']}")


def supervisor_for(graph):
    supervisors = [node for node in graph.nodes.values() if node.kind == "task_supervisor"]
    if not supervisors:
        return None
    if len(supervisors) > 1:
        raise ValueError("每个项目只能配置一个全局监督节点")
    node = supervisors[0]
    params = node.params
    planner = graph.nodes.get(params["planner"]) if isinstance(params["planner"], str) else None
    if not planner or planner.kind != "ai_recognize" or planner.ai_cap:
        raise ValueError(f"{node.name}: 请指定专用的 AI 任务规划节点")
    fields = params["revisable"]
    if (not isinstance(fields, list) or not fields or any(not isinstance(key, str) for key in fields)
            or len(fields) != len(set(fields)) or set(fields) - planner.params["outputs"].keys()
            or "revision_reason" in fields):
        raise ValueError(f"{node.name}: 可修订字段必须是任务规划的有效输出")
    limit = params["max_revisions"]
    if type(limit) is not int or not 1 <= limit < MAX_RETRY_ATTEMPTS:
        raise ValueError(f"{node.name}: 最大修订次数须为 1–{MAX_RETRY_ATTEMPTS - 1}")
    if not isinstance(params["retained_field"], str):
        raise ValueError(f"{node.name}: 保留证据字段必须是文本")
    if params["retained_field"]:
        inputs = {edge.input: edge for edge in graph.edges if edge.target == node.id and not edge.is_execution}
        if ("report" not in inputs or any(
            port not in inputs or inputs[port].source != planner.id or inputs[port].output not in fields
            for port in ("required", "requested")
        )):
            raise ValueError(f"{node.name}: 请连接原生报告及任务规划的可修订需求和对象列表")
    return node


def evidence_check(node, inputs):
    field = node.params["retained_field"]
    if not field:
        return {"report": {"passed": True}}
    report = inputs["report"]
    required, requested = inputs["required"], inputs["requested"]
    retained = report.get(field)
    if (type(required) is not bool or type(retained) is not list or type(requested) is not list or
            any(type(item) not in (int, str) for item in retained + requested)):
        raise ValueError(f"{node.name}: 验收证据缺少可识别的对象 ID 或布尔需求")
    missing = list(dict.fromkeys(item for item in requested if item not in retained))
    passed = not required or (len(set(requested)) >= 2 and not missing)
    evidence = {"passed": passed, "required": required, "report_field": field,
                "requested": requested, "retained": retained, "missing": missing,
                "repair_metrics": {"missing_objects": len(missing) if required else 0}}
    if not passed:
        evidence["failure"] = (f"计划连接对象 {requested}，原生报告保留 {retained}，"
                               f"缺失 {missing}；连接须有两个经确认的保留对象")
    return {"report": evidence}


class TaskSupervision:
    def __init__(self, node, graph, run_dir, log):
        self.node = node
        self.planner = graph.nodes[node.params["planner"]]
        self.graph = graph
        self.run_dir = run_dir
        self.directory = run_dir / "supervision"
        self.directory.mkdir()
        self.log = log
        self.revision = 0
        self.executed = set()
        self.actions = []
        self.locations = {}
        self.history = {}
        self._plans = set()
        self._lock = Lock()

    def folder(self, node_id):
        if not self.revision:
            return self.run_dir / node_id
        return self.directory / f"revision_{self.revision:02d}" / node_id

    def record(self, node_id, action, folder=None):
        with self._lock:
            if action == "execute":
                action = "rerun" if node_id in self.executed else "first"
                self.executed.add(node_id)
                self.locations[node_id] = str(folder.relative_to(self.run_dir))
            row = {"revision": self.revision, "node": node_id, "name": self.graph.nodes[node_id].name,
                   "action": action, **({"directory": self.locations[node_id]} if node_id in self.locations else {})}
            self.actions.append(row)
            self._save("node_actions.json", self.actions)
        labels = {"rerun": "重跑", "reused": "复用（已验收结果）", "first": "首次执行"}
        if action != "first" or self.revision:
            self.log(f"监督 · {labels[action]} · {row['name']}")

    def _save(self, name, data):
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def feedback(self, failed, results, blocked, skipped, checks):
        graph = self.graph
        failures = []
        for nid in failed:
            folder = self.folder(nid)
            failure = json.loads((folder / "failure.json").read_text(encoding="utf-8"))
            gate = failure.get("validation", {}).get("verify_node", nid)
            reports = {}
            for edge in graph.edges:
                if edge.target == gate and edge.input in REPORT_PORTS:
                    report = results.get(edge.source, {}).get(edge.output)
                    if isinstance(report, dict):
                        reports[f"input.{edge.input}"] = report
            for path in sorted(folder.glob("attempt_*/*/result.json")):
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value.get("report"), dict):
                    reports[path.relative_to(self.run_dir).as_posix()] = value["report"]
            failures.append({"node": nid, "name": graph.nodes[nid].name,
                             "evidence": failure, "native_reports": reports})
        plan = results.get(self.planner.id, {})
        feedback = {"run": self.run_dir.name, "revision": self.revision,
                    "previous_plan": {key: plan[key] for key in self.planner.params["outputs"] if key in plan},
                    "revisable_fields": self.node.params["revisable"], "failures": failures,
                    "validated_checkpoints": [
                        {"node": nid, "name": graph.nodes[nid].name, "directory": self.locations.get(nid)}
                        for nid in results if nid in checks and results[nid].get("validation", {}).get("passed")
                    ],
                    "completed_nodes": [{"node": nid, "name": graph.nodes[nid].name} for nid in results],
                    "blocked_nodes": [{"node": nid, "name": graph.nodes[nid].name} for nid in sorted(blocked)],
                    "skipped_nodes": [{"node": nid, "name": graph.nodes[nid].name} for nid in sorted(skipped - blocked)]}
        self._save(f"failure_{self.revision:02d}.json", feedback)
        return feedback

    def replan(self, feedback, results, providers, demo):
        if self.revision >= self.node.params["max_revisions"]:
            raise ValueError("全局监督已达到计划修订上限")
        if demo:
            raise ValueError("AI 任务规划修订需要 API 实时模式")
        planner = self.planner
        fields = tuple(self.node.params["revisable"])
        before = results[planner.id]
        params = resolve_profile(planner.kind, self.graph.resolved_parameters(planner), providers.config)
        params = {**params, "outputs": {**{key: params["outputs"][key] for key in fields}, "revision_reason": "text"},
                  "instruction": (params["instruction"] + "\n修订阶段。planning_feedback 是本轮完整失败证据。"
                                  "依据原生报告只修订允许字段，保留其他计划与验收约定，"
                                  "在 revision_reason 说明失败依据和本次修订。")}
        inputs = {**self.graph.inputs(planner.id, results),
                  "agent_skill_text": skill_context(params["skill_files"]),
                  "planning_feedback": feedback}
        providers.reset_billing()
        providers.config.key(params["provider"])
        proposal = recognize(params, inputs, providers, demo=False)
        providers.check()
        change = {key: proposal[key] for key in fields if proposal[key] != before[key]}
        plan_key = lambda plan: json.dumps({key: plan[key] for key in fields}, sort_keys=True)
        self._plans.add(plan_key(before))
        if not change or plan_key(proposal) in self._plans:
            raise ValueError("AI 任务规划未给出新的有效字段变更")
        after = {**before, **change, "billing": providers.billing}
        return after, change, proposal["revision_reason"]

    def accept(self, after, changes, reason, retained, invalidated):
        self.revision += 1
        self._save(f"revision_{self.revision:02d}/{self.planner.id}/result.json", after)
        self._save(f"revision_{self.revision:02d}/decision.json",
                   {"version": self.revision, "changes": changes, "reason": reason,
                    "reused_nodes": list(retained), "invalidated_nodes": sorted(invalidated)})
        self.record(self.planner.id, "execute", self.folder(self.planner.id))
        self.log(f"全局监督 · 原位续跑计划 v{self.revision + 1} · 修订 {', '.join(changes)}")
        for nid in retained:
            self.record(nid, "reused")


def affected_nodes(graph, planner, changed_fields, pinned, reviewers, owners):
    """Find consumers of changed ports, including implicit variables and control dependencies."""
    dirty = {edge.target for edge in graph.edges if edge.source == planner and edge.output in changed_fields
             and graph.active_edge(edge, pinned)}
    for node in graph.nodes.values():
        if node.kind == "variable_get" and node.id not in pinned:
            binding = graph.variable_binding(node)
            if binding["source"] == planner and binding["output"] in changed_fields:
                dirty.add(node.id)
    downstream = defaultdict(set)
    for nid in graph.nodes:
        for dependency in graph.dependencies(nid, pinned):
            downstream[dependency].add(nid)
        if nid in reviewers:
            downstream[nid].add(reviewers[nid])
        if nid in owners:
            downstream[nid].add(owners[nid])
    queue = deque(dirty)
    while queue:
        for target in downstream[queue.popleft()] - dirty:
            dirty.add(target)
            queue.append(target)
    return dirty

"""The control surface operates the live window on its Qt thread."""

import hashlib
import json
from copy import deepcopy
from uuid import uuid4

from . import operations  # noqa: F401 -- registers app and graph operations
from ..graph import Graph
from .registry import ControlError, OPERATIONS, command


class Workbench:
    def __init__(self, window):
        self.window = window
        self.reset()
        self.approvals = {}

    def reset(self):
        self.project_id = uuid4().hex
        self.force_next = set()
        self.focus = None
        self.runs = {}
        self.requests = {}
        self.active_run = None
        self.approvals = {}

    def catalog(self, access):
        return [
            op.spec(k)
            for k, op in OPERATIONS.items()
            if access == "write" or op.access == "read"
        ]

    @property
    def revision(self):
        data = json.dumps(
            self.window.graph.to_dict(), sort_keys=True, ensure_ascii=False
        )
        return hashlib.sha256((self.project_id + data).encode()).hexdigest()[:20]

    def call(self, name, args=None, access="write"):
        op = OPERATIONS.get(name)
        if op is None:
            raise ControlError("UNKNOWN_COMMAND", name)
        args = dict(args or {})
        if access == "read" and op.access != "read":
            raise ControlError("READ_ONLY", "当前客户端仅可读取")
        expected = args.pop("expected_revision", None) if op.access == "edit" else None
        if op.access == "edit":
            if not self.window.project_pages.available:
                raise ControlError("BUSY", "产线正在运行")
            self.window.commit(finish_input=True)
        if expected and expected != self.revision:
            raise ControlError("CONFLICT", "项目已改变，请重新读取当前版本")
        op.check(args)
        if op.transactional:
            data = self.edit([(name, args)])[0]
        else:
            data = op.handler(self, **args)
        return {"data": data, "project_id": self.project_id, "revision": self.revision}

    def edit(self, steps):
        graph = deepcopy(self.window.graph)
        results = []
        for name, args in steps:
            operation = OPERATIONS.get(name)
            if operation is None or not operation.transactional:
                raise ValueError(f"{name} 无法加入图事务")
            args = {
                k: (
                    results[int(v[1:])]
                    if isinstance(v, str) and v.startswith("$") and v[1:].isdigit()
                    else v
                )
                for k, v in args.items()
            }
            from ..personal_paths import check_file_values

            check_file_values(args)
            operation.check(args)
            results.append(operation.handler(graph, **args))
        # Revalidate dynamic ports and every original edge before committing to the UI.
        rebuilt = Graph.from_dict(graph.to_dict())
        if set(rebuilt.edges) != set(graph.edges):
            raise ValueError("改动将使已有连线失效，请先显式断开")
        w = self.window
        selected = getattr(w.inspector.node, "id", None)
        old_graph = w.graph
        w.graph = rebuilt
        try:
            w.reload_scene(selected)
            w.commit()
        except Exception:
            w.graph = old_graph
            w.reload_scene(selected)
            raise
        return results

    def approval(self, operation, payload, description):
        from PySide6.QtWidgets import QMessageBox

        key = (
            self.revision,
            operation,
            json.dumps(payload, sort_keys=True, ensure_ascii=False),
        )
        state = self.approvals.get(key)
        if state == "yes":
            del self.approvals[key]
            return
        if not state:
            dialog = QMessageBox(
                QMessageBox.Icon.Question,
                "确认工作台操作",
                description,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                self.window,
            )
            dialog.setDefaultButton(QMessageBox.StandardButton.No)
            self.approvals[key] = dialog

            def finished(result):
                if result == QMessageBox.StandardButton.Yes:
                    self.approvals[key] = "yes"
                else:
                    self.approvals.pop(key, None)
                dialog.deleteLater()

            dialog.finished.connect(finished)
            dialog.open()
        raise ControlError("CONFIRMATION_REQUIRED", "请在工作台确认后重试同一操作")

    def started(self, worker, targets):
        rid = uuid4().hex
        record = {
            "run_id": rid,
            "status": "running",
            "targets": targets or [],
            "nodes": {},
            "events": [],
        }
        self.runs[rid] = record
        self.active_run = rid

        def event(kind, **data):
            record["events"].append(
                {"seq": len(record["events"]) + 1, "kind": kind, **data}
            )

        def node(nid, state, result):
            record["nodes"][nid] = {"state": state, "result": result}
            event("node", node=nid, state=state)

        def finish(state, **details):
            record.update(status=state, **details)
            event(state, **details)

        worker.node_status.connect(node)
        worker.log.connect(
            lambda line: event("log", text=self.window.config.redact(line))
        )
        worker.completed.connect(lambda _, path: finish("done", directory=str(path)))
        worker.failed.connect(
            lambda msg, cancelled: finish(
                "cancelled" if cancelled else "failed", error=msg
            )
        )
        event("started")


@command("graph.apply", "edit")
def apply_graph(service, steps: list):
    """一次提交多步图操作。每步含 op 和 args，可用 $0 引用第一个操作返回的节点 ID。"""
    if not 1 <= len(steps) <= 256:
        raise ValueError("图事务需要 1–256 步")
    return service.edit([(step["op"], step.get("args", {})) for step in steps])

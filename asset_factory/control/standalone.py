from copy import deepcopy
from pathlib import Path
from threading import Event
from uuid import uuid4
from PySide6.QtCore import QThread, Signal
from ..base_tools import describe_base_tools, run_base_tool, validate_tool
from ..personal_paths import is_path_reference
from ..providers import Cancelled
from .registry import workspace_path, ControlError


class BaseWorker(QThread):
    node_status = Signal(str, str, object)
    log = Signal(str)
    completed = Signal(dict, str)
    failed = Signal(str, bool)

    def __init__(self, kind, inputs, params, folder, config):
        super().__init__()
        self.kind, self.inputs, self.params = kind, inputs, params
        self.folder, self.config = folder, config
        self.cancelled = Event()

    def run(self):
        try:
            self.folder.mkdir(parents=True)
            self.node_status.emit(self.kind, "running", {})
            data = run_base_tool(
                self.kind,
                self.inputs,
                self.params,
                self.folder,
                cancelled=self.cancelled,
                log=self.log.emit,
                nucleus_credentials=self.config.nucleus,
            )
            self.node_status.emit(self.kind, "done", data)
            self.completed.emit(data, str(self.folder))
        except Exception as exc:
            self.failed.emit(
                self.config.redact(str(exc)),
                self.cancelled.is_set() or isinstance(exc, Cancelled),
            )


def launch(s, kind, inputs, params):
    w = s.window
    if w.busy:
        raise ControlError("BUSY", "已有运行")
    if kind not in describe_base_tools():
        raise ValueError("未知 BaseTool")

    def check(value):
        if isinstance(value, dict):
            for v in value.values():
                check(v)
        elif isinstance(value, list):
            for v in value:
                check(v)
        elif (
            isinstance(value, str)
            and value
            and (is_path_reference(value) or value.startswith(("~", ".")) or Path(value).exists())
        ):
            workspace_path(value)

    check(inputs)
    check(params)
    from ..base_specs import GEOMETRY_TOOLS

    if kind not in GEOMETRY_TOOLS:
        validate_tool(kind, inputs, params)
    if kind == "write":
        s.approval(
            "base.run",
            [kind, inputs, params],
            "写出交付文件到 " + str(params.get("destination")),
        )
    worker = BaseWorker(
        kind,
        inputs,
        params,
        workspace_path(w.output_dir) / ("tool_" + uuid4().hex),
        deepcopy(w.config),
    )
    w.worker = worker
    worker.log.connect(w.log)
    worker.failed.connect(w.on_failed)
    worker.finished.connect(w.on_finished)
    w.set_running(True)
    s.started(worker, [kind])
    if w.assistant is not None:
        w.assistant.track_run(worker)
    worker.start()
    return {"run_id": s.active_run}

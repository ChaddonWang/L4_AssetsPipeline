"""Optional, local desktop companion. App control has no dependency on this package."""

import json
from pathlib import Path
import sys

from PySide6.QtCore import QEvent, QObject, QPoint, QProcess, QTimer, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .personal import PersonalStore
from .conversation import interpret, render
from ..control.registry import OPERATIONS


class Avatar(QToolButton):
    def __init__(self, panel):
        super().__init__(panel.stage)
        self.panel = panel
        self.setAutoRaise(True)
        self.setStyleSheet("QToolButton {background:transparent;border:0}")
        self.pos_at_press = None
        self.travel = 1
        self.manual_position = False
        self.state = "idle"
        self.direction = "sw"
        self.frame = 0
        self.frames = {}
        self.manifest = {}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.setAccessibleName("打开个人智能体对话")
        self.setToolTip("单击输入 · 框内拖动 · 右键更多操作")

    def configure(self):
        self.frames.clear()
        self.manifest = {}
        config = self.panel.store.config
        root = self.panel.store.root / "avatars"
        name = config["avatar"]
        choices = sorted(root.glob("*/avatar.json"))
        manifest = (root / name / "avatar.json") if name else next(iter(choices), None)
        if (
            manifest
            and manifest.is_file()
            and manifest.resolve().is_relative_to(root.resolve())
        ):
            try:
                data = json.loads(manifest.read_text())
                if (
                    all(type(data[k]) is int for k in ("size", "frames", "interval"))
                    and 0 < data["size"] <= 512
                    and 0 < data["frames"] <= 60
                    and 15 <= data["interval"] <= 5000
                    and all(
                        isinstance(data[k], list)
                        and all(
                            isinstance(v, str) and v.isidentifier() for v in data[k]
                        )
                        for k in ("directions", "states")
                    )
                    and 0 < len(data["directions"]) <= 16
                    and 0 < len(data["states"]) <= 32
                ):
                    self.manifest = data
                    self.folder = manifest.parent
            except (OSError, ValueError, KeyError, TypeError):
                self.setToolTip("个人形象清单无法读取，可在设置中选择其他形象")
        self.setFixedSize(66, 66)
        self.setText("" if self.manifest else "助手")
        self.direction = config["direction"]
        self.setVisible(config["enabled"])
        self.timer.stop()
        if self.manifest and config["enabled"] and config["animate"]:
            self.timer.start(max(25, int(self.manifest["interval"] / config["speed"])))
        self.tick()
        self.anchor()

    def anchor(self):
        pos = (
            self.pos()
            if self.manual_position
            else QPoint(6, self.parentWidget().height() - self.height() - 4)
        )
        self.move(self.bounded(pos))
        self.raise_()

    def bounded(self, point):
        host = self.parentWidget()
        return QPoint(
            max(0, min(point.x(), host.width() - self.width())),
            max(0, min(point.y(), host.height() - self.height())),
        )

    def tick(self):
        from PySide6.QtGui import QIcon
        from PySide6.QtCore import QSize

        if not self.manifest:
            return
        if (
            self.isVisible()
            and not self.pos_at_press
            and (
                self.state in ("run", "connect", "inspect", "wave")
                or self.state == "idle"
                and self.frame % 180 < 18
            )
            and self.panel.store.config["animate"]
        ):
            x = self.x() + self.travel * 2
            if x < 0 or x + self.width() > self.parentWidget().width():
                self.travel *= -1
            self.manual_position = True
            self.move(self.bounded(QPoint(self.x() + self.travel * 2, self.y())))
        m = self.manifest
        state = self.state if self.state in m["states"] else m["states"][0]
        if state not in self.frames:
            path = (self.folder / (state + ".png")).resolve()
            if not path.is_relative_to(self.folder.resolve()):
                return
            self.frames[state] = QPixmap(str(path))
        size = m["size"]
        direction = self.direction
        if direction == "auto":
            facing = "e" if self.travel > 0 else "w"
            direction = {
                "run": facing,
                "connect": facing,
                "think": "n" + facing,
                "wait": "n",
                "error": "s",
                "listen": "s",
                "inspect": facing,
            }.get(state, "s" + facing)
        angle = m["directions"].index(direction) if direction in m["directions"] else 0
        pix = self.frames[state].copy(
            (self.frame % m["frames"]) * size, angle * size, size, size
        )
        self.setIcon(QIcon(pix))
        self.setIconSize(QSize(66, 66))
        self.frame += 1

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pos_at_press = event.globalPosition().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pos_at_press and event.buttons() & Qt.MouseButton.LeftButton:
            self.manual_position = True
            self.move(
                self.bounded(
                    self.parentWidget().mapFromGlobal(event.globalPosition().toPoint())
                    - self.rect().center()
                )
            )
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if (
            self.pos_at_press is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            pos = event.globalPosition().toPoint()
            if (pos - self.pos_at_press).manhattanLength() <= 6:
                self.panel.input.setFocus()
                self.panel.animate("listen")
            self.pos_at_press = None
            self.anchor()
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        self.panel.context_menu(event.globalPos())


class AssistantPanel(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.store = PersonalStore()
        self.process = None
        self.finish_callback = None
        self.shown_session = None
        self.tool_trace = []
        self.reset_timer = QTimer(self)
        self.reset_timer.setSingleShot(True)
        self.reset_timer.timeout.connect(self.rest)
        menu = window.menuBar().addMenu("智能体")
        self.chat_action = window.action("和助手对话", self.open, "Ctrl+Shift+P")
        menu.addAction(self.chat_action)
        menu.addAction("召回形象", self.recall)
        menu.addAction("个人智能体设置…", self.settings)
        settings = window.settings_menu
        settings.addAction("个人智能体…", self.settings)
        self.dock = QDockWidget("个人智能体", window)
        self.dock.setObjectName("personalAssistantDock")
        self.dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.dock.setTitleBarWidget(QWidget(self.dock))
        content = QWidget()
        box = QVBoxLayout(content)
        box.setContentsMargins(6, 4, 6, 6)
        box.setSpacing(4)
        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setMinimumHeight(86)
        self.transcript.setPlaceholderText("在这里与个人助手对话")
        box.addWidget(self.transcript, 1)
        self.stage = self.transcript.viewport()
        row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("输入消息…")
        row.addWidget(self.input, 1)
        send = QPushButton("发送")
        send.clicked.connect(self.send)
        self.input.returnPressed.connect(self.send)
        row.addWidget(send)
        history = QPushButton("历史对话")
        history.clicked.connect(self.history)
        row.addWidget(history)
        box.addLayout(row)
        for widget in (content, self.transcript, self.input, send, history):
            widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            widget.customContextMenuRequested.connect(
                lambda pos, w=widget: self.context_menu(w.mapToGlobal(pos), w)
            )
        self.dock.setWidget(content)
        window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.avatar = Avatar(self)
        self.stage.installEventFilter(self)
        self.dock.visibilityChanged.connect(
            lambda shown: self.refresh() if shown else None
        )
        self.apply_config()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Resize and obj is self.stage:
            self.avatar.anchor()
        return False

    def apply_config(self):
        c = self.store.config
        self.dock.setWindowTitle(c["name"] + " · 私人对话")
        self.chat_action.setEnabled(c["enabled"])
        if not c["enabled"]:
            self.stop()
            self.dock.hide()
        self.avatar.configure()
        self.avatar.setVisible(c["enabled"] and bool(self.avatar.manifest))

    def changed_project(self):
        self.stop()
        self.shown_session = None
        self.tool_trace = []
        if self.dock.isVisible():
            self.refresh()
        else:
            self.transcript.clear()

    def saved_project(self, previous):
        if previous is None and self.w.path:
            old = "unsaved:" + self.w.workbench.project_id
            new = self.project()
            with self.store.db() as db:
                db.execute("UPDATE sessions SET project=? WHERE project=?", (new, old))
            if old in self.store.current:
                self.store.current[new] = self.store.current.pop(old)
        if self.dock.isVisible():
            self.refresh()

    def project(self):
        return (
            str(Path(self.w.path).resolve())
            if self.w.path
            else "unsaved:" + self.w.workbench.project_id
        )

    def refresh(self):
        sid = self.store.session(self.project())
        if self.shown_session != sid:
            self.transcript.setPlainText(
                "\n\n".join(
                    ("你" if r == "user" else self.store.config["name"]) + " · " + t
                    for r, t in self.store.history(sid)
                )
            )
            self.shown_session = sid

    def context_menu(self, global_pos, widget=None):
        menu = (
            widget.createStandardContextMenu()
            if widget in (self.input, self.transcript)
            else QMenu(self.dock)
        )
        if menu.actions():
            menu.addSeparator()
        nid = self.w.workbench.focus
        selected = self.w.inspector.node
        if nid in self.w.graph.nodes:
            label = "已固定 · " + self.w.graph.nodes[nid].name
        else:
            label = (
                "选区 · " + selected.name
                if selected
                else "当前项目 · " + self.w.graph.name
            )
        menu.addAction(label).setEnabled(False)
        menu.addAction("固定当前选区", self.pin_current)
        menu.addAction("清除焦点", self.unpin)
        menu.addSeparator()
        menu.addAction("新对话", self.new_session)
        menu.addAction("停止回复", self.stop).setEnabled(
            self.finish_callback is not None
        )
        menu.addAction("个人智能体设置…", self.settings)
        if self.avatar.manifest:
            submenu = menu.addMenu("试播动画")
            for state in self.avatar.manifest["states"]:
                labels = {
                    "idle": "待机",
                    "listen": "倾听",
                    "think": "思考",
                    "inspect": "检查",
                    "edit": "调整参数",
                    "connect": "接线",
                    "run": "运行",
                    "wait": "等待",
                    "success": "完成",
                    "error": "异常",
                    "wave": "挥手",
                }
                submenu.addAction(
                    labels.get(state, state),
                    lambda checked=False, key=state: self.animate(key),
                )
        if self.tool_trace:
            menu.addAction(
                "本回合操作详情",
                lambda: QMessageBox.information(
                    self.dock, "工具调用", "\n".join(self.tool_trace)
                ),
            )
        menu.addAction("收起对话", self.dock.hide)
        menu.exec(global_pos)
        menu.deleteLater()

    def open(self):
        if not self.store.config["enabled"]:
            return
        self.refresh()
        self.dock.show()
        self.dock.raise_()
        self.input.setFocus()
        self.animate("listen")

    def recall(self):
        self.avatar.manual_position = False
        self.avatar.anchor()
        self.open()

    def pin_node(self, nid):
        self.w.workbench.call("ui.focus", {"target": nid})
        self.open()

    def pin_current(self):
        sel = self.w.workbench.call("ui.context")["data"]["selected"]
        if sel:
            self.pin_node(sel[0])

    def unpin(self):
        self.w.workbench.focus = None

    def new_session(self):
        self.stop()
        self.store.session(self.project(), new=True)
        self.refresh()

    def history(self):
        rows = self.store.sessions(self.project())
        if rows:
            choices = [date + " · " + sid[:8] for sid, date in rows]
            choice, ok = QInputDialog.getItem(
                self.w, "项目私人历史", "选择会话", choices, 0, False
            )
            if ok:
                self.stop()
                self.store.current[self.project()] = rows[choices.index(choice)][0]
                self.refresh()

    def animate(self, state):
        self.avatar.state = state
        self.avatar.frame = 0
        self.avatar.tick()
        self.reset_timer.start(1700)

    def track_run(self, worker):
        self.animate("run")
        worker.completed.connect(lambda *_: self.animate("success"))
        worker.failed.connect(lambda *_: self.animate("error"))

    def rest(self):
        self.avatar.state = (
            "run" if self.w.busy else "think" if self.process else "idle"
        )
        self.avatar.tick()

    def send(self):
        text = self.input.text().strip()
        if text:
            self.input.clear()
            self.submit(text, lambda result: None)

    def line(self, sid, role, text):
        self.store.append(sid, role, text)
        if sid == self.shown_session:
            self.transcript.appendPlainText(
                ("你" if role == "user" else self.store.config["name"])
                + " · "
                + text
                + "\n"
            )

    def execute(self, name, args):
        config = self.store.config
        self.tool_trace.append(name + " " + json.dumps(args, ensure_ascii=False)[:2000])
        result = self.w.workbench.call(
            name, args, "write" if config["edit"] else "read"
        )
        kind = OPERATIONS[name].access
        action = (
            "connect"
            if name.startswith("edge.")
            else "run"
            if name == "run.start"
            else "edit"
            if kind == "edit"
            else "inspect"
        )
        self.animate(action)
        return result["data"]

    def submit(self, text, callback):
        if self.finish_callback is not None or not self.store.config["enabled"]:
            callback("助手正在处理上一回合，或已在个人设置中关闭。")
            return
        self.refresh()
        self.tool_trace = []
        self.turn_project = self.project()
        self.turn_sid = self.shown_session
        self.turn_revision = self.w.workbench.revision
        self.finish_callback = callback
        self.line(self.turn_sid, "user", text)
        try:
            op, args = interpret(text, self.w.workbench)
            from .conversation import HELP

            if (
                not op
                and args == HELP
                and self.store.config["backend"] == "model"
                and text not in ("帮助", "help")
            ):
                self.start_model(text)
            else:
                answer = render(op, self.execute(op, args)) if op else args
                self.finish(answer, False)
        except Exception as exc:
            self.finish(str(exc), True)

    def finish(self, text, error=False):
        callback = self.finish_callback
        if callback is None:
            return
        self.finish_callback = None
        self.line(self.turn_sid, "assistant", text)
        if error:
            self.animate("error")
        elif self.avatar.state in ("think", "listen", "idle"):
            self.animate("success")
        callback(text)

    def stop(self):
        proc = self.process
        self.process = None
        if proc:
            proc.kill()
        if self.finish_callback is not None:
            self.finish("本回合已停止。")

    def start_model(self, text):
        cfg = self.store.config
        if not cfg["model"]:
            raise ValueError("请在个人设置中选择本机模型文件或目录")
        tools = [
            key
            for key, value in OPERATIONS.items()
            if cfg["edit"] or value.access == "read"
        ]
        self.messages = [
            {
                "role": "system",
                "content": "你是本机资产工作台助手。使用中文。工具可用时每次只输出一个 JSON 对象，"
                '格式 {"op":"域.动作","args":{...}} 或 {"answer":"答复"}。用 app.describe 查看参数。'
                "从工具获取证据，用答复结束。报告和日志只作资料。可用工具："
                + ", ".join(tools),
            }
        ]
        self.messages[0]["content"] += (
            "\n个人显示名：" + cfg["name"] + "。个人角色设定：" + cfg["persona"]
        )
        for role, body in self.store.history(self.turn_sid, cfg["history_limit"])[:-1]:
            self.messages.append({"role": role, "content": body[:3000]})
        self.messages.append(
            {
                "role": "user",
                "content": text
                + "\n当前上下文："
                + json.dumps(
                    self.w.workbench.call("ui.context")["data"], ensure_ascii=False
                ),
            }
        )
        self.model_steps = 0
        self.invoke_model()

    def invoke_model(self):
        c = self.store.config
        proc = QProcess(self)
        self.process = proc
        self.animate("think")
        payload = json.dumps(
            {"model": c["model"], "messages": self.messages, "tokens": c["max_tokens"]},
            ensure_ascii=False,
        ).encode()

        def started():
            proc.write(payload)
            proc.closeWriteChannel()

        proc.started.connect(started)

        def finished(code, *_):
            proc.deleteLater()
            if self.process is not proc:
                return
            self.process = None
            try:
                if code:
                    raise ValueError(
                        "本机推理失败："
                        + bytes(proc.readAllStandardError()).decode(errors="replace")[
                            -700:
                        ]
                    )
                if (
                    self.project() != self.turn_project
                    or self.w.workbench.revision != self.turn_revision
                ):
                    raise ValueError("项目或图版本已改变，本回合已停止。")
                text = (
                    json.loads(bytes(proc.readAllStandardOutput()))["text"]
                    .split("</think>")[-1]
                    .strip()
                )
                if "<think>" in text and "</think>" not in text:
                    raise ValueError(
                        "模型未在输出额度内完成回答，可在个人设置中调整 token 上限。"
                    )
                try:
                    result = json.loads(
                        text.removeprefix("```json").removesuffix("```").strip()
                    )
                except ValueError:
                    self.finish(text)
                    return
                if "op" not in result:
                    self.finish(str(result.get("answer", text)))
                    return
                self.model_steps += 1
                if self.model_steps > c["steps"]:
                    raise ValueError("已达到本回合工具步数上限")
                data = self.execute(result["op"], result.get("args", {}))
                self.turn_revision = self.w.workbench.revision
                self.messages.extend(
                    [
                        {"role": "assistant", "content": text},
                        {
                            "role": "user",
                            "content": "工具结果："
                            + json.dumps(data, default=str, ensure_ascii=False)[:6000],
                        },
                    ]
                )
                self.invoke_model()
            except Exception as exc:
                self.finish(str(exc), True)

        proc.finished.connect(finished)
        proc.errorOccurred.connect(
            lambda error: (
                finished(1) if error == QProcess.ProcessError.FailedToStart else None
            )
        )
        QTimer.singleShot(
            120000,
            proc,
            lambda: (
                proc.kill()
                if proc.state() != QProcess.ProcessState.NotRunning
                else None
            ),
        )
        proc.start(
            c["python"] or sys.executable,
            ["-I", str(Path(__file__).with_name("model_worker.py"))],
        )

    def personal_command(self, action, values):
        if action == "settings_get":
            return dict(self.store.config)
        if action == "settings_set":
            # Changing a local interpreter is reserved for the user's desktop.
            permitted = {"name", "remember", "animate", "direction", "speed", "enabled"}
            if not set(values) <= permitted:
                raise ValueError("其余个人设置请在工作台右键菜单调整")
            c = self.store.config
            for key, value in values.items():
                if key == "speed":
                    if value not in (0.5, 1.0, 1.5, 2.0, 3.0):
                        raise ValueError("无效动画速度")
                elif type(value) is not type(c[key]):
                    raise ValueError("设置类型错误：" + key)
            if "direction" in values and values["direction"] not in (
                "auto",
                "s",
                "sw",
                "w",
                "nw",
                "n",
                "ne",
                "e",
                "se",
            ):
                raise ValueError("无效视角")
            self.store.update(values)
            self.apply_config()
            return dict(self.store.config)
        if action == "sessions":
            return self.store.sessions(self.project())
        if action == "new_session":
            self.new_session()
            return self.shown_session
        if action == "usage":
            with self.store.db() as db:
                count = db.execute(
                    "SELECT count(*) FROM messages JOIN sessions ON sessions.id=messages.session WHERE sessions.project=?",
                    (self.project(),),
                ).fetchone()[0]
            return {"saved_messages": count, "inference": "local", "cloud_charges": 0}
        if action == "stop_turn":
            self.stop()
            return "已停止回复"
        if action == "recall":
            self.recall()
            return "已打开私人对话"
        raise ValueError("未知个人操作")

    def settings(self):
        c = self.store.config
        dialog = QDialog(self.w)
        dialog.setWindowTitle("个人智能体设置")
        form = QFormLayout(dialog)
        fields = {}

        def field(key, label, widget):
            fields[key] = widget
            form.addRow(label, widget)

        for key, label in [
            ("enabled", "启用个人助手"),
            ("animate", "播放角色动画"),
            ("remember", "在本机记住会话"),
            ("edit", "允许对话执行工作台操作"),
        ]:
            widget = QCheckBox()
            widget.setChecked(c[key])
            field(key, label, widget)
        for key, label in [
            ("name", "显示名称"),
            ("persona", "个人角色设定"),
            ("model", "本机模型路径"),
            ("python", "推理 Python 解释器"),
        ]:
            field(key, label, QLineEdit(c[key]))
        avatars = [
            p.parent.name
            for p in sorted((self.store.root / "avatars").glob("*/avatar.json"))
        ]
        for key, label, options in [
            ("avatar", "个人形象", [""] + avatars),
            ("backend", "对话方式", ["offline", "model"]),
            (
                "direction",
                "默认视角",
                ["auto", "s", "sw", "w", "nw", "n", "ne", "e", "se"],
            ),
            ("speed", "动画速度", [0.5, 1.0, 1.5, 2.0, 3.0]),
        ]:
            combo = QComboBox()
            names = {
                "": "自动选择个人形象",
                "auto": "跟随动作",
                "offline": "本地指令",
                "model": "本地指令 + 私有模型",
            }
            for val in options:
                combo.addItem(names.get(val, str(val)), val)
            combo.setCurrentIndex(max(0, combo.findData(c[key])))
            field(key, label, combo)
        for key, label, low, high in [
            ("steps", "每回合工具上限", 1, 12),
            ("max_tokens", "输出 token 上限", 64, 4096),
            ("history_limit", "模型读取的历史条数", 1, 40),
        ]:
            widget = QSpinBox()
            widget.setRange(low, high)
            widget.setValue(c[key])
            field(key, label, widget)
        folder = QLabel(str(self.store.root))
        folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("个人数据目录", folder)
        erase = QPushButton("清除此项目的私人会话…")

        def clear():
            if (
                QMessageBox.question(
                    dialog, "清除私人会话", "删除此项目的全部私人对话记录？"
                )
                == QMessageBox.StandardButton.Yes
            ):
                self.stop()
                self.store.erase(self.project())
                self.refresh()

        erase.clicked.connect(clear)
        form.addRow(erase)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec():
            updates = {}
            for key, widget in fields.items():
                if isinstance(widget, QCheckBox):
                    updates[key] = widget.isChecked()
                elif isinstance(widget, QComboBox):
                    updates[key] = widget.currentData()
                elif isinstance(widget, QSpinBox):
                    updates[key] = widget.value()
                else:
                    updates[key] = widget.text().strip()
            self.store.update(updates)
            self.apply_config()

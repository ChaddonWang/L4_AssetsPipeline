import json
from html import escape
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit, urlunsplit

from PySide6.QtCore import Qt, QSize, QSignalBlocker, Signal
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QInputDialog, QLabel, QLineEdit, QPlainTextEdit,
    QHBoxLayout, QHeaderView, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QTabWidget,
    QSizePolicy, QStyle, QStyleOptionFrame, QStylePainter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from ..branding import PRODUCT_NAME
from ..graph import NODE_DESCRIPTIONS, SPECS
from ..recognition import SKILL_NODES, document_context, markdown, project_skills, skill_context, skill_display_name
from ..api_profiles import EFFORTS, NODE_PROVIDERS, TASK_PROVIDERS, compatible_profiles, resolve_profile
from ..providers import APIConfig
from ..tripo import MODEL_OPERATIONS, MODEL_VERSION, OPERATIONS, native_options
from ..credentials import keyring
from ..ai_cap import ADJUSTABLE, settings as cap_settings, supports_cap
from .tripo_fields import FIELDS as TRIPO_FIELDS
from .node_parameters import NodeParameters, ParameterComboBox, global_variable_rows
from .skill_file_editor import SkillFileEditor
from .theme import icon


PENDING_VALUE = "尚未生成"


class GlobalVariableValue(QLineEdit):
    def paintEvent(self, event):
        if self.hasFocus() or not self.text():
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        painter.drawPrimitive(QStyle.PrimitiveElement.PE_PanelLineEdit, option)
        contents = self.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, self)
        contents.adjust(2, 0, -2, 0)
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle, contents.width())
        painter.drawItemText(contents, Qt.AlignmentFlag.AlignVCenter, self.palette(), self.isEnabled(),
                             text, QPalette.ColorRole.Text)


def output_value(node, port, results):
    result = results.get(node.id, {})
    if port in result:
        return result[port]
    if (node.kind, port) == ("text_input", "text"):
        return node.params["text"]
    if (node.kind, port) == ("image_input", "images"):
        return node.params["files"]
    return PENDING_VALUE


class WorkItems(QWidget):
    STATES = {"idle": "等待", "running": "运行中", "done": "完成", "error": "失败", "cancelled": "已停止", "skipped": "跳过"}

    def __init__(self):
        super().__init__()
        self.items = []
        self.displayed = None
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.list = QListWidget()
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.list.currentRowChanged.connect(self.show_item)
        layout.addWidget(self.summary)
        layout.addWidget(self.list, 1)
        layout.addWidget(self.details, 2)
        self.set_items([])

    def set_items(self, items):
        selected = self.list.currentRow()
        if len(items) != len(self.items):
            self.list.clear()
            self.list.addItems([""] * len(items))
        self.items = items
        for index, item in enumerate(items):
            row = self.list.item(index)
            name = unquote(PurePosixPath(item["element"]).name)
            label = f'{item["index"]:02d}  {name}  ·  {self.STATES[item["state"]]}'
            if row.text() != label:
                row.setText(label)
                row.setToolTip(item["element"])
        completed = sum(item["state"] == "done" for item in items)
        failed = sum(item["state"] == "error" for item in items)
        self.summary.setText(f"{len(items)} 项 · {completed} 完成 · {failed} 失败" if items else "暂无循环项")
        if items and self.list.currentRow() < 0:
            self.list.setCurrentRow(max(0, min(selected, len(items) - 1)))
        self.show_item(self.list.currentRow())

    def show_item(self, index):
        item = self.items[index] if 0 <= index < len(self.items) else None
        if item is not self.displayed:
            self.displayed = item
            self.details.setPlainText(json.dumps(item, ensure_ascii=False, indent=2) if item else "")


class Inspector(QWidget):
    edited = Signal()
    parameters_edited = Signal(str)
    message = Signal(str)
    nucleus_login = Signal(str)
    run_node = Signal(str)
    show_result = Signal(dict)
    configure_cap = Signal(str)
    open_view = Signal(str)
    configure_contract = Signal(str)
    configure_parameters = Signal(str)
    choose_profile = Signal(str, str, bool)
    configure_recovery = Signal(str)
    go_to_repair = Signal(str)

    def __init__(self):
        super().__init__()
        self.node = None
        self.variable = None
        self.value_rows = {}
        self.api_config = APIConfig()
        self.api_profiles_enabled = True
        self.api_profile_boxes = []
        self.skill_editor = SkillFileEditor()
        self.skill_editor.setParent(self)
        self.skill_editor.hide()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.tabs.addTab(self.scroll, "节点")
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.tabs.addTab(self.output, "输出")
        self.api = QTreeWidget()
        self.api.setHeaderLabels(["参数", "当前配置"])
        self.api.setAccessibleName("节点 API 配置")
        self.api.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.api_tab = self.tabs.addTab(self.api, "API")
        self.work_items = WorkItems()
        self.work_tab = self.tabs.addTab(self.work_items, "循环任务")
        outer.addWidget(self.tabs)
        self.show_node(None)

    def show_node(self, node, graph=None, results=None, *, labels=None, variable=None, group_link=None):
        previous = self.node
        current = self.value_table.currentItem() if self.value_rows and previous is node else None
        current_key = current.data(0, Qt.ItemDataRole.UserRole) if current else None
        self.node = node
        self.node_profile_box = None
        self.variable = node.params["variable"] if node and node.kind == "variable_get" else variable
        self.group_link = group_link
        self.refresh_api(graph, results or {})
        loop_selected = node is not None and node.kind in ("foreach", "foreach_manager")
        self.tabs.setTabVisible(self.work_tab, loop_selected or bool(
            node and node.kind == "ai_validate" and node.params["recovery_points"]))
        if node is not previous or variable is not None or group_link is not None:
            self.tabs.setCurrentWidget(self.work_items if node and node.kind == "foreach_manager" else self.scroll)
        body = QWidget()
        body.setObjectName("inspectorBody")
        form = QVBoxLayout(body)
        form.setContentsMargins(17, 14, 17, 15)
        form.setSpacing(8)
        self.skill_editor.hide()
        self.skill_editor.setParent(self)
        self.scroll.setWidget(body)
        if not node or node.kind != "agent_skill":
            self.skill_editor.set_source("")
        result = (results or {}).get(node.id) if node else None
        if node and node.kind == "ai_validate":
            self.show_validation_attempts(result or {})
        self.output.setPlainText(json.dumps(result, ensure_ascii=False, indent=2) if result and not loop_selected else "")
        self.value_rows = {}
        self.parameter_editor = None
        self.global_variable_details = None
        self.global_rows = ()
        self.prompt_preview = None
        if node:
            subtitle = QLabel(SPECS[node.kind].subtitle)
            subtitle.setObjectName("eyebrow")
            form.addWidget(subtitle)
            name = QLineEdit(node.name)
            name.setPlaceholderText("节点名称")
            name.editingFinished.connect(lambda: self.rename(node, name.text()))
            form.addWidget(name)
            description = QLabel(NODE_DESCRIPTIONS[node.kind])
            description.setObjectName("nodeDescription")
            description.setAccessibleName("节点功能说明")
            description.setWordWrap(True)
            form.addWidget(description)
        elif self.variable:
            title = QLabel()
            title.setTextFormat(Qt.TextFormat.PlainText)
            title.setText(self.variable)
            form.addWidget(title)
        elif group_link is not None:
            form.addWidget(QLabel("跨组变量"))
        if node and node.kind in SKILL_NODES:
            self.add_prompt_context(form, node)
        if node and node.kind == "ai_validate":
            if node.params["report_checks"]:
                form.addWidget(QLabel("报告硬检查控制放行，AI 复核显示在输出结果。"))
            repair_settings = QPushButton("设置修复入口…")
            repair_settings.clicked.connect(lambda: self.configure_recovery.emit(node.id))
            form.addWidget(repair_settings)
            if loop := (result or {}).get("validation_loop"):
                summary = QLabel(f"校验轮次 · {len(loop['attempts'])} 轮 · {loop.get('stop_reason', '校验中')}")
                summary.setWordWrap(True)
                form.addWidget(summary)
            if verdict := (result or {}).get("validation"):
                summary = QLabel({"pass": "校验通过", "fail": "校验未通过", "needs_evidence": "需要补充证据"}[verdict["status"]])
                form.addWidget(summary)
                if target := verdict.get("repair_node"):
                    repair = QPushButton("定位修复入口 · " + verdict["repair_key"])
                    repair.clicked.connect(lambda: self.go_to_repair.emit(target))
                    form.addWidget(repair)
                inspect = QPushButton("查看校验结论")
                inspect.clicked.connect(lambda: self.tabs.setCurrentWidget(self.output))
                form.addWidget(inspect)
        if self.variable or group_link is not None or (node and node.params):
            if self.variable:
                titles = {"datatype": "类型", "source": "来源", "value": "值"}
            elif group_link is not None:
                titles = {"datatype": "类型", "source": "来源", "target": "去向", "value": "值"}
            else:
                titles = {key: (labels or {}).get(key, key.replace("_", " ").title()) for key in node.params}
            if node and node.kind == "tripo" and not self.variable and group_link is None:
                titles.update({"native." + k: title for k, (title, _) in TRIPO_FIELDS.items()})
            self.add_values(form, titles)
            if node and not self.variable and group_link is None:
                editor = self.parameter_editor = NodeParameters(node, graph, inspector=True)
                editor.edited.connect(lambda: self.parameters_edited.emit(node.id))
                editor.message.connect(self.message)
                editor.nucleus_login.connect(self.nucleus_login)
                editor.hide()
                form.addWidget(editor)
            self.refresh_values(graph, results or {}, refresh_api=False)
            first_field = next(iter(self.parameter_editor.fields), None) if self.parameter_editor else None
            self.select_value("value" if self.variable or group_link is not None else current_key or first_field,
                              activate=False)
        if node and node.kind == "agent_skill":
            form.addWidget(self.skill_editor, 1)
            self.skill_editor.show()
        if node:
            if node.kind in NODE_PROVIDERS:
                profiles = self.profile_picker(node.id, node.kind, node.params.get("api_profile", ""))
                self.node_profile_box = profiles
                form.addWidget(QLabel("API 模板"))
                form.addWidget(profiles)
            if node.kind in ("ai_recognize", "switch"):
                contract = QPushButton("定义输出…" if node.kind == "ai_recognize" else "设置值类型…")
                contract.clicked.connect(lambda: self.configure_contract.emit(node.id))
                form.addWidget(contract)
            if node.connectable_parameters:
                bindings = QPushButton("显示参数端口…")
                bindings.clicked.connect(lambda: self.configure_parameters.emit(node.id))
                form.addWidget(bindings)
            if supports_cap(node.kind):
                cap = QPushButton("AI 输入分析…" if node.ai_cap else "添加 AI 输入分析…")
                cap.clicked.connect(lambda: self.configure_cap.emit(node.id))
                form.addWidget(cap)
            viewer = {"foreach": "ForEach Manager", "omniPath": "OmniLibPreview"}.get(node.kind)
            if "model" in node.output_ports.values():
                viewer = "3D Preview"
            if viewer:
                button = QPushButton(viewer + "…")
                button.clicked.connect(lambda: self.open_view.emit(node.id))
                form.addWidget(button)
            if node.kind == "omniLibPreview":
                hint = QLabel("将此节点拖到 OmniPath 上即可绑定，在下方查看 FBX / OBJ 网格。")
                hint.setWordWrap(True)
                form.addWidget(hint)
            elif node.kind == "mesh_preview":
                hint = QLabel("连接 geometry 输出或将此节点拖到该节点上。选中后在下方预览，可固定视口。")
                hint.setWordWrap(True)
                form.addWidget(hint)
            else:
                run = QPushButton("运行至此节点")
                run.setIcon(icon("play", "#d3aa79"))
                run.clicked.connect(lambda: self.run_node.emit(node.id))
                form.addWidget(run)
            if loop_selected:
                view = QPushButton("查看循环任务")
                view.clicked.connect(lambda: self.tabs.setCurrentWidget(self.work_items))
                form.addWidget(view)
            elif result:
                view = QPushButton("查看节点输出")
                if "package" not in result and "asset_files" not in result and "images" not in result:
                    view.clicked.connect(lambda: self.tabs.setCurrentWidget(self.output))
                else:
                    view.clicked.connect(lambda: self.show_result.emit(result))
                form.addWidget(view)
        elif not self.variable and group_link is None:
            form.addWidget(QLabel("选择节点或项目变量以查看详情。"))
        if node and node.kind == "global_variables":
            self.global_variable_details = QWidget()
            self.global_variable_details.setObjectName("globalVariableDetails")
            self.global_variable_details.setAccessibleName("已配置的全局变量")
            rows = QGridLayout(self.global_variable_details)
            rows.setContentsMargins(0, 4, 0, 0)
            rows.setSpacing(6)
            rows.setColumnStretch(1, 1)
            form.addWidget(self.global_variable_details)
            self.global_variable_details.hide()
            self.refresh_global_variables()
        if not node or node.kind != "agent_skill":
            form.addStretch()

    def profile_picker(self, node_id, kind, selected):
        box = ParameterComboBox()
        box.setObjectName("apiTemplatePicker")
        box.setAccessibleName("API 模板")
        box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        fill_profiles(box, kind, self.api_config.profiles, selected)
        box.setEnabled(self.api_profiles_enabled)
        def change(index):
            if index >= 0:
                self.choose_profile.emit(node_id, box.itemData(index), kind == "ai_cap")

        box.currentIndexChanged.connect(change)
        return box

    def set_api_profiles_enabled(self, enabled):
        self.api_profiles_enabled = enabled
        for box in self.api_profile_boxes:
            box.setEnabled(enabled)
        if self.node_profile_box is not None:
            self.node_profile_box.setEnabled(enabled)

    def refresh_api(self, graph, results):
        node = self.node
        sources = [(node, [])] if node else []
        if graph and node:
            upstream = {}
            pending = [(edge.source, edge.input) for edge in graph.edges
                       if edge.target == node.id and not edge.is_execution]
            seen = set()
            while pending:
                source_id, port = pending.pop()
                if (source_id, port) in seen:
                    continue
                seen.add((source_id, port))
                source = graph.nodes[source_id]
                if source.kind == "null":
                    pending.extend((edge.source, port) for edge in graph.edges if edge.target == source_id
                                   and not edge.is_execution)
                else:
                    upstream.setdefault(source_id, set()).add(port)
            sources.extend((graph.nodes[nid], sorted(ports)) for nid, ports in upstream.items())

        details = []
        for source, ports in sources:
            calls = []
            if source.kind in NODE_PROVIDERS or source.kind == "tripo":
                calls.append((source.kind, source.params, source.name, results.get(source.id, {})))
            if source.ai_cap:
                run = results.get(source.id, {}).get("ai_cap", {})
                calls.append(("ai_cap", source.ai_cap, source.name + " · AI 输入分析", run))
            for kind, params, title, result in calls:
                details.append((kind, params, title, result, ports))
        self.tabs.setTabVisible(self.api_tab, bool(details))
        self.api_profile_boxes.clear()
        self.api.clear()
        for kind, params, title, result, ports in details:
            group = QTreeWidgetItem(self.api, [title, "上游 AI" if ports else "当前节点"])
            profile_id = params.get("api_profile", "")
            profile = self.api_config.profiles.get(profile_id, {})
            provider = "Tripo" if kind == "tripo" else ""
            try:
                effective = native_options(params) if kind == "tripo" else resolve_profile(kind, params, self.api_config)
            except ValueError as exc:
                rows = [] if kind == "tripo" else [("API 模板", profile_id)]
                rows.append(("配置状态", str(exc)))
            else:
                if kind == "tripo":
                    key = params["operation"]
                    operation = OPERATIONS.get(key)
                    rows = [("服务商", provider), ("操作", operation.label if operation else key)]
                    if operation:
                        rows.append(("接口", f"{operation.method} {operation.route}"))
                    model = effective.get("model") or (MODEL_VERSION if key in MODEL_OPERATIONS else "")
                    if model:
                        rows.append(("模型", model))
                else:
                    provider = effective.get("provider", "")
                    rows = [("API 模板", profile.get("name", "自定义模型")), ("服务商", provider),
                            ("模型", effective.get("model", "")), ("推理强度", effective.get("effort") or "默认")]
                image_options = (("count", "图片数量"), ("size", "尺寸"), ("quality", "画质"))
                options = {"image_generate": (("mode", "模式"), *image_options),
                           "text_to_image": (("image_model", "绘图模型 · OpenAI"), *image_options),
                           "model_generate": (("mode", "模式"), ("texture", "贴图"), ("polycount", "目标面数"))}
                rows.extend((label, effective[key]) for key, label in options.get(kind, ()))
            if endpoint := self.api_config.bases.get(provider):
                try:
                    url = urlsplit(self.api_config.redact(endpoint))
                    safe_endpoint = urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))
                except ValueError:
                    safe_endpoint = "地址格式无效"
                rows.append(("API 地址", safe_endpoint))
            if kind == "tripo" and (task_id := result.get("task_id")):
                rows.append(("任务 ID", task_id))
            if kind == "ai_cap":
                rows += [("启用", "是" if params["enabled"] else "否"),
                         ("允许调整", "、".join(params["fields"]) or "仅分析")]
            if ports:
                rows.append(("接入端口", "、".join(ports)))
            if billing := result.get("billing"):
                amount = billing.get("amount")
                label = "未知" if amount is None else f'{amount:g} {billing.get("currency", "USD")}'
                rows.append(("本次费用", label))
            for label, value in rows:
                row = QTreeWidgetItem(group, [label, str(value)])
                row.setToolTip(1, str(value))
                if label == "API 模板" and not ports:
                    box = self.profile_picker(node.id, kind, profile_id)
                    self.api_profile_boxes.append(box)
                    row.setSizeHint(1, QSize(0, box.sizeHint().height() + 16))
                    self.api.setItemWidget(row, 1, box)
            group.setExpanded(True)

    def refresh_global_variables(self):
        if self.global_variable_details is None:
            return
        values = global_variable_rows(self.node)
        if values == self.global_rows:
            return
        self.global_rows = values
        rows = self.global_variable_details.layout()
        while rows.count():
            widget = rows.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for index, (name, value) in enumerate(values):
            label = QLabel()
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setFixedWidth(112)
            label.setText(label.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, label.width()))
            label.setToolTip(name)
            field = GlobalVariableValue(value)
            field.setReadOnly(True)
            field.setAccessibleName(name)
            field.setPlaceholderText('""')
            field.setToolTip(f"<qt>{escape(value)}</qt>")
            field.setCursorPosition(0)
            field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            rows.addWidget(label, index, 0)
            rows.addWidget(field, index, 1)
        self.global_variable_details.setVisible(bool(values))

    def add_prompt_context(self, form, node):
        self.prompt_preview = QPlainTextEdit()
        self.prompt_preview.setReadOnly(True)
        self.prompt_preview.setAccessibleName("节点原始提示词")
        self.prompt_preview.setFixedHeight(80)
        form.addWidget(QLabel("节点原始提示词"))
        form.addWidget(self.prompt_preview)
        edit = QPushButton("编辑节点提示词…")
        edit.clicked.connect(self.edit_prompt)
        form.addWidget(edit)
        form.addWidget(QLabel("AgentSkill 挂载与 Markdown 上下文"))
        self.skill_list = QListWidget()
        self.skill_list.setFixedHeight(70)
        form.addWidget(self.skill_list)
        actions = QHBoxLayout()
        for label, action in (("项目技能…", self.mount_project_skill), ("选择 MD…", self.mount_markdown),
                              ("移除", self.remove_skill)):
            button = QPushButton(label)
            button.clicked.connect(action)
            actions.addWidget(button)
        form.addLayout(actions)
        self.context_preview = QPlainTextEdit()
        self.context_preview.setReadOnly(True)
        self.context_preview.setFixedHeight(133)
        self.context_preview.setAccessibleName("已加载的 Markdown 与 AgentSkill 提示词")
        form.addWidget(self.context_preview)
        combined = QPushButton("查看组合提示词…")
        combined.clicked.connect(self.show_combined_prompt)
        form.addWidget(combined)
        self.update_skill_list(node)

    def edit_prompt(self):
        self.select_value("instruction")
        self.scroll.ensureWidgetVisible(self.parameter_editor)
        self.parameter_editor.fields["instruction"].setFocus()

    def show_validation_attempts(self, result):
        attempts = result.get("validation_loop", {}).get("attempts", [])
        self.work_items.set_items([
            {**attempt, "index": attempt["number"] - 1,
             "element": f"第 {attempt['number']} 轮" + (" · 实测改善" if attempt.get("measured_improvement") else ""),
             "state": "done" if attempt["validation"]["passed"] else "error"}
            for attempt in attempts
        ])

    def show_combined_prompt(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("节点提示词与 Markdown 上下文")
        dialog.resize(720, 560)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("运行时的网格、上游输出和校验反馈随每一轮输入变化。"))
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText("\n\n".join(filter(None, (self.prompt_preview.toPlainText(),
                                                   self.context_preview.toPlainText()))))
        layout.addWidget(text)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(dialog.reject)
        layout.addWidget(close)
        dialog.exec()

    def update_skill_list(self, node):
        self.skill_list.clear()
        for path in node.params["skill_files"]:
            item = QListWidgetItem(skill_display_name(path))
            item.setToolTip(path)
            self.skill_list.addItem(item)

    def mount_project_skill(self):
        paths = project_skills(Path(__file__).resolve().parents[2])
        if not paths:
            self.message.emit("当前项目没有 .agents/skills 下的 SKILL.md")
            return
        choices = {path.parent.name: path for path in paths}
        choice, ok = QInputDialog.getItem(self, "挂载项目技能", "技能", list(choices), editable=False)
        if ok:
            self.set_skills([*self.node.params["skill_files"], str(choices[choice])])

    def mount_markdown(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "挂载 Markdown", "", "Markdown (*.md)")
        if paths:
            self.set_skills([*self.node.params["skill_files"], *paths])

    def remove_skill(self):
        row = self.skill_list.currentRow()
        if row >= 0:
            files = list(self.node.params["skill_files"])
            del files[row]
            self.set_skills(files)

    def set_skills(self, files):
        self.node.params["skill_files"] = list(dict.fromkeys(files))
        self.update_skill_list(self.node)
        self.parameters_edited.emit(self.node.id)

    def refresh_prompt_context(self, graph, results):
        if self.prompt_preview is None or graph is None:
            return
        self.prompt_preview.setPlaceholderText("此节点的原始提示词为空")
        own_prompt = self.node.params["instruction"]
        if self.prompt_preview.toPlainText() != own_prompt:
            self.prompt_preview.setPlainText(own_prompt)
        edge = next((edge for edge in graph.edges if edge.target == self.node.id and edge.input == "document"), None)
        inputs = {}
        messages = []
        if edge:
            source = graph.nodes[edge.source]
            try:
                if source.kind == "agent_skill":
                    inputs["document"] = markdown(graph.resolved_parameters(source)["file"])
                else:
                    inputs["document"] = results.get(edge.source, {}).get(edge.output, "")
                    if not inputs["document"]:
                        messages.append(f"文档来自「{source.name}」，运行上游后可查看其内容。")
            except (ValueError, OSError) as exc:
                messages.append(f"{source.name} · {exc}")
        try:
            inputs["agent_skill_text"] = skill_context(self.node.params["skill_files"])
        except (ValueError, OSError) as exc:
            messages.append(str(exc))
        preview = "\n\n".join(filter(None, (*messages, document_context(inputs))))
        self.context_preview.setPlaceholderText("挂载技能文件或连接 AgentSkill 节点后，这里显示提供给 AI 的 Markdown 正文")
        if self.context_preview.toPlainText() != preview:
            self.context_preview.setPlainText(preview)

    def add_values(self, form, titles):
        self.value_table = QTreeWidget()
        self.value_table.setObjectName("inspectorValues")
        self.value_table.setAccessibleName("参数值")
        self.value_table.setHeaderLabels(["参数", "当前值"])
        self.value_table.setRootIsDecorated(False)
        self.value_table.setUniformRowHeights(True)
        self.value_table.setAlternatingRowColors(True)
        self.value_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.value_table.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.value_table.setColumnWidth(0, 140)
        for key, title in titles.items():
            row = QTreeWidgetItem([title, ""])
            row.setData(0, Qt.ItemDataRole.UserRole, key)
            row.setToolTip(0, title)
            self.value_table.addTopLevelItem(row)
            self.value_rows[key] = row
        self.value_table.ensurePolished()
        header_height = self.value_table.header().sizeHint().height()
        self.value_table.setFixedHeight(header_height + self.value_table.sizeHintForRow(0) * min(len(titles), 8) + 2)
        self.value_text = QPlainTextEdit()
        self.value_text.setAccessibleName("完整参数值")
        self.value_text.setReadOnly(True)
        self.value_text.setFixedHeight(104)
        self.value_text.hide()
        self.value_table.currentItemChanged.connect(lambda current, _: self.show_value(current))
        form.addWidget(self.value_table)
        form.addWidget(self.value_text)

    def refresh_values(self, graph, results, *, refresh_api=True):
        if refresh_api:
            self.refresh_api(graph, results)
        self.refresh_prompt_context(graph, results)
        self.refresh_global_variables()
        if self.node and self.node.kind == "agent_skill":
            try:
                params = graph.resolved_parameters(self.node) if graph else self.node.params
                self.skill_editor.set_source(params["file"])
            except ValueError as exc:
                self.skill_editor.set_source("", str(exc))
        if not self.value_rows:
            return
        if self.group_link is not None:
            edge = self.group_link
            source, target = graph.nodes.get(edge.source), graph.nodes.get(edge.target)
            if source and target and edge in graph.edges:
                values = {
                    "datatype": source.output_ports.get(edge.output),
                    "source": f"{source.name}.{edge.output}",
                    "target": [f"{graph.nodes[e.target].name}.{e.input}" for e in graph.edges
                               if e.source == edge.source and e.output == edge.output],
                    "value": output_value(source, edge.output, results),
                }
            else:
                values = {"value": "连接已移除"}
        elif self.variable:
            binding = graph.variables.get(self.variable)
            if binding:
                node = graph.nodes[binding["source"]]
                port = binding["output"]
                values = {"datatype": binding["datatype"], "source": f"{node.name}.{port}",
                          "value": output_value(node, port, results)}
            else:
                values = {"datatype": "", "source": "", "value": "变量已移除"}
        else:
            if self.parameter_editor:
                self.parameter_editor.sync_values()
                if self.node.ai_cap:
                    self.parameter_editor.show_ai_parameters(results.get(self.node.id, {}).get("ai_cap"))
            try:
                values = dict(graph.resolved_parameters(self.node))
                if self.node.kind in NODE_PROVIDERS:
                    values = resolve_profile(self.node.kind, values, self.api_config)
            except ValueError:
                values = dict(self.node.params)
            if self.node_profile_box is not None:
                index = self.node_profile_box.findData(self.node.params.get("api_profile", ""))
                if index >= 0:
                    with QSignalBlocker(self.node_profile_box):
                        self.node_profile_box.setCurrentIndex(index)
            values.update(results.get(self.node.id, {}).get("ai_cap", {}).get("parameters", {}))
            for edge in graph.edges:
                if edge.target == self.node.id and edge.input.startswith("param_"):
                    values[edge.input[6:]] = output_value(graph.nodes[edge.source], edge.output, results)
        for key, row in self.value_rows.items():
            if key.startswith("native.") and self.parameter_editor:
                row.setHidden(key not in self.parameter_editor.applicable_tripo_fields())
                options = values.get("options", {})
                if isinstance(options, dict):
                    native = options.get(self.node.params["operation"], {})
                    if isinstance(native, dict):
                        values[key] = native.get(key[7:])
            value = values.get(key)
            full = value if isinstance(value, str) and value else json.dumps(value, ensure_ascii=False, indent=2)
            if row.data(1, Qt.ItemDataRole.UserRole) != full:
                row.setData(1, Qt.ItemDataRole.UserRole, full)
                row.setText(1, " ".join(full.splitlines())[:160])
        self.show_value(self.value_table.currentItem())

    def show_value(self, row):
        text = row.data(1, Qt.ItemDataRole.UserRole) if row else ""
        if self.value_text.toPlainText() != text:
            self.value_text.setPlainText(text)
        editing = False
        different_current_value = False
        if self.parameter_editor:
            key = row.data(0, Qt.ItemDataRole.UserRole) if row else None
            for name, widget in self.parameter_editor.rows.items():
                widget.setVisible(name == key)
            field = self.parameter_editor.rows.get(key)
            self.parameter_editor.setVisible(field is not None)
            editing = field is not None and field.isEnabled()
            if editing:
                if key.startswith("native."):
                    value = native_options(self.node.params).get(key[7:])
                else:
                    value = self.node.params[key]
                configured = value if isinstance(value, str) and value else json.dumps(value, ensure_ascii=False, indent=2)
                different_current_value = text != configured
        self.value_text.setVisible(row is not None and (not editing or different_current_value))

    def select_value(self, key, *, activate=True):
        row = self.value_rows.get(key)
        if row is not None:
            self.value_table.setCurrentItem(row)
            self.value_table.scrollToItem(row)
            if activate:
                self.tabs.setCurrentWidget(self.scroll)

    def rename(self, node, text):
        value = text.strip()
        if value and node.name != value:
            node.name = value
            self.edited.emit()


def fill_profiles(combo, kind, profiles, selected):
    combo.addItem("自定义模型", "")
    for key, profile in compatible_profiles(kind, profiles).items():
        combo.addItem(profile["name"], key)
    index = combo.findData(selected)
    if selected and index < 0:
        combo.addItem(f"模板缺失 · {selected}", selected)
        index = combo.count() - 1
    combo.setCurrentIndex(max(index, 0))


class AICapDialog(QDialog):
    def __init__(self, node, parent=None, profiles=None):
        super().__init__(parent)
        self.setWindowTitle("AI 输入分析 · " + node.name)
        self.setMinimumWidth(450)
        self.kind = node.kind
        self.cap = cap_settings(node.kind, node.ai_cap or {"api_profile": "sol_medium"})
        form = QFormLayout(self)
        allowed = ADJUSTABLE.get(node.kind, ())
        self.bypass = QCheckBox("Bypass · 旁路 AI 输入分析")
        self.bypass.setChecked(not self.cap["enabled"])
        self.bypass.setToolTip("跳过 AI 请求和分析缓存，原节点使用当前连线及参数继续执行。")
        self.provider = QComboBox()
        self.provider.addItems(NODE_PROVIDERS["ai_cap"])
        self.provider.setCurrentText(self.cap["provider"])
        self.model = QLineEdit(self.cap["model"])
        self.provider.currentTextChanged.connect(
            lambda provider: self.model.setText({"OpenAI": "gpt-6.2-sol", "Claude": "claude-sonnet-4-5",
                                                 "DeepSeek": "deepseek-flash"}[provider])
        )
        self.instruction = QPlainTextEdit(self.cap["instruction"])
        self.instruction.setFixedHeight(95)
        self.skill_files = QPlainTextEdit("\n".join(self.cap.get("skill_files", [])))
        self.skill_files.setPlaceholderText("每行一个 Skill Markdown 文件路径")
        self.skill_files.setFixedHeight(75)
        choose_skills = QPushButton("添加 Skill Markdown…")
        choose_skills.clicked.connect(self.add_skill_files)
        self.fields = self.frozen = None
        self.refresh = QCheckBox("刷新 AI 缓存，下次运行重新分析")
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.profile_box = QComboBox()
        fill_profiles(self.profile_box, "ai_cap", profiles or {}, self.cap.get("api_profile", ""))
        self.effort = QComboBox()
        for value in EFFORTS:
            self.effort.addItem(value or "默认", value)
        self.effort.setCurrentIndex(max(0, self.effort.findData(self.cap.get("effort", ""))))

        def update_custom():
            custom = not self.profile_box.currentData()
            for field in (self.provider, self.model, self.effort):
                field.setEnabled(custom)

        self.profile_box.currentIndexChanged.connect(update_custom)
        update_custom()
        form.addRow(self.bypass)
        form.addRow("API 模板", self.profile_box)
        form.addRow("服务商", self.provider)
        form.addRow("模型", self.model)
        form.addRow("推理强度", self.effort)
        form.addRow("分析目标", self.instruction)
        form.addRow("Skill 文件", self.skill_files)
        form.addRow(choose_skills)
        if allowed:
            self.fields = QLineEdit(", ".join(self.cap["fields"]))
            self.fields.setToolTip(", ".join(allowed))
            self.frozen = QCheckBox("固定上次成功的参数与输入")
            self.frozen.setChecked(self.cap["frozen"])
            hint = QLabel("固定后，当前节点仍执行原算法。快照可用时，上游输入与执行线显示为虚线。")
            hint.setWordWrap(True)
            form.addRow("允许修改的字段", self.fields)
            form.addRow(self.frozen)
            form.addRow(hint)
        form.addRow(self.refresh)
        form.addRow(self.error)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        form.addRow(actions)

    def add_skill_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择 Skill Markdown", str(Path.cwd() / ".agents/skills"),
                                                "Markdown (*.md)")
        existing = self.skill_files.toPlainText().splitlines()
        self.skill_files.setPlainText("\n".join(dict.fromkeys(existing + paths)))

    def accept(self):
        try:
            fields = self.fields.text().split(",") if self.fields is not None else ()
            self.cap = cap_settings(self.kind, {
                "enabled": not self.bypass.isChecked(), "frozen": self.frozen is not None and self.frozen.isChecked(),
                "provider": self.provider.currentText(), "model": self.model.text(),
                "api_profile": self.profile_box.currentData(), "effort": self.effort.currentData(),
                "instruction": self.instruction.toPlainText(),
                "skill_files": [str(Path(line.strip()).expanduser().resolve())
                                for line in self.skill_files.toPlainText().splitlines() if line.strip()],
                "fields": [value.strip() for value in fields if value.strip()],
                "revision": self.cap["revision"] + int(self.refresh.isChecked()),
            })
        except ValueError as error:
            self.error.setText(str(error))
            return
        super().accept()


class ConnectionsDialog(QDialog):
    def __init__(self, config, parent=None, *, credential_store=None):
        super().__init__(parent)
        self.setWindowTitle(f"API 连接 · {PRODUCT_NAME}")
        self.resize(650, 470)
        self.config = config
        self.credential_store = credential_store or keyring
        layout = QVBoxLayout(self)
        title = QLabel("API 连接")
        title.setStyleSheet("font-size: 20px; font-weight: 600; padding: 8px 0;")
        layout.addWidget(title)
        note = QLabel("选择或创建模型模板，然后在每个 AI 节点的属性中选用。"
                      "\n勾选「保存到系统密钥环」可在重启后使用密钥。API 实时运行会向服务商提交请求。")
        note.setObjectName("info")
        note.setWordWrap(True)
        layout.addWidget(note)
        tabs = QTabWidget()
        self.fields = {}
        from copy import deepcopy
        self.profiles = deepcopy(config.profiles)
        tabs.addTab(self.make_profiles(), "模型模板")
        envs = {"OpenAI": "OPENAI_API_KEY", "Claude": "ANTHROPIC_API_KEY", "DeepSeek": "DEEPSEEK_API_KEY", "Tripo": "TRIPO_API_KEY", "Meshy": "MESHY_API_KEY"}
        for provider in config.bases:
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(18, 22, 18, 22)
            form.setSpacing(15)
            key = QLineEdit(config.keys.get(provider, ""))
            key.setEchoMode(QLineEdit.EchoMode.Password)
            key.setPlaceholderText(f"环境变量: {envs[provider]}")
            base = QLineEdit(config.bases[provider])
            form.addRow("API Key", key)
            form.addRow("API 地址", base)
            state = QLabel("已检测到可用密钥" if self.has_key(provider) else "尚未配置密钥")
            state.setObjectName("info")
            form.addRow("会话状态", state)
            remember = QCheckBox("保存到系统密钥环")
            try:
                remember.setChecked(bool(self.credential_store(provider)))
            except RuntimeError:
                remember.setEnabled(False)
            form.addRow(remember)
            self.fields[provider] = (key, base, remember)
            tabs.addTab(page, provider)
        layout.addWidget(tabs, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def make_profiles(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.profile_list = QListWidget()
        layout.addWidget(self.profile_list)
        actions = QHBoxLayout()
        for label, callback in (("新建…", lambda: self.edit_profile()), ("编辑…", self.edit_selected),
                                ("移除", self.remove_selected)):
            button = QPushButton(label)
            button.clicked.connect(callback)
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        self.profile_list.itemDoubleClicked.connect(self.edit_selected)
        self.refresh_profiles()
        return page

    def refresh_profiles(self):
        self.profile_list.clear()
        for key, row in self.profiles.items():
            self.profile_list.addItem(f"{row['name']}   ·   {row['provider']} / {row['model']}"
                                      + (f" / {row['effort']}" if row["effort"] else ""))
            self.profile_list.item(self.profile_list.count() - 1).setData(Qt.ItemDataRole.UserRole, key)

    def edit_selected(self):
        selected = self.profile_list.currentItem()
        if selected:
            self.edit_profile(selected.data(Qt.ItemDataRole.UserRole))

    def remove_selected(self):
        selected = self.profile_list.currentItem()
        if selected:
            self.profiles.pop(selected.data(Qt.ItemDataRole.UserRole))
            self.refresh_profiles()

    def edit_profile(self, key=None):
        from uuid import uuid4
        row = self.profiles.get(key, {})
        dialog = QDialog(self)
        dialog.setWindowTitle("API 模板")
        form = QFormLayout(dialog)
        name, model = QLineEdit(row.get("name", "")), QLineEdit(row.get("model", ""))
        task, provider, effort = QComboBox(), QComboBox(), QComboBox()
        for label, value in (("文本和识别", "text"), ("图片生成", "image"), ("3D 模型生成", "3d")):
            task.addItem(label, value)
        task.setCurrentIndex(task.findData(row.get("task", "text")))

        def update_providers():
            provider.clear()
            provider.addItems(name for name in TASK_PROVIDERS[task.currentData()] if name in self.config.bases)
            effort.setEnabled(task.currentData() == "text")

        for value in EFFORTS:
            effort.addItem(value or "默认", value)
        effort.setCurrentIndex(effort.findData(row.get("effort", "")))
        task.currentIndexChanged.connect(update_providers)
        update_providers()
        provider.setCurrentText(row.get("provider", provider.currentText()))
        for label, widget in (("名称", name), ("节点类型", task), ("服务商", provider),
                              ("模型 ID", model), ("推理强度", effort)):
            form.addRow(label, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(dialog.reject)

        def save():
            if not name.text().strip() or not model.text().strip():
                QMessageBox.warning(dialog, "API 模板", "请输入名称和模型 ID")
                return
            self.profiles[key or uuid4().hex[:12]] = {"name": name.text().strip(), "task": task.currentData(),
                                                    "provider": provider.currentText(), "model": model.text().strip(),
                                                    "effort": effort.currentData() if effort.isEnabled() else ""}
            self.refresh_profiles()
            dialog.accept()

        buttons.accepted.connect(save)
        form.addRow(buttons)
        dialog.exec()

    def has_key(self, provider):
        try:
            self.config.key(provider)
            return True
        except ValueError:
            return False

    def accept(self):
        from urllib.parse import urlparse
        from PySide6.QtWidgets import QMessageBox
        for provider, (key, base, remember) in self.fields.items():
            parsed = urlparse(base.text().strip())
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                QMessageBox.warning(self, "API 地址", f"{provider} 需要有效的 HTTPS 地址（不包含凭据）")
                return
        try:
            for provider, (key, _, remember) in self.fields.items():
                if not remember.isEnabled():
                    continue
                old = self.credential_store(provider)
                current = key.text().strip()
                desired = current if remember.isChecked() else ""
                if old != desired:
                    self.credential_store(provider, "store" if desired else "clear", desired)
        except RuntimeError as exc:
            QMessageBox.warning(self, "系统密钥环", str(exc))
            return
        for provider, (key, base, _) in self.fields.items():
            self.config.keys[provider] = key.text().strip()
            self.config.bases[provider] = base.text().strip().rstrip("/")
        self.config.profiles = self.profiles
        super().accept()

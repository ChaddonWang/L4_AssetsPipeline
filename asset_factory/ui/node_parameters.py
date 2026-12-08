from pathlib import Path
import json

from PySide6.QtCore import QPoint, QPointF, Qt, QSignalBlocker, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMenu, QPlainTextEdit, QPushButton,
    QSizePolicy, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from .tripo_fields import FIELDS as TRIPO_FIELDS
from ..base_specs import TOOLS
from ..graph import GLOBAL_NAME, PRESETS, SPECS, PATH_SWITCH_INPUTS, model_source, parameter_reference
from ..foreach import validation_routes
from ..nucleus import normalize_uri
from ..api_profiles import NODE_PROVIDERS, EFFORTS
from ..stage_validation import MAX_RETRY_ATTEMPTS
from ..tripo import DEFAULT_OPTIONS, EXPORT_FORMATS, MODEL_OPERATIONS, MODEL_VERSION, OPERATIONS, native_options


def global_variable_rows(node):
    definitions = node.params["values"]
    if not isinstance(definitions, dict):
        return ()
    return tuple(("@" + name, value.replace("\r", "\\r").replace("\n", "\\n"))
                 for name, value in definitions.items()
                 if isinstance(name, str) and GLOBAL_NAME.fullmatch(name) and isinstance(value, str))


def show_parameter_menu(button, actions):
    root = button.window()
    proxy = root.graphicsProxyWidget()
    views = proxy.scene().views() if proxy and proxy.scene() else []
    corner = button.rect().bottomLeft() + QPoint(0, 1)
    if views:
        view = views[0]
        scene_pos = proxy.mapToScene(QPointF(button.mapTo(root, corner)))
        position = view.viewport().mapToGlobal(view.mapFromScene(scene_pos))
        menu = QMenu(view)
    else:
        position = button.mapToGlobal(corner)
        menu = QMenu(button)
    for title, callback in actions:
        menu.addAction(title, callback)
    menu.aboutToHide.connect(menu.deleteLater)
    menu.popup(position)


class ParameterComboBox(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#a6b0bc" if self.isEnabled() else "#666d76"), 1.1))
        x, y = self.width() - 8, self.height() / 2
        painter.drawPolyline([QPointF(x - 3, y - 1.5), QPointF(x, y + 1.5), QPointF(x + 3, y - 1.5)])


class NodeParameters(QWidget):
    edited = Signal()
    message = Signal(str)
    nucleus_login = Signal(str)

    ROW_HEIGHT = 22
    ROW_SPACING = 2
    PARTIAL_ROWS = 3

    def __init__(self, node, graph=None, *, inspector=False):
        super().__init__()
        self.node = node
        self.graph = graph
        self.in_inspector = inspector
        self.fields, self.rows = {}, {}
        self.setObjectName("nodeParameters")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.form = QVBoxLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(self.ROW_SPACING)
        if node.kind == "image_input":
            self.image_files()
        elif node.kind == "text_input":
            self.text("text", "Prompt")
        elif node.kind == "agent_skill":
            self.line("file", "技能文件", [("选择 AgentSkill…", self.choose_skill)])
        elif node.kind in ("switch", "exec_switch"):
            if node.kind == "exec_switch" and node.params.get("true_label") and node.params.get("false_label"):
                self.combo("condition", "默认分支", [(node.params["false_label"], False), (node.params["true_label"], True)])
            else:
                self.check("condition", "Condition (default)")
        elif node.kind == "file_path":
            self.line("file_path", "Local Path", [
                ("Choose File…", lambda: self.choose_local_path(False)),
                ("Choose Folder…", lambda: self.choose_local_path(True)),
            ])
        elif node.kind == "global_variables":
            self.text("values", "全局变量", json_value=True)
            self.fields["values"].setPlaceholderText('{"sourceLibPath": "omniverse://server/assets"}')
        elif node.kind == "write":
            self.line("destination", "目标目录", [
                ("选择本地目录…", lambda: self.choose_folder_parameter("destination")),
                ("Nucleus 登录…", lambda: self.login_for_path("destination")),
            ])
            self.combo("mode", "保存方式", [("增量保存", "increment"), ("覆盖保存", "overwrite"), ("中间 USDC · 同名保存", "intermediate"), ("Path · 完整 USD Asset", "path")])
            self.fields["destination"].setPlaceholderText("中间 USDC 和完整 USD 留空时按原料目录推导")
        elif node.kind == "path_switch":
            self.combo("source", "Select Input", [(str(index), index) for index in PATH_SWITCH_INPUTS])
            self.fields["source"].setToolTip("选择输入链路编号：0 = 本地路径，1 = Nucleus 路径")
        elif node.kind == "foreach":
            validation = graph and node.id in validation_routes(graph)
            self.spin("count", "次数", 0, MAX_RETRY_ATTEMPTS if validation else 2147483647)
            self.fields["count"].setSpecialValueText("默认")
            self.fields["count"].setToolTip("数组模式按顺序执行前 N 项，0 表示全部。校验模式包含首轮，0 使用 3 轮。")
        elif node.kind == "task_supervisor":
            planners = [(candidate.name, candidate.id) for candidate in graph.nodes.values()
                        if candidate.kind == "ai_recognize"] if graph else []
            self.combo("planner", "AI 任务规划", [("选择规划节点", ""), *planners])
            self.text("revisable", "可修订输出字段", json_value=True)
            self.line("retained_field", "原生保留对象字段")
            self.spin("max_revisions", "最大计划修订次数", 1, MAX_RETRY_ATTEMPTS - 1)
        elif node.kind in ("prompt_ai", "ai_recognize", "ai_validate"):
            self.combo("provider", "Provider", [(v, v) for v in NODE_PROVIDERS[node.kind]], self.provider_changed)
            self.line("model", "Model ID")
            self.text("instruction", "节点原始提示词")
            if node.kind == "ai_validate":
                managed = graph and any(source == node.id for source, _ in validation_routes(graph).values())
                if not managed:
                    self.spin("retry_attempts", "基础校验轮数", 1, MAX_RETRY_ATTEMPTS)
                    self.fields["retry_attempts"].setToolTip("包含首轮。超过 3 轮需有实测改善，超过 5 轮还需启用改善续跑，最多 8 轮。")
                self.check("continue_on_progress", "实测改善时续跑")
                self.fields["continue_on_progress"].setToolTip("基础轮数至少为 2。达到基础轮数后，有实测改善可续跑至第 5 轮。第 6–8 轮须显式设置轮数并持续改善。")
                self.text("report_checks", "报告硬检查", json_value=True)
                self.text("offline_verdict", "离线样例", json_value=True)
            elif node.kind == "ai_recognize" and inspector:
                self.text("offline_outputs", "离线结构化输出", json_value=True)
            self.combo("effort", "Reasoning", [(v or "Default", v) for v in EFFORTS])
        elif node.kind == "asset_normalize":
            self.line("target_file_path", "Target Path", [
                ("Choose File…", lambda: self.choose_normalization_target(False)),
                ("Choose Folder…", lambda: self.choose_normalization_target(True)),
            ])
            self.combo("preset", "Rules Preset", [("Deformable Cloth", "deformablecloth"), ("Custom AgentSkill", "custom")],
                       self.normalization_preset_changed)
            self.line("rules_file", "Rules File", [
                ("选择规则文件…", self.choose_normalization_rules),
                ("View Rules…", self.view_normalization_rules),
            ])
            self.combo("provider", "Provider", [(v, v) for v in NODE_PROVIDERS[node.kind]], self.provider_changed)
            self.line("model", "Model ID")
            self.combo("effort", "Reasoning", [(v or "Default", v) for v in EFFORTS])
        elif node.kind in ("image_generate", "text_to_image"):
            if node.kind == "text_to_image":
                self.text("prompt", "提示词")
                self.combo("provider", "提示词服务商", [(v, v) for v in NODE_PROVIDERS[node.kind]], self.provider_changed)
                self.line("model", "提示词模型")
                self.combo("effort", "推理强度", [(v or "默认", v) for v in EFFORTS])
                self.line("image_model", "绘图模型")
            else:
                self.combo("provider", "Provider", [("OpenAI", "OpenAI")])
                self.line("model", "Model ID")
                self.combo("mode", "Mode", [("Auto", "auto"), ("Text to Image", "text"), ("Image to Image", "image")])
            count_label, size_label, quality_label = (
                ("图片数量", "尺寸", "画质") if node.kind == "text_to_image" else ("Image Count", "Size", "Quality")
            )
            self.spin("count", count_label, 1, 4)
            self.combo("size", size_label, [(x, x) for x in ("1024x1024", "1536x1024", "1024x1536", "auto")])
            self.combo("quality", quality_label, [(x, x) for x in ("low", "medium", "high", "auto")])
            if node.kind == "image_generate":
                self.text("prompt", "Extra Prompt")
        elif node.kind == "model_generate":
            self.combo("provider", "Provider", [("Tripo", "Tripo"), ("Meshy", "Meshy")], self.provider_changed)
            self.line("model", "Model ID")
            self.combo("mode", "Mode", [("Auto", "auto"), ("Text to 3D", "text"), ("Image to 3D", "image"), ("Multi-view", "multi")])
            self.spin("image_index", "Image Index", 0, 999)
            self.spin("polycount", "Face Count", 100, 300000, 1000)
            self.check("texture", "Generate PBR")
            self.text("prompt", "Extra Prompt")
        elif node.kind == "tripo":
            self.combo("operation", "Tripo 操作", [(operation.label, key) for key, operation in OPERATIONS.items()])
            self.text("prompt", "提示词")
            self.line("source", "文件 / URL / ID", [("选择本地文件…", self.choose_tripo_source)])
            self.fields["source"].setPlaceholderText("或连接上游文件、图片、模型和任务 ID")
            options = QPushButton()
            options.clicked.connect(self.edit_tripo_options)
            self.add_field("options", "原生参数", options)
            self.add_tripo_fields()
        elif node.kind in TOOLS:
            self.tool_fields(TOOLS[node.kind])
        elif node.kind == "model_input":
            self.combo("source_mode", "Source Mode", [("Upstream Node", "node"), ("Local File", "file")])
            sources = graph.nodes.values() if graph else ()
            self.combo("source_node", "Source Node", [("Select Source…", "")] + [
                ((n.name if n.kind == "tripo" or n.name != SPECS[n.kind].title else "3D Generation")
                 + " · " + n.id[:6], n.id) for n in sources if model_source(n)
            ])
            self.line("file", "Model Path", [("Choose Model…", self.import_model)])
        elif node.kind == "remesh":
            self.combo("mode", "Remesh Type", [("Uniform", "uniform"), ("Adaptive", "adaptive"), ("平铺毛巾 · 等边三角", "equilateral_sheet"),
                                             ("Houdini Remesh · Uniform", "houdini_uniform")])
            self.combo("size_mode", "Size Units", [("Relative", "relative"), ("Absolute", "absolute")])
            self.decimal("target_size", "Target Size", .000001, 1e6, 6, step=.01)
            self.spin("iterations", "Iterations", 1, 100)
            self.decimal("coarse_scale", "Houdini 粗重网格边长倍率", 1, 4, 6, step=.05)
            self.check("smoothing", "Smoothing")
            self.decimal("feature_angle", "Feature Angle", 0, 180, 1, "°")
            self.check("reproject", "Reproject")
            self.decimal("max_deviation", "Max Deviation", .000001, 1, 6)
        elif node.kind == "reduce":
            self.combo("target_mode", "Target Mode", [("Percentage", "percentage"), ("Face Count", "count")])
            self.decimal("keep_percent", "Keep Percent", .01, 100, 2, "%")
            self.spin("target_count", "Target Count", 4, 10000000, 100)
            self.check("preserve_boundary", "Preserve Boundary")
            self.decimal("boundary_weight", "Boundary Weight", .000001, 10000, 4)
            self.check("preserve_topology", "Preserve Topology")
            self.check("preserve_normal", "Preserve Normals")
            self.decimal("quality_threshold", "Quality Threshold", 0, 1, 3)
            self.decimal("planar_weight", "Planar Weight", 0, 100, 5, step=.001)
        elif node.kind == "tetmesh":
            self.check("high_quality", "High Quality")
            self.check("use_base_size", "Use Base Size")
            self.decimal("base_size", "Base Size", .000001, 1e6, 6, step=.1)
            self.check("use_max_scale", "Limit Tet Size")
            self.decimal("max_tet_scale", "Max Tet Scale", .001, 1, 4)
            self.decimal("radius_edge_ratio", "Radius–Edge Ratio", 1.01, 10, 2, step=.1)
            self.decimal("min_dihedral", "Min Dihedral", 0, 20, 1, "°")
            self.check("allow_surface_modification", "Subdivide Surface")
            self.spin("optimization", "Optimization", 0, 10)
            self.spin("steiner_limit", "Steiner Limit", 0, 1000000, 1000)
        elif node.kind == "coacd":
            self.decimal("threshold", "Concavity Threshold", .001, 1, 4)
            self.spin("max_convex_hull", "Max Hulls", 1, 1000)
            self.combo("preprocess_mode", "Preprocess", [("Auto", "auto"), ("On", "on"), ("Off", "off")])
            self.spin("preprocess_resolution", "Preprocess Resolution", 20, 200)
            self.spin("resolution", "Resolution", 100, 100000, 100)
            self.spin("mcts_nodes", "MCTS Nodes", 1, 100)
            self.spin("mcts_iterations", "MCTS Iterations", 1, 1000)
            self.spin("mcts_max_depth", "MCTS Depth", 1, 10)
            self.check("pca", "PCA Alignment")
            self.check("merge", "Merge Hulls")
            self.spin("max_ch_vertex", "Max Hull Vertices", 4, 1024)
            self.spin("seed", "Seed", 0, 2147483647)
        elif node.kind == "polyhole":
            self.spin("max_hole_edges", "Max Hole Edges", 3, 100000)
            self.check("prevent_self_intersection", "Prevent Intersection")
            self.check("refine", "Refine Patch")
            self.decimal("refine_edge_percent", "Refine Edge Percent", .01, 100, 2, "%")
        elif node.kind == "surface_physics":
            self.combo("preset", "Material Preset", [(x, x) for x in [*PRESETS, "Custom"]], self.preset_changed)
            self.decimal("density", "Density", .001, 100000, 3, " kg/m³")
            self.decimal("thickness", "Thickness", .000001, 1., 6, " m")
            self.decimal("young_modulus", "Young’s Modulus", .01, 1e12, 2, " Pa")
            self.decimal("poisson_ratio", "Poisson Ratio", 0, .499, 3)
            self.decimal("friction", "Friction", 0, 2, 3)
            self.decimal("damping", "Damping", 0, 1, 3)
            self.decimal("scale", "Scale to Meters", .000001, 1000, 6)
        elif node.kind == "export_asset":
            self.line("asset_name", "Asset Name")
            self.combo("format", "Export Format", [("USD + JSON", "USD + JSON"), ("JSON", "JSON")])
        self.update_enabled_fields()

    def choose_local_path(self, directory):
        if directory:
            path = QFileDialog.getExistingDirectory(self.dialog_parent(), "Choose Local Folder")
        else:
            path, _ = QFileDialog.getOpenFileName(self.dialog_parent(), "Choose Local File")
        if path:
            self.fields["file_path"].setText(path)
            self.set_param("file_path", path)

    def choose_normalization_target(self, directory):
        if directory:
            path = QFileDialog.getExistingDirectory(self.dialog_parent(), "Choose Asset Folder")
        else:
            path, _ = QFileDialog.getOpenFileName(self.dialog_parent(), "Choose Asset File", "", "Asset files (*.obj *.fbx *.glb *.gltf *.usd *.usda *.usdc *.ply *.stl *.off)")
        if path:
            self.fields["target_file_path"].setText(path)
            self.set_param("target_file_path", path)

    def choose_skill(self):
        path, _ = QFileDialog.getOpenFileName(
            self.dialog_parent(), "选择 AgentSkill", "", "AgentSkill (SKILL.md);;Markdown (*.md)"
        )
        if path:
            self.fields["file"].setText(path)
            self.set_param("file", path)

    def choose_normalization_rules(self):
        path, _ = QFileDialog.getOpenFileName(self.dialog_parent(), "Choose Rules File", "", "Markdown (*.md)")
        if path:
            self.node.params.update(preset="custom", rules_file=str(Path(path).resolve()))
            self.sync_combo("preset", "custom")
            self.fields["rules_file"].setText(self.node.params["rules_file"])
            self.edited.emit()

    def normalization_preset_changed(self, preset):
        if preset == "deformablecloth":
            self.node.params["rules_file"] = ""
            self.fields["rules_file"].setText("")

    def view_normalization_rules(self):
        from ..normalization import read_rules
        try:
            content = read_rules(self.node.params)["content"]
        except (ValueError, OSError) as exc:
            content = str(exc)
        self.open_text_dialog("Normalization Rules", content)

    def set_json_param(self, key, text):
        try:
            value = json.loads(text)
        except ValueError:
            value = text
        self.set_param(key, value)

    def import_base_mesh(self):
        path, _ = QFileDialog.getOpenFileName(self.dialog_parent(), "Choose Model", "", "Models (*.obj *.fbx *.usd *.usda *.usdc)")
        if path:
            path = str(Path(path).resolve())
            self.fields["file"].setText(path)
            self.set_param("file", path)

    def update_enabled_fields(self):
        p, kind = self.node.params, self.node.kind
        enabled = {}
        if kind == "model_input":
            enabled = {"source_node": p["source_mode"] == "node", "file": p["source_mode"] == "file"}
        elif kind == "tripo":
            operation = OPERATIONS.get(p["operation"])
            self.sync_tripo_fields()
            applicable = self.applicable_tripo_fields()
            current = p.get("options", {})
            current = current.get(p["operation"], {}) if isinstance(current, dict) else {}
            current = current if isinstance(current, dict) else {}
            for key in TRIPO_FIELDS:
                unsupported = (current.get("model") == "P2-20260801" and
                               key in ("generate_parts", "smart_low_poly", "geometry_quality"))
                row = self.rows["native." + key]
                row.setToolTip("P2 原生低模不支持此字段" if unsupported else key)
                enabled["native." + key] = "native." + key in applicable and (not unsupported or key in current)
            enabled["prompt"] = operation is not None and (operation.source in ("prompt", "images") or p["operation"] == "texture")
            enabled["source"] = operation is not None and operation.source not in ("prompt", "")
            enabled["options"] = operation is not None and (bool(operation.fields) or operation.creates_task)
            try:
                count = len(native_options(p))
                self.fields["options"].setText(f"编辑 {count} 项…" if count else "编辑…")
            except ValueError:
                self.fields["options"].setText("修正原生参数…")
        elif kind == "remesh":
            enabled = dict.fromkeys(("iterations", "smoothing", "feature_angle", "reproject", "max_deviation"),
                                    p["mode"] != "equilateral_sheet")
            enabled["coarse_scale"] = p["mode"] == "houdini_uniform"
            if enabled["coarse_scale"]:
                enabled.update(dict.fromkeys(("feature_angle", "reproject", "max_deviation"), False))
        elif kind == "reduce":
            enabled = {"keep_percent": p["target_mode"] == "percentage", "target_count": p["target_mode"] == "count",
                       "boundary_weight": p["preserve_boundary"]}
        elif kind == "tetmesh":
            quality = p["high_quality"]
            enabled = {"use_base_size": quality, "base_size": quality and p["use_base_size"],
                       "use_max_scale": quality, "max_tet_scale": quality and p["use_max_scale"],
                       "radius_edge_ratio": quality, "min_dihedral": quality, "optimization": quality}
        elif kind == "polyhole":
            enabled = {"refine_edge_percent": p["refine"]}
        elif kind == "uv_layout":
            enabled = {"seam_edges": p["mode"] == "unwrap", "method": p["mode"] == "unwrap"}
        elif kind == "cloth_export":
            enabled = dict.fromkeys(("texture_directory", "source_front_axis"), p["format"] == "usd")
        if kind in NODE_PROVIDERS:
            for key in ("provider", "model", "effort"):
                if key in self.rows:
                    enabled[key] = not p.get("api_profile")
        for key in self.node.parameter_ports:
            if key in self.rows:
                connected = self.graph and any(edge.target == self.node.id and edge.input == "param_" + key
                                               for edge in self.graph.edges)
                enabled[key] = enabled.get(key, True) and not connected
        for key, active in enabled.items():
            self.rows[key].setEnabled(active)

    def sync_values(self):
        for key, field in self.fields.items():
            if key.startswith("native."):
                continue
            value = self.node.params[key]
            with QSignalBlocker(field):
                if isinstance(field, QLineEdit):
                    if field.text() != str(value) and not (key == "uri" and field.hasFocus()):
                        field.setText(str(value))
                        field.setCursorPosition(0)
                elif isinstance(field, QPlainTextEdit):
                    current = field.toPlainText()
                    if not isinstance(value, str):
                        try:
                            if json.loads(current) == value:
                                continue
                        except ValueError:
                            pass
                        value = json.dumps(value, ensure_ascii=False)
                    if current != value:
                        field.setPlainText(value)
                elif isinstance(field, QComboBox):
                    index = field.findData(value)
                    if index < 0:
                        field.addItem(str(value), value)
                        index = field.count() - 1
                    field.setCurrentIndex(index)
                elif isinstance(field, QCheckBox):
                    field.setChecked(bool(value))
                elif isinstance(field, (QSpinBox, QDoubleSpinBox)):
                    field.setValue(value)
                elif key == "files":
                    self.update_image_count()
        self.update_enabled_fields()

    def set_param(self, key, value, callback=None):
        if self.node.kind == "omniPath" and key == "uri" and not parameter_reference(value):
            try:
                value = normalize_uri(value, allow_empty=True)
            except ValueError as exc:
                self.fields[key].setText(self.node.params[key])
                self.message.emit(str(exc))
                return
            self.fields[key].setText(value)
        if self.node.params[key] == value:
            return
        self.node.params[key] = value
        if self.node.kind == "surface_physics" and key not in ("preset", "scale"):
            self.node.params["preset"] = "Custom"
            self.sync_combo("preset", "Custom")
        if callback:
            callback(value)
        self.update_enabled_fields()
        self.edited.emit()

    def choose_tripo_source(self):
        path, _ = QFileDialog.getOpenFileName(self.dialog_parent(), "选择 Tripo 输入")
        if path:
            self.fields["source"].setText(path)
            self.set_param("source", path)

    def add_tripo_fields(self):
        for key, (title, choices) in TRIPO_FIELDS.items():
            if choices is None:
                field = QLineEdit()
                field.setPlaceholderText("使用服务默认值")
                field.editingFinished.connect(lambda k=key, f=field: self.set_tripo_integer(k, f))
            else:
                field = ParameterComboBox()
                field.addItem("使用服务默认值", None)
                for value in choices:
                    name = ("开启" if value else "关闭") if isinstance(value, bool) else value
                    field.addItem(name, value)
                field.activated.connect(lambda _, k=key, f=field: self.set_tripo_option(k, f.currentData()))
            self.add_field("native." + key, title, field)
        self.sync_tripo_fields()

    def set_tripo_integer(self, key, field):
        try:
            value = int(field.text()) if field.text().strip() else None
        except ValueError:
            self.message.emit(f"{key} 需要整数")
            self.sync_tripo_fields()
            return
        self.set_tripo_option(key, value)

    def set_tripo_option(self, key, value):
        params = self.node.params
        operation = params["operation"]
        options = dict(native_options(params))
        if value is None:
            options.pop(key, None)
        else:
            options[key] = value
        self.set_param("options", {**params["options"], operation: options})

    def applicable_tripo_fields(self):
        operation = self.node.params.get("operation")
        if operation not in MODEL_OPERATIONS:
            return set()
        return {"native." + k for k in OPERATIONS[operation].fields.split(", ") if k in TRIPO_FIELDS}

    def sync_tripo_fields(self):
        try:
            options = native_options(self.node.params)
        except ValueError:
            options = {}
        for key in TRIPO_FIELDS:
            field = self.fields["native." + key]
            value = options.get(key)
            with QSignalBlocker(field):
                if isinstance(field, QComboBox):
                    index = field.findData(value)
                    if index < 0:
                        field.addItem(str(value), value)
                        index = field.count() - 1
                    field.setCurrentIndex(index)
                elif not field.hasFocus():
                    field.setText("" if value is None else str(value))

    def edit_tripo_options(self):
        params = self.node.params
        key = params["operation"]
        operation = OPERATIONS[key]
        stored = params["options"] if isinstance(params["options"], dict) else {}
        current = stored.get(key, DEFAULT_OPTIONS.get(key, {}))
        dialog = QDialog(self.dialog_parent())
        dialog.setWindowTitle(f"Tripo · {operation.label} · 原生参数")
        dialog.resize(600, 365)
        layout = QVBoxLayout(dialog)
        description = QLabel("使用 Tripo v3 字段名填写 JSON。省略的字段由 Tripo 使用默认值。")
        description.setWordWrap(True)
        layout.addWidget(description)
        editor = QPlainTextEdit(json.dumps(current, ensure_ascii=False, indent=2))
        editor.setAccessibleName("Tripo 原生请求 JSON")
        layout.addWidget(editor, 1)
        fields = QComboBox()
        fields.setAccessibleName("Tripo 原生字段")
        fields.addItems(operation.fields.split(", ") if operation.fields else [])
        insert = QPushButton("添加字段")
        insert.setEnabled(bool(fields.count()))
        tools = QHBoxLayout()
        tools.addWidget(fields, 1)
        tools.addWidget(insert)
        if key in MODEL_OPERATIONS or key == "convert":
            choices = QComboBox()
            choices.setAccessibleName("模型版本" if key in MODEL_OPERATIONS else "导出格式")
            choices.addItems((MODEL_VERSION, "v3.0-20250812", "v2.5-20250123", "P1-20260311", "P2-20260801")
                             if key in MODEL_OPERATIONS else EXPORT_FORMATS)
            choice_field = "model" if key in MODEL_OPERATIONS else "format"
            if isinstance(current, dict) and current.get(choice_field) in [choices.itemText(i) for i in range(choices.count())]:
                choices.setCurrentText(current[choice_field])
            choices.activated.connect(lambda _: change(choice_field, choices.currentText()))
            tools.addWidget(choices, 1)
        layout.addLayout(tools)
        status = QLabel()
        status.setWordWrap(True)
        layout.addWidget(status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(buttons)

        def read():
            try:
                value = json.loads(editor.toPlainText())
                if not isinstance(value, dict):
                    raise ValueError("需要一个 JSON 对象")
                native_options({"operation": key, "options": {key: value}})
            except ValueError as exc:
                status.setText(f"原生参数格式有误：{exc}")
                return None
            status.clear()
            return value

        def change(field, value=None):
            options = read()
            if options is not None:
                if value is None:
                    options.setdefault(field, None)
                else:
                    options[field] = value
                editor.setPlainText(json.dumps(options, ensure_ascii=False, indent=2))

        def save():
            value = read()
            if value is not None:
                self.set_param("options", {**stored, key: value})
                dialog.accept()

        insert.clicked.connect(lambda: change(fields.currentText()))
        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()
        dialog.deleteLater()

    def show_rows(self, mode, width):
        active = set()
        if mode == "full":
            active.update(self.rows)
        elif mode == "partial":
            active.update([key for key, row in self.rows.items() if row.isEnabledTo(self)][:self.PARTIAL_ROWS])
        if self.node.kind == "tripo":
            active = {k for k in active if not k.startswith("native.") or k in self.applicable_tripo_fields()}
        for key, row in self.rows.items():
            row.setVisible(key in active)
        count = len(active)
        height = count * self.ROW_HEIGHT + max(0, count - 1) * self.ROW_SPACING
        self.setFixedSize(width, height)
        return height

    def show_ai_parameters(self, outcome):
        cap = self.node.ai_cap
        enabled = cap and cap["enabled"]
        planned = set(cap["fields"]) if enabled and outcome is None else set()
        applied = (outcome or {}).get("parameters", {}) if enabled else {}
        for key, row in self.rows.items():
            role, hint = "", ""
            if key in applied:
                role = "applied"
                value = json.dumps(applied[key], ensure_ascii=False)
                hint = f"AI 本次采用值 {value} · 此处可编辑手动基准"
            elif key in planned:
                role = "planned"
                hint = "此字段由 AI 调参"
            field = self.fields[key]
            if (row.property("aiParameter") or "") != role:
                row.setProperty("aiParameter", role)
                row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, bool(role))
                for widget in (row, field):
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
                    widget.update()
            row.setToolTip(hint)
            field.setToolTip(hint)

    def add_field(self, key, title, field, button=None):
        row = QWidget()
        multiline = self.in_inspector and isinstance(field, QPlainTextEdit)
        height = 84 if multiline else self.ROW_HEIGHT
        row.setFixedHeight(height)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        label = QLabel(title)
        label.setFixedWidth(105)
        label.setBuddy(field)
        label.setToolTip(title)
        field.setAccessibleName(title)
        field.setMinimumWidth(0)
        field.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        field.setFixedHeight(height)
        layout.addWidget(label, alignment=Qt.AlignmentFlag.AlignTop if multiline else Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(field, 1)
        if button:
            layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignTop if multiline else Qt.AlignmentFlag.AlignVCenter)
        self.form.addWidget(row)
        self.rows[key], self.fields[key] = row, field

    def action_button(self, actions):
        button = QToolButton()
        button.setText("…")
        button.setFixedSize(22, self.ROW_HEIGHT)
        if len(actions) == 1:
            title, callback = actions[0]
            button.setToolTip(title)
            button.setAccessibleName(title)
            button.clicked.connect(callback)
        else:
            button.clicked.connect(lambda: show_parameter_menu(button, actions))
            button.setToolTip("More Options")
            button.setAccessibleName("More Options")
        return button

    def line(self, key, title, actions=()):
        field = QLineEdit(str(self.node.params[key]))
        field.setCursorPosition(0)
        if key == "uri":
            field.editingFinished.connect(lambda: self.set_param(key, field.text()))
        else:
            field.textEdited.connect(lambda value: self.set_param(key, value))
        self.add_field(key, title, field, self.action_button(actions) if actions else None)

    def text(self, key, title, *, json_value=False):
        value = self.node.params[key]
        edit = QPlainTextEdit(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
        if not self.in_inspector:
            edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            edit.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            edit.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        edit.setTabChangesFocus(True)
        edit.document().setDocumentMargin(2)
        if json_value:
            edit.textChanged.connect(lambda: self.set_json_param(key, edit.toPlainText()))
        else:
            edit.textChanged.connect(lambda: self.set_param(key, edit.toPlainText()))

        def open_editor():
            value = self.open_text_dialog(title, edit.toPlainText(), editable=True)
            if value is not None and value != edit.toPlainText():
                edit.setPlainText(value)

        self.add_field(key, title, edit, self.action_button([(f"Edit {title}…", open_editor)]))

    def combo(self, key, title, choices, callback=None):
        field = ParameterComboBox()
        for label, value in choices:
            field.addItem(label, value)
        value = self.node.params[key]
        index = field.findData(value)
        if index == -1:
            field.addItem(str(value), value)
            index = field.count() - 1
        field.setCurrentIndex(index)
        field.currentIndexChanged.connect(lambda _: self.set_param(key, field.currentData(), callback))
        self.add_field(key, title, field)

    def spin(self, key, title, low, high, step=1):
        field = QSpinBox()
        field.setRange(low, high)
        field.setSingleStep(step)
        field.setValue(int(self.node.params[key]))
        field.valueChanged.connect(lambda value: self.set_param(key, value))
        self.add_field(key, title, field)

    def decimal(self, key, title, low, high, precision, suffix="", step=None):
        field = QDoubleSpinBox()
        field.setDecimals(precision)
        field.setRange(low, high)
        field.setSuffix(suffix)
        field.setSingleStep(step if step is not None else max(low, .01 if high < 2 else 10))
        field.setValue(float(self.node.params[key]))
        field.valueChanged.connect(lambda value: self.set_param(key, value))
        self.add_field(key, title, field)

    def check(self, key, title):
        field = QCheckBox()
        field.setChecked(bool(self.node.params[key]))
        field.toggled.connect(lambda value: self.set_param(key, value))
        self.add_field(key, title, field)

    def tool_fields(self, tool):
        for field in tool.fields:
            key = field.name
            title = key.replace("_", " ").title()
            title = title.replace("Uv", "UV").replace("Pca", "PCA")
            kind = type(field.default)
            if self.node.kind == "cloth_export" and key == "format":
                self.combo(key, field.label, [(value.upper(), value) for value in field.choices])
            elif self.node.kind == "cloth_export" and key == "source_front_axis":
                self.combo(key, "USD 原料正面轴", [("默认" if not value else value, value) for value in field.choices])
            elif field.choices:
                self.combo(key, title, [(value, value) for value in field.choices])
            elif kind is bool:
                self.check(key, title)
            elif kind is int:
                self.spin(key, title, int(field.low), int(field.high))
            elif kind is float:
                self.decimal(key, title, field.low, field.high, 10, step=.01)
            elif kind in (list, dict):
                self.text(key, title, json_value=True)
            elif self.node.kind == "omniPath":
                self.line(key, "Nucleus URI", [("Nucleus 登录…", lambda: self.login_for_path("uri"))])
            elif self.node.kind == "deformable_surface_check" and key == "relative_file":
                self.line(key, "相对文件")
                self.fields[key].setPlaceholderText("留空自动查找 FBX / USD")
            elif self.node.kind == "mesh_import" and key == "file":
                self.line(key, "Mesh File", [("Choose Mesh…", self.import_base_mesh)])
            elif self.node.kind == "cloth_export" and key == "texture_directory":
                self.line(key, "USD 贴图目录", [
                    ("选择本地贴图目录…", lambda: self.choose_folder_parameter("texture_directory")),
                    ("Nucleus 登录…", lambda: self.login_for_path("texture_directory")),
                ])
            else:
                self.line(key, title)

    def choose_folder_parameter(self, key):
        folder = QFileDialog.getExistingDirectory(self.dialog_parent(), "选择目录")
        if folder:
            self.fields[key].setText(folder)
            self.set_param(key, folder)

    def login_for_path(self, key):
        try:
            params = self.graph.resolved_parameters(self.node) if self.graph else self.node.params
        except ValueError as exc:
            self.message.emit(str(exc))
            return
        self.nucleus_login.emit(params[key])

    def sync_combo(self, key, value):
        field = self.fields[key]
        with QSignalBlocker(field):
            field.setCurrentIndex(field.findData(value))

    def provider_changed(self, provider):
        defaults = {"Tripo": "v2.5-20250123", "Meshy": "meshy-7.1", "Claude": "claude-sonnet-4-5", "OpenAI": "gpt-4.1", "DeepSeek": "deepseek-flash"}
        value = defaults[provider]
        self.node.params["model"] = value
        self.fields["model"].setText(value)
        self.fields["model"].setCursorPosition(0)

    def preset_changed(self, preset):
        if preset in PRESETS:
            for key, value in PRESETS[preset].items():
                self.node.params[key] = value
                with QSignalBlocker(self.fields[key]):
                    self.fields[key].setValue(value)

    def import_model(self):
        path, _ = QFileDialog.getOpenFileName(self.dialog_parent(), "Choose Model", "", "Models (*.obj *.glb *.ply *.stl *.off)")
        if path:
            path = str(Path(path).resolve())
            self.node.params.update(source_mode="file", file=path)
            self.sync_combo("source_mode", "file")
            self.fields["file"].setText(path)
            self.update_enabled_fields()
            self.edited.emit()

    def dialog_parent(self):
        proxy = self.graphicsProxyWidget()
        views = proxy.scene().views() if proxy and proxy.scene() else []
        return views[0].window() if views else self

    def open_text_dialog(self, title, text, *, editable=False):
        dialog = QDialog(self.dialog_parent())
        dialog.setWindowTitle(title)
        dialog.resize(590, 320)
        layout = QVBoxLayout(dialog)
        editor = QPlainTextEdit(text)
        editor.setReadOnly(not editable)
        layout.addWidget(editor)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
            if editable else QDialogButtonBox.StandardButton.Close
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        result = editor.toPlainText() if dialog.exec() == QDialog.DialogCode.Accepted else None
        dialog.deleteLater()
        return result

    def image_files(self):
        count = QLineEdit()
        count.setReadOnly(True)
        self.add_field("files", "Reference Images", count, self.action_button([("Manage Images…", self.manage_images)]))
        self.update_image_count()

    def update_image_count(self):
        files = self.node.params["files"]
        self.fields["files"].setText(f"{len(files)} file(s)")

    def manage_images(self):
        from PIL import Image

        dialog = QDialog(self.dialog_parent())
        dialog.setWindowTitle("Reference Images")
        dialog.resize(460, 290)
        layout = QVBoxLayout(dialog)
        files = QListWidget()
        files.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        layout.addWidget(files)
        paths = list(self.node.params["files"])

        def populate():
            files.clear()
            for path in paths:
                files.addItem(Path(path).name)
                files.item(files.count() - 1).setToolTip(path)

        def add():
            selected, _ = QFileDialog.getOpenFileNames(
                dialog, "Import Reference Images", "",
                "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.gif);;All files (*)",
            )
            failures = []
            for path in selected:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    resolved = str(Path(path).resolve())
                    if resolved not in paths:
                        paths.append(resolved)
                except (OSError, ValueError):
                    failures.append(Path(path).name)
            populate()
            if failures:
                self.message.emit("Unable to read images: " + ", ".join(failures))

        def remove():
            for index in sorted((files.row(item) for item in files.selectedItems()), reverse=True):
                paths.pop(index)
            populate()

        actions = QHBoxLayout()
        for title, callback in (("Add Images…", add), ("Remove", remove)):
            button = QPushButton(title)
            button.clicked.connect(callback)
            actions.addWidget(button)
        layout.addLayout(actions)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        populate()
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.set_param("files", paths)
            self.update_image_count()
        dialog.deleteLater()

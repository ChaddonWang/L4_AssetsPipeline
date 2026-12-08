from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
import threading
from datetime import datetime
from functools import partial

from PySide6.QtCore import (Qt, QThread, Signal, QSignalBlocker, QTimer, QPointF, QRectF, QMimeData, QUrl,
                           QSettings, QLockFile, QStandardPaths, qVersion)
from PySide6.QtGui import QAction, QKeySequence, QShortcut, QDrag, QDesktopServices, QFont, QColor
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QToolBar, QSizePolicy, QSplitter, QDockWidget, QTreeWidget, QTreeWidgetItem, QLineEdit,
    QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QPlainTextEdit, QStackedWidget, QTabWidget, QFileDialog, QMessageBox, QMenu, QProgressBar,
    QListView, QListWidget, QListWidgetItem, QInputDialog, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView, QFrame, QDialog, QDialogButtonBox, QFormLayout)

from .. import __version__
from ..branding import CLOTH_SETTINGS, PRODUCT_DESCRIPTION, PRODUCT_NAME
from ..graph import (Graph, SPECS, CATEGORIES, BOUNDARY_KINDS, VARIABLE_TYPES, VIEW_BINDINGS,
                     PROJECT_SUFFIX, LEGACY_PROJECT_SUFFIX, demo_graph, model_source, view_output)
from ..base_specs import BASE_TOOLS
from ..billing import ProjectBilling, read_project_billing
from ..garment_pipeline import (GARMENT_TEMPLATE, NATIVE_GARMENT_TEMPLATE,
                                garment_native_template, TRIPO_GARMENT_TEMPLATE)
from ..cloth_pipeline import PRODUCTION_NAME, cloth_template
from ..cloth_workspace import CLOTH_NODES, check_project, demo as cloth_demo
from ..normalization_pipeline import NORMALIZATION_NAME, normalization_pipeline
from ..pipeline_templates import (MESH_GENERATE_TEMPLATE, mesh_generate_template, prepare_template,
                                  saved_template_names, template_path)
from ..surface_pipeline import SURFACE_ASSET_TEMPLATE, surface_asset_template
from ..result_cache import (ResultCache, cache_root, clear_node_cache, dependency_links, project_frozen_inputs,
                            related_nodes, save_project_cache)
from ..nucleus import authority
from ..engine import Executor, validate
from ..providers import APIConfig, Cancelled
from ..tripo import LEGACY_TRIPO_BASE, TRIPO_BASE
from ..api_profiles import NODE_PROVIDERS, compatible_profiles, save_profiles, upgrade_profiles
from ..credentials import keyring
from ..recognition import SKILL_NODES, output_schema, parse_outputs, project_skills, skill_display_name
from ..stage_validation import execution_with_validation_loops
from .branding import BrandMark, brand_icon
from .theme import icon
from .graph_view import (NETWORK_VIEW_MODES, NODE_MIME_TYPE, SKILL_DRAG_PREFIX, EdgeItem, GraphScene, GraphView, GroupVariableItem,
                         NodeItem, billing_label)
from .inspector import AICapDialog, Inspector, ConnectionsDialog
from .network_layout import arrange_nodes
from .mesh_features import FEATURE_LABELS, FeatureRequest
from .mesh_playback import MeshFrame
from .project_pages import ProjectPages
from .viewer import PreviewPanel


RIGID_PIPELINE_TEMPLATES = {
    "纯刚体": (),
    "铰链刚体": (MESH_GENERATE_TEMPLATE,),
    "线缆刚体": (),
}
PIPELINE_TEMPLATES = {
    "surface": (NATIVE_GARMENT_TEMPLATE, PRODUCTION_NAME, NORMALIZATION_NAME, SURFACE_ASSET_TEMPLATE),
    "volume": ("TetMesh",),
    "curve": ("File Path",),
    **RIGID_PIPELINE_TEMPLATES,
}
BUILTIN_TEMPLATE_NAMES = tuple(name for names in PIPELINE_TEMPLATES.values() for name in names)

TEMPLATE_NODES = {
    "TetMesh": (("mesh_import", "tetmesh"), "model"),
    "File Path": (("file_path",), None),
}


class RunWorker(QThread):
    node_status = Signal(str, str, object)
    preview_step = Signal(str, object, object, float, float)
    log = Signal(str)
    completed = Signal(dict, str)
    budget_status = Signal(dict)
    failed = Signal(str, bool)

    def __init__(self, graph, config, output, demo, targets=None, *, project_file=None):
        super().__init__()
        self.graph, self.config, self.output, self.demo, self.targets = graph, config, output, demo, targets
        self.project_file = project_file
        self.cancelled = threading.Event()

    def run(self):
        executor = Executor(self.graph, self.config, self.output, self.demo, self.cancelled,
                            lambda nid, state, result: self.node_status.emit(nid, state, result), self.log.emit,
                            self.budget_status.emit, project_file=self.project_file,
                            preview_step=self.preview_step.emit if self.graph.mesh_reference else None)
        executor.cache.force_nodes = getattr(self, "force_nodes", set())
        try:
            results, directory = executor.run(self.targets)
            self.completed.emit(results, directory)
        except Exception as exc:
            self.failed_directory = executor.run_dir
            self.failed.emit(self.config.redact(str(exc)), isinstance(exc, Cancelled))


class NodeLibrary(QTreeWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("nodeLibrary")
        self.setHeaderHidden(True)
        self.setIndentation(12)
        self.setDragEnabled(True)
        self.setRootIsDecorated(False)

    def startDrag(self, supported):
        item = self.currentItem()
        kind = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if not kind:
            return
        mime = QMimeData()
        mime.setData(NODE_MIME_TYPE, kind.encode())
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


class VariableList(QListWidget):
    def startDrag(self, supported):
        item = self.currentItem()
        if item is None:
            return
        mime = QMimeData()
        mime.setData(NODE_MIME_TYPE, ("variable:" + item.text()).encode())
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


class NodeSearch(QDialog):
    node_chosen = Signal(str)

    def __init__(self, nodes, parent):
        super().__init__(parent)
        self.setWindowTitle("查找画布节点")
        self.resize(460, 340)
        layout = QVBoxLayout(self)
        self.query = QLineEdit()
        self.query.setAccessibleName("搜索画布节点")
        self.query.setPlaceholderText("搜索节点名称、类型或 ID…")
        self.query.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        layout.addWidget(self.query)
        self.results = QListWidget()
        self.results.setAccessibleName("匹配的画布节点")
        self.results.setUniformItemSizes(True)
        layout.addWidget(self.results, 1)
        self.empty = QLabel("没有匹配的节点")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)

        duplicates = Counter(node.name.casefold() for node in nodes)
        self.entries = []
        for node in nodes:
            spec = SPECS[node.kind]
            label = node.name if node.name == spec.title else f"{node.name}  ·  {spec.title}"
            if duplicates[node.name.casefold()] > 1:
                label += f"  ·  {node.id[:6]}"
            searchable = " ".join((node.name, spec.title, spec.subtitle, node.kind, node.id)).casefold()
            self.entries.append((label, searchable, node.id))

        self.query.textChanged.connect(self.filter_nodes)
        self.query.returnPressed.connect(lambda: self.choose(self.results.currentItem()))
        self.results.itemClicked.connect(self.choose)
        self.results.itemActivated.connect(self.choose)
        for key, step in ((Qt.Key.Key_Up, -1), (Qt.Key.Key_Down, 1)):
            shortcut = QShortcut(QKeySequence(key), self.query)
            shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
            shortcut.activated.connect(lambda offset=step: self.move_selection(offset))
        self.filter_nodes("")
        self.query.setFocus()

    def filter_nodes(self, query):
        words = query.casefold().split()
        self.results.clear()
        for label, searchable, node_id in self.entries:
            if all(word in searchable for word in words):
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, node_id)
                self.results.addItem(item)
        self.results.setCurrentRow(0)
        has_matches = bool(self.results.count())
        self.results.setVisible(has_matches)
        self.empty.setVisible(not has_matches)

    def move_selection(self, step):
        if self.results.count():
            row = max(0, min(self.results.currentRow() + step, self.results.count() - 1))
            self.results.setCurrentRow(row)

    def choose(self, item):
        if item is not None and self.isVisible():
            node_id = item.data(Qt.ItemDataRole.UserRole)
            self.accept()
            self.node_chosen.emit(node_id)


class MainWindow(QMainWindow):
    # An already-running pre-unification hot-reload host still reads these.
    stage = None
    stage_buttons = ()

    def __init__(self, restoring=False, *, assistant_enabled=True, cloth_only=False):
        super().__init__()
        self.cloth_only = cloth_only
        self.description = "布料资产工作台" if cloth_only else PRODUCT_DESCRIPTION
        self.setWindowTitle(f"{PRODUCT_NAME} · {self.description}")
        self.setWindowIcon(brand_icon())
        self.resize(1680, 1020)
        self.setMinimumSize(1120, 740)
        self.setDockOptions(QMainWindow.DockOption.AnimatedDocks | QMainWindow.DockOption.AllowNestedDocks)
        namespace = CLOTH_SETTINGS if self.cloth_only else "AssetFactory"
        self.settings = QSettings("1011USD", namespace)
        self.keyring = partial(keyring, namespace=namespace) if self.cloth_only else keyring
        self.template_directory = Path(QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.GenericDataLocation)) / "1011usd" / "templates"
        if self.cloth_only:
            self.template_directory /= "cloth"
        self.config = APIConfig()
        saved_profiles = self.settings.value("api/profiles")
        if saved_profiles:
            try:
                profiles = json.loads(saved_profiles)
                if isinstance(profiles, dict):
                    self.config.profiles = upgrade_profiles(profiles, self.settings)
            except ValueError:
                pass
        if self.cloth_only:
            self.config.bases.pop("Meshy", None)
        for provider in self.config.bases:
            base = self.settings.value("api/" + provider)
            if provider == "Tripo" and base and base.rstrip("/") == LEGACY_TRIPO_BASE:
                base = TRIPO_BASE
                self.settings.setValue("api/Tripo", base)
            if base:
                self.config.bases[provider] = base
            if not restoring:
                try:
                    if secret := self.keyring(provider):
                        self.config.keys[provider] = secret
                except RuntimeError:
                    pass
        self.graph = cloth_demo() if self.cloth_only else demo_graph()
        self.path = None
        self.dirty = False
        self.results, self.states = {}, {}
        self.pinned_mesh_preview = None
        self.worker = None
        self._reload_controller = None
        self.pending_close = False
        self.last_output = ""
        self.last_billing = None
        self.project_billing = ProjectBilling()
        self.billing_running = False
        self.output_dir = Path(self.settings.value("output_dir", str(Path.cwd()/"outputs")))
        self.history = [self.graph.to_dict()]
        self.history_index = 0
        self.edit_timer = QTimer(self)
        self.edit_timer.setSingleShot(True)
        self.edit_timer.setInterval(400)
        self.edit_timer.timeout.connect(self.commit)
        from ..control.service import Workbench
        self.workbench = Workbench(self)
        self.make_menu()
        self.assistant = None
        self.assistant_enabled = assistant_enabled
        if not self.cloth_only:
            self.settings_menu = self.menuBar().addMenu("设置")
            from ..control.host import connection_settings
            self.settings_menu.addAction("本机 MCP / CLI 接入…", lambda: connection_settings(self))
        self.make_header()
        self.make_center()
        self.make_library()
        self.make_inspector()
        self.make_status()
        if self.assistant_enabled:
            from ..assistant.panel import AssistantPanel
            self.assistant = AssistantPanel(self)
        self.reload_scene()
        if not restoring:
            self.log(f"{PRODUCT_NAME} · {self.description} · v{__version__}")
            self.log("已载入离线布料网格示例。" if self.cloth_only else "已载入亚麻表面示例。")
            self.log("连接节点 → 配置参数 → 运行产线 → 导出资产包。")
            initial = "mesh_import" if self.cloth_only else "image_generate"
            self.select_node(next(n.id for n in self.graph.nodes.values() if n.kind == initial))
            QTimer.singleShot(150, self.view.fit_nodes)
        if self.cloth_only:
            self.scene.sync_view_bindings()
            self.history[0] = self.graph.to_dict()

    @property
    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    @property
    def reload_controller(self):
        return self._reload_controller

    @reload_controller.setter
    def reload_controller(self, controller):
        self._reload_controller = controller
        if controller is not None:
            self.project_pages.attach_reload_controller(controller)

    def action(self, title, callback, shortcut=None, icon_name=None):
        action = QAction(title, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        if icon_name:
            action.setIcon(icon(icon_name))
        action.triggered.connect(callback)
        return action

    def make_menu(self):
        file = self.menuBar().addMenu("文件")
        self.new_action = self.action("新建产线", self.new_project, "Ctrl+N")
        self.open_action = self.action("打开项目…", self.open_project, "Ctrl+O", "folder")
        self.save_action = self.action("保存项目", self.save_project, "Ctrl+S", "save")
        file.addActions([self.new_action, self.open_action, self.save_action])
        file.addAction(self.action("另存为…", lambda: self.save_project(True), "Ctrl+Shift+S"))
        file.addSeparator()
        file.addAction(self.action("载入示例产线", self.load_demo))
        file.addAction(self.action("设置输出目录…", self.choose_output))
        file.addSeparator()
        file.addAction("退出", self.close)
        edit = self.menuBar().addMenu("编辑")
        self.undo_action = self.action("撤销", self.undo, "Ctrl+Z")
        self.redo_action = self.action("重做", self.redo, "Ctrl+Shift+Z")
        edit.addActions([self.undo_action, self.redo_action])
        edit.addAction(self.action("将选择设为节点组…", self.configure_group, "Ctrl+G"))
        view = self.menuBar().addMenu("视图")
        view.addAction(self.action("查找画布节点…", self.find_node, "Ctrl+F", "search"))
        view.addAction(self.action("适应节点", lambda: self.view.fit_nodes(), "Ctrl+0"))
        self.view_menu = view
        view.addAction(self.action("快速重载", self.quick_reload, "Ctrl+R", "reload"))
        self.auto_reload_action = QAction("自动热更新", self)
        self.auto_reload_action.setCheckable(True)
        self.auto_reload_action.setChecked(True)
        self.auto_reload_action.toggled.connect(self.set_auto_reload)
        view.addAction(self.auto_reload_action)
        run = self.menuBar().addMenu("产线")
        run.addAction(self.action("运行整条产线", lambda: self.run_pipeline(), "Ctrl+Return"))
        custom_menu = run.addMenu("插入自定义模板")
        custom_menu.aboutToShow.connect(lambda: self.fill_template_menu(custom_menu))
        run.addAction(self.action("API 连接设置…", self.connections))
        help_menu = self.menuBar().addMenu("帮助")
        help_menu.addAction("操作指南", self.help)
        help_menu.addAction(f"关于 {PRODUCT_NAME}", lambda: QMessageBox.about(
            self, PRODUCT_NAME, f"{PRODUCT_NAME} {__version__}\n{self.description}\nQt {qVersion()} / PySide6"))

    def toolbar(self, name, widget):
        bar = QToolBar(name)
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(widget)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
        return bar

    def make_header(self):
        header = QWidget()
        header.setObjectName("header")
        header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(header)
        row.setContentsMargins(16, 10, 17, 10)
        row.setSpacing(13)
        brand = QHBoxLayout()
        brand.setSpacing(8)
        brand.addWidget(BrandMark(), alignment=Qt.AlignmentFlag.AlignVCenter)
        identity = QVBoxLayout()
        identity.setSpacing(0)
        name = QLabel(PRODUCT_NAME)
        name.setObjectName("brandName")
        identity.addWidget(name)
        description = QLabel(self.description)
        description.setObjectName("brandDescription")
        identity.addWidget(description)
        brand.addLayout(identity)
        row.addLayout(brand)
        shelf = QWidget()
        shelf.setObjectName("moduleShelf")
        shelf_row = QHBoxLayout(shelf)
        shelf_row.setContentsMargins(12, 3, 5, 3)
        shelf_row.setSpacing(8)
        self.module_shelf = shelf
        self.module_buttons = {}
        self.template_panels = {}
        self.template_buttons = {}
        self.module_types = {"default": QButtonGroup(shelf), "rigid": QButtonGroup(shelf)}
        self.template_picker = QStackedWidget()
        self.template_picker.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        pipelines = {"surface": PIPELINE_TEMPLATES["surface"]} if self.cloth_only else PIPELINE_TEMPLATES
        for pipeline_type, templates in pipelines.items():
            panel = QWidget()
            templates_row = QHBoxLayout(panel)
            templates_row.setContentsMargins(0, 0, 0, 0)
            templates_row.setSpacing(6)
            for template in templates:
                choice = QPushButton(template)
                choice.setToolTip(f"将 {template} 添加到当前产线")
                choice.clicked.connect(lambda checked, name=template: self.add_template(name))
                templates_row.addWidget(choice)
                self.template_buttons[template] = choice
            if not templates:
                empty_label = QLabel("暂无模板")
                empty_label.setObjectName("moduleShelfLabel")
                templates_row.addWidget(empty_label)
            templates_row.addStretch(1)
            self.template_picker.addWidget(panel)
            self.template_panels[pipeline_type] = panel

            button = QPushButton(pipeline_type)
            button.setObjectName("moduleButton")
            button.setCheckable(True)
            group = "rigid" if pipeline_type in RIGID_PIPELINE_TEMPLATES else "default"
            types = self.module_types[group]
            button.setChecked(types.checkedButton() is None)
            types.addButton(button)
            button.clicked.connect(lambda checked, widget=panel: self.template_picker.setCurrentWidget(widget))
            shelf_row.addWidget(button)
            self.module_buttons[pipeline_type] = button
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.VLine)
        divider.setStyleSheet("color:#41454b;")
        shelf_row.addWidget(divider)
        templates_label = QLabel("产线模板")
        templates_label.setObjectName("moduleShelfLabel")
        shelf_row.addWidget(templates_label)
        shelf_row.addWidget(self.template_picker)
        row.addWidget(shelf)
        row.addStretch(1)
        save = QPushButton()
        save.setIcon(icon("save"))
        save.setToolTip("保存项目  Ctrl+S")
        save.clicked.connect(lambda: self.save_project())
        row.addWidget(save)
        self.api_button = QPushButton("API 连接")
        self.api_button.setIcon(icon("settings"))
        self.api_button.clicked.connect(self.connections)
        row.addWidget(self.api_button)
        self.reload_button = QPushButton("快速重载")
        self.reload_button.setObjectName("quickReload")
        self.reload_button.setIcon(icon("reload", "#dcad77"))
        self.reload_button.setToolTip("重新加载界面与节点代码，保留项目标签页和会话 · Ctrl+R")
        self.reload_button.clicked.connect(self.quick_reload)
        row.addWidget(self.reload_button)
        self.toolbar("工作台", header)
        self.addToolBarBreak()
        self.project_pages = ProjectPages(self)
        self.toolbar("项目标签页", self.project_pages)
        self.addToolBarBreak()
        controls = QWidget()
        controls.setObjectName("runControls")
        controls.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        run_row = QHBoxLayout(controls)
        run_row.setContentsMargins(17, 4, 16, 4)
        run_row.setSpacing(8)
        self.project_label = QLabel(self.graph.name)
        self.project_label.setObjectName("muted")
        run_row.addWidget(self.project_label)
        self.add_variable_button = QPushButton("变量 ＋")
        self.add_variable_button.setToolTip("从节点数据输出创建项目变量")
        self.add_variable_button.clicked.connect(self.create_variable)
        run_row.addWidget(self.add_variable_button)
        self.variable_list = VariableList()
        self.variable_list.setObjectName("projectVariables")
        self.variable_list.setAccessibleName("项目变量")
        self.variable_list.setFlow(QListView.Flow.LeftToRight)
        self.variable_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.variable_list.setFixedHeight(31)
        self.variable_list.setDragEnabled(True)
        self.variable_list.setSpacing(3)
        self.variable_list.setToolTip("单击查看当前值，拖入画布创建变量引用")
        self.variable_list.itemSelectionChanged.connect(self.variable_selection_changed)
        self.variable_list.itemDoubleClicked.connect(
            lambda item: self.add_node("variable:" + item.text(), self.view.mapToScene(self.view.viewport().rect().center())))
        self.variable_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.variable_list.customContextMenuRequested.connect(self.variable_menu)
        run_row.addWidget(self.variable_list, 1)
        self.budget_button = QPushButton("单次预算")
        self.budget_button.clicked.connect(self.configure_budget)
        run_row.addWidget(self.budget_button)
        self.mode = QComboBox()
        self.mode.addItem("演示模式 / Offline", True)
        self.mode.addItem("API 实时 / Live", False)
        self.mode.setMinimumWidth(175)
        self.mode.setToolTip("演示模式使用 AI 样例；显式运行 omniPath 仍会读取 Nucleus")
        run_row.addWidget(self.mode)
        self.stop_button = QPushButton()
        self.stop_button.setIcon(icon("stop"))
        self.stop_button.setToolTip("停止本地执行；已提交的云端任务可能继续运行")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        run_row.addWidget(self.stop_button)
        self.run_button = QPushButton("运行产线")
        self.run_button.setObjectName("primary")
        self.run_button.setIcon(icon("play", "#35271a"))
        self.run_button.setToolTip("运行当前产线的全部节点  Ctrl+Enter")
        self.run_button.clicked.connect(lambda: self.run_pipeline())
        run_row.addWidget(self.run_button)
        self.run_to_button = QPushButton("运行至选中节点")
        self.run_to_button.setToolTip("执行到选中节点，复用有效的上游缓存")
        self.run_to_button.setEnabled(False)
        self.run_to_button.clicked.connect(self.run_to_selected)
        run_row.addWidget(self.run_to_button)
        self.toolbar("流程", controls)

    def make_center(self):
        center = QSplitter(Qt.Orientation.Vertical)
        graph_panel = QWidget()
        layout = QVBoxLayout(graph_panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        top = QWidget()
        top.setStyleSheet("background:#292c31;")
        row = QHBoxLayout(top)
        row.setContentsMargins(13, 7, 10, 7)
        title = QLabel("NODE NETWORK")
        title.setObjectName("panelTitle")
        row.addWidget(title)
        self.crumb = QLabel()
        self.crumb.setObjectName("muted")
        row.addWidget(self.crumb)
        row.addStretch()
        row.addWidget(QLabel("视图模式"))
        self.network_view = QComboBox()
        self.network_view.setObjectName("networkViewMode")
        self.network_view.setAccessibleName("画布视图模式")
        self.network_view.setMinimumWidth(128)
        for key, label in NETWORK_VIEW_MODES.items():
            self.network_view.addItem(label, key)
        row.addWidget(self.network_view)
        self.project_cost = QLabel()
        self.project_cost.setObjectName("projectCost")
        self.project_cost.setAccessibleName("项目累计 AI 开销")
        row.addWidget(self.project_cost)
        self.node_count = QLabel()
        self.node_count.setObjectName("info")
        row.addWidget(self.node_count)
        self.layout_button = QPushButton("自动排版")
        self.layout_button.setObjectName("flat")
        self.layout_button.setToolTip("按依赖排列节点，保留上下分支、节点组和循环体")
        self.layout_button.clicked.connect(self.auto_layout)
        row.addWidget(self.layout_button)
        for name, hint, callback in [("undo", "撤销  Ctrl+Z", self.undo), ("fit", "适应画布  F", lambda: self.view.fit_nodes()), ("plus", "添加节点  Tab", lambda: self.add_menu())]:
            button = QPushButton()
            button.setObjectName("flat")
            button.setIcon(icon(name))
            button.setToolTip(hint)
            button.clicked.connect(callback)
            row.addWidget(button)
        layout.addWidget(top)
        self.scene = GraphScene()
        self.view = GraphView(self.scene, assistant_enabled=self.assistant_enabled)
        self.network_detail_camera = None
        self.network_view.currentIndexChanged.connect(self.change_network_view)
        self.scene.module_opened.connect(self.open_network_module)
        self.view.add_requested.connect(self.add_node)
        self.view.mount_skill_requested.connect(self.mount_node_skill)
        self.scene.remove_skill_requested.connect(self.remove_node_skill)
        self.view.menu_requested.connect(self.add_menu)
        self.view.save_template_requested.connect(self.save_template)
        self.view.delete_requested.connect(self.delete_selected)
        self.view.duplicate_requested.connect(self.duplicate)
        self.view.group_requested.connect(self.configure_group)
        self.view.cache_requested.connect(self.delete_run_cache)
        self.view.cap_bypass_requested.connect(self.set_cap_bypass)
        if self.assistant_enabled:
            self.view.assistant_requested.connect(lambda nid:self.assistant.pin_node(nid))
        self.view.mesh_reference_requested.connect(self.toggle_mesh_reference)
        self.scene.changed_graph.connect(self.commit)
        self.scene.parameters_edited.connect(self.on_edit)
        self.scene.parameter_selected.connect(self.select_parameter)
        self.scene.nucleus_login.connect(self.nucleus_login)
        self.scene.message.connect(self.notify)
        self.scene.selectionChanged.connect(self.selection_changed)
        layout.addWidget(self.view, 1)
        hint = QLabel("  白线：执行    彩色线：数据    按住 Y 划断连线    中键平移    滚轮 / Alt+右键横拖缩放    Tab 添加    F 适应")
        hint.setObjectName("eyebrow")
        hint.setFixedHeight(26)
        hint.setStyleSheet("background:#23262b;color:#6f7782;font-size:10px;")
        layout.addWidget(hint)
        center.addWidget(graph_panel)
        lower = QSplitter(Qt.Orientation.Horizontal)
        self.preview = PreviewPanel()
        self.preview.message.connect(self.notify)
        self.preview.pin_mesh_requested.connect(self.pin_mesh_preview)
        self.preview.mesh_presented.connect(self.on_mesh_presented)
        lower.addWidget(self.preview)
        self.log_tabs = QTabWidget()
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(3000)
        self.console.setStyleSheet("background:#202328;border:0;border-radius:0;font-family:'Noto Sans Mono CJK SC',monospace;font-size:10px;color:#929ca9;")
        self.log_tabs.addTab(self.console, "运行日志")
        self.tasks = QTableWidget(0, 3)
        self.tasks.setHorizontalHeaderLabels(["节点", "服务商", "状态"])
        self.tasks.verticalHeader().hide()
        self.tasks.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tasks.setColumnWidth(1, 78)
        self.tasks.setColumnWidth(2, 70)
        self.tasks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tasks.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tasks.setStyleSheet("QTableWidget{background:#23262b;border:0;gridline-color:#343a41;} QHeaderView::section{background:#292d33;color:#7f8894;border:0;padding:6px;}")
        self.tasks.cellDoubleClicked.connect(self.task_selected)
        self.log_tabs.addTab(self.tasks, "任务队列")
        self.preview.tabs.currentChanged.connect(self.preview_tab_changed)
        lower.addWidget(self.log_tabs)
        lower.setSizes([600, 390])
        center.addWidget(lower)
        center.setSizes([560, 310])
        center.setChildrenCollapsible(False)
        self.setCentralWidget(center)

    def preview_tab_changed(self, index):
        self.log_tabs.setVisible(index != self.preview.nucleus_tab)

    def make_library(self):
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(13, 12, 13, 13)
        layout.setSpacing(12)
        search = QLineEdit()
        search.setPlaceholderText("搜索节点…")
        search.addAction(icon("search"), QLineEdit.ActionPosition.LeadingPosition)
        search.textChanged.connect(self.filter_library)
        layout.addWidget(search)
        self.library = NodeLibrary()
        groups = [
            ("输入 / INPUT", ["image_input", "text_input", "file_path", "omniPath", "path_switch", "global_variables"]),
            ("AI 生成 / GENERATION", ["prompt_ai", "ai_recognize", "ai_validate", "text_to_image", "image_generate", "model_generate", "tripo", "asset_normalize"]),
            ("AgentSkill", ["agent_skill"]),
            ("流程 / CONTROL", ["switch", "exec_switch", "exec_gate", "foreach", "null"]),
            ("预览 / PREVIEW", VIEW_BINDINGS),
            ("物理 / PHYSICS", ["model_input", "surface_physics"]),
            ("输出 / OUTPUT", ["export_asset", "cloth_export", "write"]),
            ("BaseTools", [kind for kind in BASE_TOOLS if kind not in ("cloth_export", "write")]),
        ]
        for title, kinds in groups:
            if self.cloth_only:
                kinds = [kind for kind in kinds if kind in CLOTH_NODES]
            group = QTreeWidgetItem([title])
            group.setForeground(0, QColor("#d0ad89" if title == "BaseTools" else "#8793a1"))
            font = QFont()
            font.setPointSize(8)
            font.setBold(title == "BaseTools")
            group.setFont(0, font)
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.library.addTopLevelItem(group)
            for kind in kinds:
                spec = SPECS[kind]
                item = QTreeWidgetItem([" " + spec.title])
                item.setData(0, Qt.ItemDataRole.UserRole, kind)
                item.setIcon(0, icon("image" if kind in ("image_input", "image_generate", "text_to_image") else "cube" if "model" in kind or kind == "tripo" else "plus", spec.color))
                item.setToolTip(0, spec.subtitle + "\n双击添加，或拖入画布")
                group.addChild(item)
            if title == "AgentSkill":
                for path in project_skills(Path(__file__).resolve().parents[2]):
                    if self.cloth_only and "furniture" in path.parts:
                        continue
                    item = QTreeWidgetItem([" " + skill_display_name(path)])
                    item.setData(0, Qt.ItemDataRole.UserRole, f"{SKILL_DRAG_PREFIX}{path}")
                    item.setToolTip(0, f"{path}\n拖到 AI 节点以挂载，或拖到空白处创建 AgentSkill 节点")
                    group.addChild(item)
            group.setExpanded(True)
        self.library.itemDoubleClicked.connect(self.library_add)
        layout.addWidget(self.library, 1)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#383e44;")
        layout.addWidget(line)
        label = QLabel("资产类别 / ASSET CLASS")
        label.setObjectName("eyebrow")
        layout.addWidget(label)
        self.category_buttons = {}
        categories = QButtonGroup(body)
        for key in (("deformable",) if self.cloth_only else CATEGORIES):
            button = QPushButton(key)
            button.setObjectName("categoryButton")
            button.setCheckable(True)
            button.clicked.connect(lambda checked, category=key: self.set_category(category))
            categories.addButton(button)
            self.category_buttons[key] = button
            layout.addWidget(button)
        dock = QDockWidget("节点库  /  LIBRARY", self)
        dock.setObjectName("libraryDock")
        dock.setWidget(body)
        dock.setMinimumWidth(218)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.library_dock = dock
        self.view_menu.addAction(dock.toggleViewAction())

    def make_inspector(self):
        self.inspector = Inspector()
        self.inspector.edited.connect(self.on_edit)
        self.inspector.parameters_edited.connect(self.on_inspector_parameter_edit)
        self.inspector.message.connect(self.notify)
        self.inspector.nucleus_login.connect(self.nucleus_login)
        self.inspector.configure_contract.connect(self.configure_contract)
        self.inspector.configure_parameters.connect(self.configure_parameters)
        self.inspector.choose_profile.connect(self.choose_profile)
        self.inspector.configure_recovery.connect(self.configure_recovery)
        self.inspector.go_to_repair.connect(self.go_to_repair)
        self.inspector.run_node.connect(lambda nid: self.run_pipeline([nid]))
        self.inspector.show_result.connect(self.show_result)
        self.inspector.configure_cap.connect(self.configure_cap)
        self.inspector.open_view.connect(self.open_bound_view)
        dock = QDockWidget("属性  /  INSPECTOR", self)
        dock.setObjectName("inspectorDock")
        dock.setWidget(self.inspector)
        dock.setMinimumWidth(300)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.inspector_dock = dock
        self.resizeDocks([self.library_dock, dock], [225, 320], Qt.Orientation.Horizontal)
        self.view_menu.addAction(dock.toggleViewAction())

    def make_status(self):
        self.status = QLabel("  ●  就绪")
        self.status.setStyleSheet("color:#8ba394;")
        self.statusBar().addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.valueChanged.connect(self.view.minimap.set_progress)
        self.statusBar().addWidget(self.progress)
        self.output_button = QPushButton("打开输出目录 ↗")
        self.output_button.setObjectName("flat")
        self.output_button.clicked.connect(self.open_output)
        self.statusBar().addPermanentWidget(self.output_button)
        version = QLabel(f"  Qt {qVersion()}  ·  v{__version__}  ")
        version.setObjectName("eyebrow")
        self.statusBar().addPermanentWidget(version)

    def log(self, message):
        self.console.appendPlainText(datetime.now().strftime("%H:%M:%S") + "  " + self.config.redact(message))
        self.console.verticalScrollBar().setValue(self.console.verticalScrollBar().maximum())

    def notify(self, message):
        self.status.setText("  " + message)
        self.status.setStyleSheet("color:#d4af7f;")
        self.log(message)

    def update_budget_button(self):
        limit = self.graph.budget_usd
        limit_text = "不限" if limit is None else f"${limit:.4f}".rstrip("0").rstrip(".")
        summary = self.last_billing
        if summary is None:
            self.budget_button.setText("单次预算 · " + limit_text)
            self.budget_button.setToolTip("编辑当前项目的单次运行预算（USD）")
            return
        sign = "≈" if summary["estimated_calls"] else ""
        self.budget_button.setText(f"{sign}${summary['spent_usd']:.4f} / {limit_text}")
        self.budget_button.setToolTip(
            f"本次 API 费用（USD）：{sign}${summary['spent_usd']:.6f}\n"
            f"运行中已预留 ${summary['reserved_usd']:.6f}，未确认预留 ${summary['unconfirmed_usd']:.6f}\n"
            f"估算 {summary['estimated_calls']} 项，费用未知 {summary['unknown_calls']} 项，"
            f"预算拦截 {summary['blocked_calls']} 项"
        )

    def on_budget_status(self, summary):
        self.last_billing = summary
        self.update_budget_button()
        self.update_project_cost()

    def current_project_billing(self):
        if self.billing_running and self.last_billing is not None:
            return self.project_billing.with_run(self.last_billing)
        return self.project_billing

    def update_project_cost(self):
        total = self.current_project_billing()
        amount = billing_label({"amount": total.spent, "estimated": total.estimated})
        suffix = " + 未知" if total.unknown else ""
        self.project_cost.setText(f"项目 AI 开销 · {amount}{suffix}")
        sign = "≈" if total.estimated else ""
        self.project_cost.setToolTip(
            f"项目累计已记录费用（USD） · {sign}${total.spent:.6f}\n"
            f"{total.runs} 次运行 · {total.estimated} 项估算 · {total.unknown} 项费用未知"
        )

    def remember_billing_root(self):
        root = str(self.output_dir.resolve())
        roots = self.settings.value("billing/output_roots", [], type=list)
        if root not in roots:
            self.settings.setValue("billing/output_roots", [*roots, root])
            self.settings.sync()

    def refresh_project_cost(self):
        roots = self.settings.value("billing/output_roots", [], type=list)
        active_run = (self.last_billing or {}).get("run_id") if self.billing_running else None
        self.project_billing = read_project_billing([Path.cwd() / "outputs", self.output_dir, *roots],
                                                    self.graph, self.path, exclude_run=active_run)
        self.update_project_cost()

    def configure_budget(self):
        if self.busy:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("单次 API 预算")
        form = QFormLayout(dialog)
        enabled = QCheckBox("启用单次预算")
        enabled.setChecked(self.graph.budget_usd is not None)
        amount = QDoubleSpinBox()
        amount.setDecimals(4)
        amount.setRange(0, 100000)
        amount.setSingleStep(.05)
        amount.setPrefix("$")
        amount.setValue(self.graph.budget_usd if enabled.isChecked() else .25)
        amount.setEnabled(enabled.isChecked())
        enabled.toggled.connect(amount.setEnabled)
        hint = QLabel("每次运行重新计费。并行请求共享预算。启用后，无法核定金额上限的请求会在提交前拦截。")
        hint.setWordWrap(True)
        form.addRow(enabled)
        form.addRow("金额上限（USD）", amount)
        form.addRow(hint)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        form.addRow(actions)
        if dialog.exec():
            self.graph.budget_usd = amount.value() if enabled.isChecked() else None
            self.commit()

    def update_project_title(self):
        project = Path(self.path).stem if self.path else (
            "linen_study" if self.graph.name.startswith("Linen") else self.graph.name
        )
        self.crumb.setText(f"/ {project}")
        self.project_label.setText(self.graph.name + (" *" if self.dirty else ""))
        self.project_pages.refresh_title()
        self.update_budget_button()
        self.update_project_cost()

    def reload_scene(self, selected=None):
        self.inspector.api_config = self.config
        self.scene.api_config = self.config
        self.refresh_variables()
        self.preview.nucleus.retain(self.graph.nodes)
        self.scene.blockSignals(True)
        self.scene.frozen_nodes = set(self.frozen_project_inputs(self.graph))
        self.scene.load(self.graph, self.states, self.results)
        self.scene.blockSignals(False)
        self.refresh_asset_category()
        self.update_project_title()
        self.node_count.setText(f"{len(self.scene.node_items):02} nodes")
        self.update_tasks()
        self.undo_action.setEnabled(self.history_index > 0 and not self.busy)
        self.redo_action.setEnabled(self.history_index < len(self.history)-1 and not self.busy)
        if selected in self.scene.node_items:
            self.select_node(selected)
        else:
            self.selection_changed()

    def select_node(self, nid):
        self.scene.clearSelection()
        item = self.scene.node_items.get(nid)
        if item:
            item.setSelected(True)

    def find_node(self):
        dialog = NodeSearch(self.graph.nodes.values(), self)
        dialog.node_chosen.connect(self.focus_node)
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def focus_node(self, nid):
        if self.scene.network_view_mode == "modules":
            self.network_view.setCurrentIndex(self.network_view.findData("full"))
        if item := self.scene.node_items.get(nid):
            self.select_node(nid)
            self.view.preview_pan.stop()
            self.view.center_on_preview(item.sceneBoundingRect().center())
            self.activateWindow()
            self.view.setFocus()

    def change_network_view(self):
        mode = self.network_view.currentData()
        entering_modules = mode == "modules"
        self.view.preview_pan.stop()
        if entering_modules:
            self.network_detail_camera = (
                self.view.transform(), self.view.mapToScene(self.view.viewport().rect().center())
            )
        self.scene.set_network_view_mode(mode)
        self.layout_button.setEnabled(not self.busy and not entering_modules)
        if entering_modules:
            self.view.fit_nodes()
        elif self.network_detail_camera:
            transform, center = self.network_detail_camera
            self.view.setTransform(transform)
            self.view.centerOn(center)
            self.network_detail_camera = None
        self.view.minimap.update()
        self.view.viewport().update()

    def open_network_module(self, members):
        self.network_view.setCurrentIndex(self.network_view.findData("full"))
        area = QRectF()
        for nid in members:
            if item := self.scene.node_items.get(nid):
                item.setSelected(True)
                area = area.united(item.sceneBoundingRect())
        if not area.isEmpty():
            self.view.fitInView(area.adjusted(-65, -55, 65, 55), Qt.AspectRatioMode.KeepAspectRatio)
            if self.view.transform().m11() > 1.1:
                self.view.resetTransform()
                self.view.scale(1.1, 1.1)
                self.view.centerOn(area.center())
        self.view.minimap.update()

    def on_mesh_presented(self, nodes):
        previous = self.scene.mesh_preview_nodes
        self.scene.set_mesh_preview_nodes(nodes)
        if not nodes:
            self.view.preview_pan.stop()
        elif nodes != previous and (self.scene.status_timer.isActive() or self.preview.mesh_timer.isActive()):
            preferred = next((nid for nid in nodes if nid not in previous), None)
            self.view.follow_mesh_preview(nodes, preferred)

    def selection_changed(self, *, preserve_playback=False):
        from shiboken6 import isValid
        if not hasattr(self, "inspector") or not all(map(isValid, (self.scene, self.inspector, self.preview, self.variable_list))):
            return
        selected = self.scene.selectedItems()
        nodes = [item for item in selected if isinstance(item, NodeItem)]
        self.run_to_button.setEnabled(len(nodes) == 1 and not self.busy)
        node = nodes[0].node if nodes else None
        group_link = next((item.edge for item in selected if isinstance(item, GroupVariableItem)), None)
        if node or group_link is not None:
            with QSignalBlocker(self.variable_list):
                self.variable_list.clearSelection()
        variables = self.variable_list.selectedItems()
        labels = {key: field.accessibleName() for key, field in nodes[0].parameters.fields.items()} if nodes else {}
        self.inspector.show_node(node, self.graph, self.results, labels=labels,
                                 variable=variables[0].text() if variables else None,
                                 group_link=group_link if node is None else None)
        self.update_work_items()
        if self.preview.playback and not (preserve_playback or self.preview.mesh_timer.isActive()):
            self.preview.stop_mesh_playback()
        self.update_mesh_preview(node)
        switch = self.pinned_mesh_preview is None and self.preview.playback is None
        self.update_live_preview(node, activate=switch)
        if node and node.id in self.results:
            self.preview.show_result(self.results[node.id], switch=switch)
        elif node and node.kind == "asset_normalize":
            from ..normalization import default_outline
            self.preview.show_file_outline(default_outline(node.params), activate=switch)
        elif node and node.kind == "image_input":
            self.preview.show_result({"images": node.params["files"]}, switch=switch)

    def select_parameter(self, nid, key):
        if not self.inspector.node or self.inspector.node.id != nid:
            self.select_node(nid)
        self.inspector.select_value(key)

    def variable_selection_changed(self):
        if self.variable_list.selectedItems():
            with QSignalBlocker(self.scene):
                self.scene.clearSelection()
            self.scene.update()
        self.selection_changed()

    def update_work_items(self):
        node = self.inspector.node
        if node is None or node.kind not in ("foreach", "foreach_manager", "ai_validate"):
            return
        result = self.results.get(node.id, {})
        if node.kind == "ai_validate":
            self.inspector.show_validation_attempts(result)
            return
        if node.kind == "foreach_manager" and not result:
            edge = next((e for e in self.graph.edges if e.target == node.id and e.input == "work_items"), None)
            if edge:
                result = self.results.get(edge.source, {})
        self.inspector.work_items.set_items(result.get("work_items", []))

    def update_live_preview(self, node, *, activate=True):
        if node is None or node.kind != "omniLibPreview":
            self.preview.hide_nucleus()
            return
        edge = next((e for e in self.graph.edges if e.target == node.id and e.input == "omni_path"), None)
        try:
            uri = self.graph.resolved_parameters(self.graph.nodes[edge.source])["uri"] if edge else ""
            login = self.config.nucleus.get(authority(uri)) if uri else None
        except ValueError as exc:
            self.preview.show_nucleus(node.id, activate=activate)
            self.notify(str(exc))
            return
        if not uri:
            self.preview.show_nucleus(node.id, activate=activate)
            return
        self.preview.show_nucleus(node.id, uri, login, activate=activate)

    def mesh_preview_edge(self, node_id):
        node = self.graph.nodes.get(node_id)
        if node is None or node.kind != "mesh_preview":
            return None
        return next((edge for edge in self.graph.edges
                     if edge.target == node_id and edge.input == "model"
                     and view_output(self.graph.nodes[edge.source], node.kind, edge.output)), None)

    def preview_input_value(self, edge):
        if edge is None:
            return None
        source = self.graph.nodes[edge.source]
        value = self.results.get(source.id, {}).get(edge.output)
        if value is None and source.kind == "model_input":
            if source.params["source_mode"] == "file" and source.params["file"]:
                value = {"path": source.params["file"]}
            elif source.params["source_mode"] == "node":
                value = self.results.get(source.params["source_node"], {}).get("model")
        return value

    @staticmethod
    def preview_model(value):
        return value if isinstance(value, dict) and value.get("path") else None

    def mesh_preview_model(self, edge):
        return self.preview_model(self.preview_input_value(edge))

    def mesh_feature_inputs(self, node):
        return {edge.input: self.preview_input_value(edge) for edge in self.graph.edges
                if edge.target == node.id and (edge.input in {"model", "reference"}
                                                or edge.input.startswith("param_"))}

    def mesh_feature_request(self, node, model, result, inputs):
        if node.kind not in FEATURE_LABELS or not model:
            return None
        source = self.preview_model(inputs.get("model")) or {}
        reference = self.preview_model(inputs.get("reference")) or {}
        params = dict(node.params)
        params.update({key[6:]: value for key, value in inputs.items() if key.startswith("param_") and value is not None})
        params.update((result.get("ai_cap") or {}).get("parameters", {}))
        if model.get("operation") == node.kind:
            params.update(model.get("parameters", {}))
        report = result.get("report") or {}
        matched = result.get("pairs") or report.get("source_pairs") or ()
        return FeatureRequest(node.kind, params, report, "model" in result,
                              source.get("path") or model.get("source_path"), reference.get("path"), tuple(matched))

    def update_mesh_preview(self, node, *, activate=True):
        reference = self.graph.mesh_reference
        reference_changed = self.preview.reference_node_id != reference
        if self.preview.playback and not reference_changed:
            return
        if reference:
            ref_node = self.graph.nodes[reference]
            self.preview.set_mesh_reference(reference, ref_node.name,
                                            self.mesh_preview_model(self.mesh_preview_edge(reference)))
        elif self.preview.reference_node_id:
            self.preview.set_mesh_reference(None)
        edge = self.mesh_preview_edge(self.pinned_mesh_preview) if self.pinned_mesh_preview != reference else None
        if edge is None:
            self.pinned_mesh_preview = None
            if node and node.id != reference:
                edge = self.mesh_preview_edge(node.id)
        if edge is None:
            if node and node.kind in FEATURE_LABELS:
                result = self.results.get(node.id, {})
                inputs = self.mesh_feature_inputs(node)
                model = self.preview_model(result.get("model")) or self.preview_model(inputs.get("model"))
                if model:
                    self.preview.show_mesh(node.id, node.name, model, activate=activate, pinnable=False,
                                           features=self.mesh_feature_request(node, model, result, inputs))
                    return
            if reference and activate and (reference_changed or (node and node.id == reference)):
                self.preview.show_mesh(None, "", None)
            else:
                self.preview.hide_mesh()
            return
        owner = self.graph.nodes[edge.source]
        model = self.mesh_preview_model(edge)
        features = None
        if owner.kind in FEATURE_LABELS:
            inputs = self.mesh_feature_inputs(owner)
            model = model or self.preview_model(inputs.get("model"))
            features = self.mesh_feature_request(owner, model, self.results.get(owner.id, {}), inputs)
        self.preview.show_mesh(edge.target, self.graph.nodes[edge.target].name, model, features=features,
                               pinned=self.pinned_mesh_preview is not None, activate=activate and (
                                   self.pinned_mesh_preview is None or edge.target != self.preview.mesh_node_id))

    def toggle_mesh_reference(self, node_id):
        node = self.graph.nodes.get(node_id)
        if self.busy or node is None or node.kind != "mesh_preview":
            return
        previous = self.graph.mesh_reference
        self.graph.mesh_reference = None if previous == node_id else node_id
        for nid in (previous, node_id):
            if item := self.scene.node_items.get(nid):
                item.mesh_reference = nid == self.graph.mesh_reference
                item.update()
        self.commit()
        if self.graph.mesh_reference:
            self.preview.tabs.setCurrentIndex(self.preview.mesh_tab)

    def pin_mesh_preview(self, pinned):
        self.pinned_mesh_preview = self.preview.mesh_node_id if pinned else None
        self.update_mesh_preview(self.inspector.node)

    def on_inspector_parameter_edit(self, nid):
        if item := self.scene.node_items.get(nid):
            item.parameters.sync_values()
            item.adjust_height()
        self.on_edit(nid)

    def on_edit(self, nid=None):
        if self.busy:
            return
        self.dirty = True
        item = self.scene.node_items.get(nid) if nid else self.scene.node_items.get(
            self.inspector.node.id if self.inspector.node else None
        )
        if item:
            item.refresh()
            if item.node.kind == "asset_normalize":
                from ..normalization import default_outline
                self.preview.show_file_outline(default_outline(item.node.params), activate=self.pinned_mesh_preview is None)
            elif item.node.kind == "image_input":
                self.preview.show_result({"images": item.node.params["files"]}, switch=self.pinned_mesh_preview is None)
        self.update_project_title()
        self.inspector.refresh_values(self.graph, self.results)
        self.edit_timer.start()

    @staticmethod
    def semantic(data):
        value = copy.deepcopy(data)
        value.pop("category", None)
        value.pop("budget_usd", None)
        value.pop("billing_id", None)
        value.pop("groups", None)
        value.pop("mesh_reference", None)
        # Changing display-only bindings does not invalidate generated geometry.
        previews = {node["id"] for node in value["nodes"] if node["kind"] == "mesh_preview"}
        value["nodes"] = [node for node in value["nodes"] if node["id"] not in previews]
        value["edges"] = [edge for edge in value["edges"] if edge["target"] not in previews]
        for node in value["nodes"]:
            for key in ("x", "y", "name"):
                node.pop(key, None)
        return value

    def commit(self, *, finish_input=False):
        if self.busy:
            return
        if finish_input:
            editor = self.focusWidget()
            if isinstance(editor, QLineEdit):
                editor.clearFocus()
            focus = self.scene.focusItem()
            if focus:
                focus.clearFocus()
        self.edit_timer.stop()
        self.scene.sync_view_bindings()
        self.inspector.refresh_prompt_context(self.graph, self.results)
        data = self.graph.to_dict()
        previous = self.history[self.history_index]
        if previous.get("category") not in CATEGORIES:
            previous = Graph.from_dict(previous).to_dict()
            self.history[self.history_index] = previous
        if data == previous:
            return
        old_semantic, new_semantic = self.semantic(previous), self.semantic(data)
        if new_semantic != old_semantic:
            self.scene.update_loop_members()
            affected = self.changed_nodes(old_semantic, new_semantic)
            affected.update(nid for nid, state in self.states.items() if state == "running")
            self.results = {nid: result for nid, result in self.results.items() if nid not in affected}
            self.states = {nid: state for nid, state in self.states.items() if nid not in affected}
            self.inspector.output.clear()
            self.inspector.refresh_values(self.graph, self.results)
            self.update_work_items()
            for nid in affected:
                if item := self.scene.node_items.get(nid):
                    item.state, item.result = "idle", None
                    self.scene.present_node(item)
                    item.refresh()
            self.sync_ai_edges()
        self.history = self.history[:self.history_index+1] + [data]
        if len(self.history) > 101:
            self.history.pop(0)
        self.history_index = len(self.history)-1
        self.dirty = True
        self.update_project_title()
        self.undo_action.setEnabled(True)
        self.redo_action.setEnabled(False)
        self.node_count.setText(f"{len(self.scene.node_items):02} nodes")
        self.update_tasks()
        self.update_live_preview(self.inspector.node, activate=False)
        self.update_mesh_preview(self.inspector.node, activate=self.preview.mesh_node_id is None)

    def changed_nodes(self, previous, current):
        old = {node["id"]: node for node in previous["nodes"]}
        new = {node["id"]: node for node in current["nodes"]}
        changed = {nid for nid in old.keys() | new.keys() if old.get(nid) != new.get(nid)}
        def edges(data):
            return {(e["source"], e["output"], e["target"], e["input"]) for e in data["edges"]}

        changed.update(target for _, _, target, _ in edges(previous) ^ edges(current))
        old_vars, new_vars = previous.get("variables", {}), current.get("variables", {})
        changed.update(node["id"] for node in new.values() if node["kind"] == "variable_get"
                       and old_vars.get(node["params"]["variable"]) != new_vars.get(node["params"]["variable"]))
        links = dependency_links(self.graph)
        for nid in tuple(changed & links.keys()):
            changed.update(related_nodes(links, nid, "downstream"))
        changed.update(node.id for node in self.graph.nodes.values() if node.kind == "end")
        return changed

    def sync_ai_edges(self):
        self.scene.set_frozen_nodes(self.frozen_project_inputs(self.graph), self.results or None)

    def frozen_project_inputs(self, graph):
        root = cache_root(self.path, self.output_dir)
        return project_frozen_inputs(graph, root, self.output_dir, self.config)

    def project_cache_roots(self):
        roots = self.settings.value("billing/output_roots", [], type=list)
        return [*(Path(root).resolve() for root in roots), Path.cwd() / "outputs",
                self.output_dir.resolve(), cache_root(self.path, self.output_dir)]

    def delete_run_cache(self, node_id, direction):
        if self.busy or node_id not in self.graph.nodes:
            return
        if direction == "node":
            affected = {node_id}
        else:
            links = dependency_links(self.graph)
            for edge in self.graph.edges:
                if edge.output == "completed" and edge.source in self.scene.loop_scopes:
                    links[edge.target].update(self.scene.loop_scopes[edge.source])
            affected = related_nodes(links, node_id, direction)
            if not affected:
                self.notify("这个方向没有关联的节点")
                return
            label = "上游" if direction == "upstream" else "下游"
            confirm = QMessageBox.question(
                self, "删除节点缓存",
                f"删除「{self.graph.nodes[node_id].name}」{label} {len(affected)} 个节点的全部缓存版本？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            )
            if confirm != QMessageBox.StandardButton.Yes:
                return
        try:
            deleted = clear_node_cache(self.project_cache_roots(), affected)
        except OSError as exc:
            self.notify("删除缓存失败 · " + str(exc))
            return
        for nid in affected:
            self.results.pop(nid, None)
            self.states.pop(nid, None)
            item = self.scene.node_items[nid]
            item.state, item.result = "idle", None
            item.refresh()
        self.sync_ai_edges()
        self.selection_changed()
        self.update_tasks()
        self.notify("已删除节点缓存" if deleted else "没有可删除的节点缓存")

    def refresh_variables(self):
        selected = {item.text() for item in self.variable_list.selectedItems()}
        with QSignalBlocker(self.variable_list):
            self.variable_list.clear()
            for name, definition in self.graph.variables.items():
                item = QListWidgetItem(name)
                node = self.graph.nodes[definition["source"]]
                item.setToolTip(f"{node.name}.{definition['output']} · {definition['datatype']}")
                self.variable_list.addItem(item)
                if name in selected:
                    item.setSelected(True)

    def create_variable(self):
        if self.busy:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("创建项目变量")
        form = QFormLayout(dialog)
        name, source = QLineEdit(), QComboBox()
        selected = self.inspector.node
        for node in self.graph.nodes.values():
            if node.kind == "variable_get":
                continue
            for slot, datatype in node.output_ports.items():
                if datatype in VARIABLE_TYPES:
                    source.addItem(f"{node.name} · {slot} ({datatype})", (node.id, slot))
                    if selected is node and not name.text():
                        source.setCurrentIndex(source.count() - 1)
                        name.setText(slot)
        form.addRow("变量名称", name)
        form.addRow("数据来源", source)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        form.addRow(buttons)

        def save():
            if source.currentData() is None:
                return
            try:
                self.graph.define_variable(name.text().strip(), *source.currentData())
            except ValueError as exc:
                QMessageBox.warning(dialog, "项目变量", str(exc))
                return
            self.commit()
            self.refresh_variables()
            dialog.accept()

        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()

    def variable_menu(self, pos):
        item = self.variable_list.itemAt(pos)
        if item is None or self.busy:
            return
        name = item.text()
        menu = QMenu(self)
        remove = menu.addAction("移除变量及其引用")
        if menu.exec(self.variable_list.mapToGlobal(pos)) == remove:
            self.graph.remove_variable(name)
            self.commit()
            self.reload_scene()

    def configure_recovery(self, nid):
        if self.busy:
            return
        node = self.graph.nodes[nid]
        existing = {target: key for key, target in node.params["recovery_points"].items()}
        dialog = QDialog(self)
        dialog.setWindowTitle("设置修复入口")
        dialog.resize(480, 400)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("选择校验失败时可以回到的上游节点。"))
        choices = QListWidget()
        for target in self.graph.order([nid]):
            upstream = self.graph.nodes[target]
            if target == nid or upstream.kind in BOUNDARY_KINDS:
                continue
            item = QListWidgetItem(upstream.name)
            item.setData(Qt.ItemDataRole.UserRole, target)
            item.setCheckState(Qt.CheckState.Checked if target in existing else Qt.CheckState.Unchecked)
            choices.addItem(item)
        layout.addWidget(choices)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            points = {}
            for row in range(choices.count()):
                item = choices.item(row)
                if item.checkState() == Qt.CheckState.Checked:
                    target = item.data(Qt.ItemDataRole.UserRole)
                    points[existing.get(target, f"{item.text()} · {target[:6]}")] = target
            if len(points) > 16:
                self.notify("最多可选择 16 个修复入口")
                return
            node.set_recovery_points(points)
            self.commit()
            self.selection_changed()

    def go_to_repair(self, nid):
        if nid in self.scene.node_items:
            self.select_node(nid)
            self.view.ensureVisible(self.scene.node_items[nid])

    def configure_group(self, group_id=""):
        if self.busy:
            return
        group_id = group_id if isinstance(group_id, str) else ""
        group = self.graph.groups.get(group_id)
        selected = [item.node.id for item in self.scene.selectedItems() if isinstance(item, NodeItem)]
        if not group and not selected:
            self.notify("先选择要放进分区的节点")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("节点组")
        form = QFormLayout(dialog)
        title = QLineEdit(group["title"] if group else "")
        color = QColor(group["color"] if group else "#568baf")
        swatch = QPushButton("选择底色…")

        def choose_color():
            nonlocal color
            value = QColorDialog.getColor(color, dialog, "节点组底色")
            if value.isValid():
                color = value
                swatch.setText(color.name())

        swatch.setText(color.name())
        swatch.clicked.connect(choose_color)
        use_selection = QCheckBox("用当前选择替换组成员")
        use_selection.setEnabled(bool(selected))
        form.addRow("名称", title)
        form.addRow("底色", swatch)
        if group:
            form.addRow(use_selection)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        if group:
            remove = actions.addButton("移除分区", QDialogButtonBox.ButtonRole.DestructiveRole)
            remove.clicked.connect(lambda: dialog.done(2))
        form.addRow(actions)
        outcome = dialog.exec()
        if outcome == 2 and group:
            del self.graph.groups[group_id]
        elif outcome:
            members = selected if not group or use_selection.isChecked() else group["members"]
            try:
                self.graph.set_group(title.text(), color.name(), members, group_id)
            except ValueError as exc:
                self.notify(str(exc))
                return
        else:
            return
        self.commit()

    def choose_profile(self, nid, profile, analysis=False):
        # Committing refreshes the API tree and replaces the combo box.
        QTimer.singleShot(0, self, lambda: self.apply_api_profile(nid, profile, analysis))

    def apply_api_profile(self, nid, profile, analysis):
        node = self.graph.nodes.get(nid)
        if self.busy or node is None:
            return
        kind = "ai_cap" if analysis else node.kind
        settings = node.ai_cap if analysis else node.params
        if settings is None or kind not in NODE_PROVIDERS or settings.get("api_profile", "") == profile:
            return
        if profile and profile not in compatible_profiles(kind, self.config.profiles):
            return
        if analysis and not profile:
            settings.pop("api_profile", None)
        else:
            settings["api_profile"] = profile
        self.commit()
        if (item := self.scene.node_items.get(nid)) and item.parameters.fields:
            item.adjust_height()

    def configure_contract(self, nid):
        node = self.graph.nodes[nid]
        old = copy.deepcopy(node.params)
        if node.kind == "switch":
            values = sorted(VARIABLE_TYPES)
            datatype, ok = QInputDialog.getItem(self, "Switch 策略切换", "值类型", values,
                                                values.index(old["datatype"]), False)
            if not ok:
                return
            node.params["datatype"] = datatype
        else:
            dialog = QDialog(self)
            dialog.setWindowTitle("AI 识别 · 输出定义")
            dialog.resize(540, 400)
            form = QFormLayout(dialog)
            definition = QPlainTextEdit(json.dumps(old["outputs"], ensure_ascii=False, indent=2))
            example = QPlainTextEdit(json.dumps(old["offline_outputs"], ensure_ascii=False, indent=2))
            definition.setPlaceholderText('{"use_bind": "boolean", "notes": "text"}')
            form.addRow("输出 JSON", definition)
            form.addRow("类型", QLabel("boolean / integer / number / text / array / object"))
            form.addRow("离线样例 JSON", example)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
            form.addRow(buttons)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            if not dialog.exec():
                return
            try:
                fields = output_schema(json.loads(definition.toPlainText()))
                offline = json.loads(example.toPlainText() or "null")
                if offline is not None:
                    parse_outputs(offline, fields)
                node.params.update(outputs=fields, offline_outputs=offline)
            except ValueError as exc:
                self.notify(str(exc))
                return
        try:
            Graph.from_dict(self.graph.to_dict())
        except ValueError as exc:
            node.params = old
            self.notify(f"输出类型仍被连线或项目变量引用 · {exc}")
            return
        self.commit()
        self.reload_scene(nid)

    def configure_parameters(self, nid):
        node = self.graph.nodes[nid]
        dialog = QDialog(self)
        dialog.setWindowTitle("显示参数端口")
        form = QFormLayout(dialog)
        from PySide6.QtWidgets import QCheckBox
        fields = {}
        for name, datatype in node.connectable_parameters.items():
            field = QCheckBox(f"{name} · {datatype}")
            field.setChecked(name in node.parameter_ports)
            form.addRow(field)
            fields[name] = field
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        if dialog.exec():
            node.parameter_ports = [name for name, field in fields.items() if field.isChecked()]
            self.graph.edges = [e for e in self.graph.edges if e.target != nid or e.input in node.input_ports]
            self.commit()
            self.reload_scene(nid)

    def configure_cap(self, node_id):
        if self.busy:
            return
        node = self.graph.nodes[node_id]
        dialog = AICapDialog(node, self, self.config.profiles)
        if dialog.exec():
            node.ai_cap = dialog.cap
            self.refresh_cap(node_id)

    def set_cap_bypass(self, node_id, bypass):
        if self.busy:
            return
        node = self.graph.nodes[node_id]
        node.ai_cap = {**node.ai_cap, "enabled": not bypass}
        self.refresh_cap(node_id)

    def refresh_cap(self, node_id):
        if outcome := self.results.get(node_id):
            outcome.pop("ai_cap", None)
        self.commit()
        self.reload_scene(node_id)
        self.scene.node_items[node_id].focus_cap(True)

    def open_bound_view(self, node_id):
        if self.busy or node_id not in self.graph.nodes:
            return
        owner = self.graph.nodes[node_id]
        kind = next((kind for kind in VIEW_BINDINGS if view_output(owner, kind)), None)
        if kind is None:
            return
        viewer = next((viewer for source, viewer in self.graph.view_bindings()
                       if source == node_id and self.graph.nodes[viewer].kind == kind), None)
        if viewer is None:
            viewer = self.graph.add(kind, owner.x, owner.y).id
            self.graph.attach_view(owner.id, viewer)
            self.scene.add_node_item(self.graph.nodes[viewer])
            self.scene.add_edge_item(self.graph.edges[-1])
            self.commit()
        self.select_node(viewer)
        self.view.ensureVisible(self.scene.node_items[viewer])

    def undo(self):
        if self.busy:
            return
        self.commit()
        if self.history_index > 0:
            self.history_index -= 1
            self.restore_history()

    def auto_layout(self):
        if self.busy or self.scene.network_view_mode == "modules":
            return
        self.commit(finish_input=True)
        self.scene.update_loop_members()
        self.scene.set_node_positions(arrange_nodes(self.scene))
        area = self.scene.content_rect().adjusted(-1000, -600, 1000, 600)
        self.scene.setSceneRect(self.scene.sceneRect().united(area))
        self.commit()
        self.view.fit_nodes()

    def redo(self):
        if self.busy:
            return
        if self.history_index < len(self.history)-1:
            self.history_index += 1
            self.restore_history()

    def restore_history(self):
        data = self.history[self.history_index]
        if self.semantic(data) != self.semantic(self.graph.to_dict()):
            self.results, self.states = {}, {}
        billing_id = self.graph.billing_id
        self.graph = Graph.from_dict(data)
        self.graph.billing_id = billing_id
        self.dirty = True
        self.reload_scene()
        # Bound preview cards follow their owner. Restoring a snapshot can
        # recompute their offsets from its current widget heights.
        viewers = {viewer for _, viewer in self.graph.view_bindings()}
        for saved in data["nodes"]:
            if saved["id"] in viewers:
                node = self.graph.nodes[saved["id"]]
                saved.update(x=node.x, y=node.y)

    def set_category(self, category):
        if not self.busy and (not self.cloth_only or category == "deformable"):
            self.graph.category = category
            self.refresh_asset_category()
            self.commit()

    def refresh_asset_category(self):
        category = self.graph.category
        self.category_buttons[category].setChecked(True)
        group = "rigid" if category == "rigid" else "default"
        types = self.module_types[group]
        for button in self.module_buttons.values():
            button.setVisible(types.id(button) != -1)
        self.template_picker.setCurrentWidget(self.template_panels[types.checkedButton().text()])

    def filter_library(self, text):
        text = text.lower()
        for index in range(self.library.topLevelItemCount()):
            group = self.library.topLevelItem(index)
            visible = False
            for j in range(group.childCount()):
                child = group.child(j)
                kind = child.data(0, Qt.ItemDataRole.UserRole)
                spec = SPECS[kind.partition(":")[0]]
                match = text in (child.text(0) + kind + spec.subtitle).lower()
                child.setHidden(not match)
                visible |= match
            group.setHidden(not visible)

    def library_add(self, item, column):
        kind = item.data(0, Qt.ItemDataRole.UserRole)
        if kind:
            self.add_node(kind, self.view.mapToScene(self.view.viewport().rect().center()))

    def add_menu(self, pos=None):
        if self.busy:
            return
        if self.scene.network_view_mode == "modules":
            self.network_view.setCurrentIndex(self.network_view.findData("full"))
            pos = None
        if not isinstance(pos, QPointF):
            pos = self.view.mapToScene(self.view.viewport().rect().center())
        menu = QMenu(self)
        for kind, spec in SPECS.items():
            if kind in BOUNDARY_KINDS or kind == "variable_get":
                continue
            if self.cloth_only and kind not in CLOTH_NODES:
                continue
            menu.addAction(spec.title + "  /  " + spec.subtitle, lambda checked=False, k=kind: self.add_node(k, pos))
        menu.exec(self.view.mapToGlobal(self.view.mapFromScene(pos)))

    def add_node(self, kind, pos, owner_id=""):
        if self.busy:
            return
        if self.scene.network_view_mode == "modules":
            self.network_view.setCurrentIndex(self.network_view.findData("full"))
            pos = self.view.mapToScene(self.view.viewport().rect().center())
        skill = None
        if kind.startswith(SKILL_DRAG_PREFIX):
            skill = Path(kind.removeprefix(SKILL_DRAG_PREFIX))
            kind = "agent_skill"
        if self.cloth_only and kind not in CLOTH_NODES and not kind.startswith("variable:"):
            return
        if kind in BOUNDARY_KINDS:
            node = next(n for n in self.graph.nodes.values() if n.kind == kind)
            self.reload_scene(node.id)
            return
        if kind.startswith("variable:"):
            name = kind.removeprefix("variable:")
            if name not in self.graph.variables:
                return
            node = self.graph.add_variable_reference(name, pos.x()-122, pos.y()-65)
        else:
            offset_x, offset_y = (11, 10) if kind == "null" else (122, 65)
            node = self.graph.add(kind, pos.x()-offset_x, pos.y()-offset_y)
        if skill:
            node.params["file"] = str(skill)
            node.name = skill_display_name(skill)
        if owner_id:
            try:
                self.graph.attach_view(owner_id, node.id)
            except ValueError as exc:
                self.graph.remove(node.id)
                self.notify(str(exc))
                return
        if kind == "model_input":
            sources = [n.id for n in self.graph.nodes.values() if model_source(n)]
            if sources:
                node.params["source_node"] = sources[0]
        self.commit()
        self.reload_scene(node.id)

    def mount_node_skill(self, nid, path):
        node = self.graph.nodes.get(nid)
        if self.busy or node is None or node.kind not in SKILL_NODES or not path.strip():
            return
        files = node.params["skill_files"]
        if path in files:
            return
        self.commit_skill_edit(node, [*files, path])

    def remove_node_skill(self, nid, index):
        node = self.graph.nodes.get(nid)
        if self.busy or node is None or node.kind not in SKILL_NODES:
            return
        files = node.params["skill_files"]
        if 0 <= index < len(files):
            self.commit_skill_edit(node, files[:index] + files[index + 1:])

    def commit_skill_edit(self, node, files):
        node.params["skill_files"] = files
        self.scene.node_items[node.id].adjust_height()
        if self.inspector.node is node:
            self.inspector.update_skill_list(node)
        self.commit()

    def delete_selected(self):
        if self.busy:
            return
        protected = False
        for item in self.scene.selectedItems():
            if isinstance(item, NodeItem):
                protected |= not self.graph.remove(item.node.id)
            elif isinstance(item, GroupVariableItem):
                for edge in item.edges:
                    if edge in self.graph.edges:
                        self.graph.edges.remove(edge)
            elif isinstance(item, EdgeItem) and item.edge in self.graph.edges:
                self.graph.edges.remove(item.edge)
        self.commit()
        self.reload_scene()
        if protected:
            self.notify("Begin / End 是必需节点，已保留")

    def duplicate(self):
        if self.busy:
            return
        selected = [i.node for i in self.scene.selectedItems() if isinstance(i, NodeItem) and i.node.kind not in BOUNDARY_KINDS]
        selected_ids = {node.id for node in selected}
        selected.extend(self.graph.nodes[view] for owner, view in self.graph.view_bindings()
                        if owner in selected_ids and view not in selected_ids)
        mapping = {}
        for old in selected:
            new = self.graph.add(old.kind, old.x+40, old.y+55, **copy.deepcopy(old.params))
            new.ai_cap = copy.deepcopy(old.ai_cap)
            new.parameter_ports = list(old.parameter_ports)
            new.name = old.name + " 副本"
            mapping[old.id] = new.id
        for old in selected:
            copy_node = self.graph.nodes[mapping[old.id]]
            if old.kind == "ai_validate":
                copy_node.set_recovery_points({
                    key: mapping[target] for key, target in old.params["recovery_points"].items() if target in mapping
                })
        for edge in list(self.graph.edges):
            if edge.source in mapping and edge.target in mapping:
                self.graph.connect(mapping[edge.source], edge.output, mapping[edge.target], edge.input)
        self.commit()
        self.reload_scene(next(iter(mapping.values()), None))

    def reset_project(self, graph, path=None):
        if self.cloth_only:
            check_project(graph)
        self.workbench.reset()
        self.last_billing = None
        self.edit_timer.stop()
        graph.ensure_boundaries()
        self.graph, self.path = graph, path
        if path:
            recent = self.settings.value("control/recent", [], type=list)
            self.settings.setValue("control/recent", [str(path), *[p for p in recent if p != str(path)]][:20])
        self.scene.display_modes.clear()
        self.scene.group_variable_states.clear()
        self.results, self.states = {}, {}
        self.pinned_mesh_preview = None
        self.progress.setValue(0)
        self.view.minimap.set_progress(None)
        self.dirty = False
        self.last_output = ""
        self.history, self.history_index = [graph.to_dict()], 0
        self.preview.reset_result()
        self.refresh_project_cost()
        self.reload_scene(next(iter(graph.nodes), None))
        self.history[0] = graph.to_dict()
        if self.assistant is not None:
            self.assistant.changed_project()
        self.view.fit_nodes()

    def maybe_save(self):
        self.commit(finish_input=True)
        if not self.dirty:
            return True
        name = Path(self.path).stem if self.path else self.graph.name
        result = QMessageBox.question(self, "保存项目", f"「{name}」有未保存的更改。", QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
        if result == QMessageBox.StandardButton.Save:
            return self.save_project()
        return result == QMessageBox.StandardButton.Discard

    def new_project(self):
        if self.project_pages.available:
            self.project_pages.add(Graph())

    def load_demo(self):
        if self.project_pages.available:
            self.project_pages.add(cloth_demo() if self.cloth_only else demo_graph())

    def fill_template_menu(self, menu):
        menu.clear()
        for name in saved_template_names(self.template_directory):
            if name not in BUILTIN_TEMPLATE_NAMES:
                menu.addAction(name.replace("&", "&&"), lambda checked=False, name=name: self.add_template(name))
        if not menu.actions():
            menu.addAction("暂无自定义模板").setEnabled(False)

    def save_template(self):
        if self.busy:
            return
        names = list(dict.fromkeys((*BUILTIN_TEMPLATE_NAMES, *saved_template_names(self.template_directory))))
        name, accepted = QInputDialog.getItem(self, "将当前产线保存为模板",
                                             "输入新模板名称，或选择要覆盖的模板。", ["", *names], 0, True)
        if not accepted or self.busy:
            return
        name = name.strip()
        if not name:
            QMessageBox.warning(self, "保存模板", "请输入模板名称。")
            return
        path = template_path(self.template_directory, name)
        lock = QLockFile(str(path.with_suffix(".lock")))
        lock.setStaleLockTime(0)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not lock.tryLock(0):
                raise OSError("无法锁定模板文件，请稍后重试。")
            if name in BUILTIN_TEMPLATE_NAMES or path.exists():
                answer = QMessageBox.question(self, "覆盖模板", f"要用当前产线覆盖模板「{name}」吗？",
                                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                              QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes or self.busy:
                    return
            self.commit(finish_input=True)
            snapshot = copy.copy(self.graph)
            snapshot.name, snapshot.billing_id = name, None
            snapshot.save(path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "保存模板失败", str(exc))
            return
        finally:
            if lock.isLocked():
                lock.unlock()
        self.notify(f"已保存产线模板「{name}」")

    def add_template(self, template):
        if self.busy:
            return
        self.commit(finish_input=True)
        empty_project = self.path is None and all(node.kind in BOUNDARY_KINDS for node in self.graph.nodes.values())
        production = {
            NATIVE_GARMENT_TEMPLATE: (garment_native_template, "image_input"),
            PRODUCTION_NAME: (cloth_template, "path_switch"),
            NORMALIZATION_NAME: (partial(normalization_pipeline, include_batch=not self.cloth_only),
                                 "asset_normalize" if self.cloth_only else "foreach"),
            SURFACE_ASSET_TEMPLATE: (surface_asset_template, "omniPath"),
            MESH_GENERATE_TEMPLATE: (mesh_generate_template, "text_input"),
        }
        saved = template_path(self.template_directory, template)
        custom = saved.is_file()
        if custom:
            try:
                fragment = Graph.load(saved)
                if self.cloth_only:
                    check_project(fragment)
                prepare_template(fragment, self.graph)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                QMessageBox.warning(self, "载入模板失败", str(exc))
                return
            selected = next((node for node in fragment.nodes.values() if node.kind not in BOUNDARY_KINDS), None)
        elif template in production and (not self.cloth_only or template in PIPELINE_TEMPLATES["surface"]):
            build, selected_kind = production[template]
            fragment = build()
            selected = next(node for node in fragment.nodes.values() if node.kind == selected_kind)
        elif template in TEMPLATE_NODES and not self.cloth_only:
            fragment = Graph()
            kinds, port = TEMPLATE_NODES[template]
            nodes = [fragment.add(kind, 340 * index, 0) for index, kind in enumerate(kinds)]
            selected = nodes[-1]
            if port:
                fragment.connect(nodes[0].id, port, selected.id, port)
            elif template == "File Path":
                selected.name = "Curve"
        else:
            self.notify(f"找不到产线模板「{template}」")
            return
        if empty_project and (custom or template in (MESH_GENERATE_TEMPLATE, NATIVE_GARMENT_TEMPLATE, GARMENT_TEMPLATE, TRIPO_GARMENT_TEMPLATE)):
            self.graph.category = fragment.category
            self.refresh_asset_category()
        if empty_project and (custom or template in production):
            self.graph.name = fragment.name
            if self.graph.budget_usd is None:
                self.graph.budget_usd = fragment.budget_usd

        viewport = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        occupied = sorted(
            (item.sceneBoundingRect().adjusted(-24, -24, 24, 24) for item in self.scene.node_items.values()),
            key=lambda rect: rect.top(),
        )
        nodes = {node.id: node for node in fragment.nodes.values() if node.kind not in BOUNDARY_KINDS}
        self.graph.nodes.update(nodes)
        self.graph.variables.update(fragment.variables)
        if fragment.mesh_reference and not self.graph.mesh_reference:
            self.graph.mesh_reference = fragment.mesh_reference
        items = [self.scene.add_node_item(node) for node in nodes.values()]
        area = QRectF()
        for item in items:
            area = area.united(item.sceneBoundingRect())
        offset = QPointF()
        if items:
            initial = area.topLeft()
            width = min(area.width(), max(0, viewport.width() - 64))
            area.moveTopLeft(QPointF(viewport.center().x() - width / 2, viewport.top() + 32))
            for rect in occupied:
                if area.intersects(rect):
                    area.moveTop(rect.bottom())
            offset = area.topLeft() - initial
        for item in items:
            item.moveBy(offset.x(), offset.y())
        boundaries = {node.kind: node.id for node in self.graph.nodes.values() if node.kind in BOUNDARY_KINDS}
        ids = {node.id: boundaries.get(node.kind, node.id) for node in fragment.nodes.values()}
        if empty_project and (custom or template in (PRODUCTION_NAME, SURFACE_ASSET_TEMPLATE, MESH_GENERATE_TEMPLATE, NATIVE_GARMENT_TEMPLATE, GARMENT_TEMPLATE, TRIPO_GARMENT_TEMPLATE)):
            for node in fragment.nodes.values():
                if node.kind in BOUNDARY_KINDS:
                    self.scene.node_items[ids[node.id]].setPos(QPointF(node.x, node.y) + offset)
        for edge in fragment.edges:
            edge = replace(edge, source=ids[edge.source], target=ids[edge.target])
            if edge in self.graph.edges:
                continue
            self.graph.edges.append(edge)
            self.scene.add_edge_item(edge)
        for group in fragment.groups.values():
            members = [ids[nid] for nid in group["members"] if not custom or empty_project or nid in nodes]
            if members:
                self.graph.set_group(group["title"], group["color"], members)
        if fragment.groups:
            self.scene.update_groups()
        self.scene.setSceneRect(self.scene.sceneRect().united(area.adjusted(-1000, -600, 1000, 600)))
        self.commit()
        if fragment.variables:
            self.refresh_variables()
        if self.scene.network_view_mode == "modules":
            self.scene.sync_network_overview(rebuild=True)
        if selected:
            self.select_node(selected.id)
        if selected and template in production:
            self.view.ensureVisible(self.scene.node_items[selected.id])
        elif items:
            self.view.ensureVisible(area)

    def open_project(self):
        if not self.project_pages.available:
            return
        filters = f"产线项目 (*{PROJECT_SUFFIX} *{LEGACY_PROJECT_SUFFIX});;JSON (*.json)"
        path, _ = QFileDialog.getOpenFileName(self, "打开产线项目", "", filters)
        if not path:
            return
        try:
            self.project_pages.open_path(path)
            self.log("项目已打开: " + path)
        except Exception as exc:
            QMessageBox.warning(self, "打开失败", str(exc))

    def save_project(self, save_as=False):
        if self.busy:
            return False
        self.commit(finish_input=True)
        current = Path(self.path) if self.path else None
        default = (
            self.graph.name
            if self.graph.name in (PRODUCTION_NAME, SURFACE_ASSET_TEMPLATE, MESH_GENERATE_TEMPLATE, NATIVE_GARMENT_TEMPLATE, GARMENT_TEMPLATE, TRIPO_GARMENT_TEMPLATE)
            else "linen_study"
        )
        path = (current or Path.cwd() / default).with_suffix(PROJECT_SUFFIX)
        if current is None or save_as or (path != current and path.exists()):
            selected, _ = QFileDialog.getSaveFileName(self, "保存产线项目", str(path), f"产线项目 (*{PROJECT_SUFFIX})")
            if not selected:
                return False
            path = Path(selected)
            if path.suffix.lower() == LEGACY_PROJECT_SUFFIX:
                path = path.with_suffix(PROJECT_SUFFIX)
            elif path.suffix.lower() != PROJECT_SUFFIX:
                path = path.with_name(path.name + PROJECT_SUFFIX)
            if path != Path(selected) and path.exists():
                if QMessageBox.question(self, "覆盖项目", f"是否覆盖 {path.name}？") != QMessageBox.StandardButton.Yes:
                    return False
        if self.project_pages.contains_other_path(path):
            QMessageBox.warning(self, "保存失败", f"「{path.name}」已在另一个项目标签页中打开。")
            return False
        try:
            save_project_cache(self.graph, self.project_cache_roots(), cache_root(path, self.output_dir))
            self.graph.save(path)
            self.path, self.dirty = str(path), False
            if self.assistant is not None:
                self.assistant.saved_project(current)
            self.refresh_project_cost()
            self.update_project_title()
            self.log("项目已保存: " + str(path))
            return True
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return False

    def choose_output(self):
        if self.busy:
            return
        path = QFileDialog.getExistingDirectory(self, "设置输出目录", str(self.output_dir))
        if path:
            self.remember_billing_root()
            self.output_dir = Path(path)
            self.refresh_project_cost()
            self.sync_ai_edges()
            self.settings.setValue("output_dir", path)
            self.notify("输出目录: " + path)

    def connections(self):
        if self.busy:
            return
        if ConnectionsDialog(self.config, self, credential_store=self.keyring).exec():
            self.sync_ai_edges()
            for provider, base in self.config.bases.items():
                self.settings.setValue("api/" + provider, base)
            save_profiles(self.settings, self.config.profiles)
            self.reload_scene(self.inspector.node.id if self.inspector.node else None)
            self.notify("API 连接与模型模板已更新")

    def nucleus_login(self, uri):
        try:
            server = authority(uri)
        except ValueError as exc:
            self.notify(str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Nucleus 登录")
        dialog.setMinimumWidth(350)
        form = QFormLayout(dialog)
        form.addRow("服务器", QLabel(server))
        account = QLineEdit(self.config.nucleus.get(server, ("", ""))[0])
        password = QLineEdit()
        password.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("账号", account)
        form.addRow("密码", password)
        form.addRow(QLabel("账号和密码仅用于当前应用会话。"))
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        from_hub = actions.addButton("沿用 Hub 登录", QDialogButtonBox.ButtonRole.ResetRole)
        from_hub.clicked.connect(lambda: dialog.done(2))
        actions.rejected.connect(dialog.reject)
        actions.accepted.connect(dialog.accept)
        confirm = actions.button(QDialogButtonBox.StandardButton.Ok)

        def update_confirm():
            confirm.setEnabled(bool(account.text().strip() and password.text()))

        account.textChanged.connect(update_confirm)
        password.textChanged.connect(update_confirm)
        update_confirm()
        form.addRow(actions)
        result = dialog.exec()
        if result == 2:
            self.config.nucleus.pop(server, None)
            self.notify("将使用 OmniClient 默认登录会话")
        elif result == QDialog.DialogCode.Accepted:
            self.config.nucleus[server] = (account.text().strip(), password.text())
            self.notify("Nucleus 登录信息已更新，运行 omniPath 时验证连接")

    def ensure_reload_controller(self):
        if self.reload_controller is None:
            from PySide6.QtWidgets import QApplication
            from ..hot_reload import HotReloadController
            self.reload_controller = HotReloadController(QApplication.instance(), self)
        return self.reload_controller

    def quick_reload(self):
        self.ensure_reload_controller().request_reload()

    def set_auto_reload(self, enabled):
        self.ensure_reload_controller().set_automatic(enabled)

    def run_to_selected(self):
        nodes = [item.node.id for item in self.scene.selectedItems() if isinstance(item, NodeItem)]
        if len(nodes) == 1:
            self.run_pipeline(nodes)

    def run_pipeline(self, targets=None):
        if self.busy:
            return
        self.commit(finish_input=True)
        try:
            snapshot = Graph.from_dict(self.graph.to_dict())
            if self.cloth_only:
                check_project(snapshot)
            pinned = self.frozen_project_inputs(snapshot)
            order, bodies, validation_loops = execution_with_validation_loops(snapshot, targets, pinned)
            demo = self.mode.currentData()
            preflight = order if bodies or validation_loops else snapshot.order(targets, pinned, {})
            cache = ResultCache(cache_root(self.path, self.output_dir), demo=demo, config=self.config)
            validate(snapshot, preflight, self.config, demo, pinned, {}, cache=cache)
        except Exception as exc:
            self.notify("执行前检查: " + str(exc))
            QMessageBox.warning(self, "产线尚未就绪", str(exc))
            return
        active = set(order)
        if snapshot.mesh_reference:
            self.run_reference_edge = self.mesh_preview_edge(snapshot.mesh_reference)
            self.run_reference_loaded = False
            self.run_preview_ports = {}
            for edge in snapshot.edges:
                if snapshot.nodes[edge.target].kind == "mesh_preview" and edge.target != snapshot.mesh_reference:
                    self.run_preview_ports.setdefault(edge.source, []).append(edge.output)
            self.preview.start_mesh_playback(snapshot)
        self.results = {nid: result for nid, result in self.results.items() if targets and nid not in active}
        self.states = {nid: state for nid, state in self.states.items() if targets and nid not in active}
        self.inspector.refresh_values(self.graph, self.results)
        self.update_work_items()
        self.update_mesh_preview(self.inspector.node, activate=False)
        for nid, item in self.scene.node_items.items():
            if targets and nid not in active:
                continue
            item.state, item.result = "idle", None
            item.refresh()
        self.remember_billing_root()
        self.refresh_project_cost()
        self.last_billing = None
        self.billing_running = True
        self.worker = RunWorker(snapshot, copy.deepcopy(self.config), self.output_dir, demo, targets, project_file=self.path)
        self.worker.node_status.connect(self.on_node_status)
        self.worker.preview_step.connect(self.on_preview_step)
        self.worker.log.connect(self.log)
        self.worker.budget_status.connect(self.on_budget_status)
        self.worker.completed.connect(self.on_completed)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.on_finished)
        self.active_order = order
        self.set_running(True)
        self.status.setText("  ●  正在运行" + ("演示产线" if demo else " API 产线"))
        self.status.setStyleSheet("color:#d6ad77;")
        self.progress.setValue(0)
        self.view.minimap.set_progress(0)
        self.worker.force_nodes = self.workbench.force_next.intersection(active)
        self.workbench.force_next.difference_update(self.worker.force_nodes)
        self.workbench.started(self.worker, targets)
        if self.assistant is not None:
            self.assistant.track_run(self.worker)
        self.worker.start()

    def on_preview_step(self, node_id, result, inputs, started, finished):
        playback = self.preview.playback
        if playback is None:
            return
        playback.step_times[node_id] = started, finished
        node = self.graph.nodes[node_id]
        models = {port: model for port, datatype in node.output_ports.items()
                  if datatype == "model" and (model := self.preview_model(result.get(port)))}
        edge = self.run_reference_edge
        reference_port = edge.output if edge and edge.source == node_id else None
        if reference_port in models and not self.run_reference_loaded:
            reference = self.graph.nodes[edge.target]
            self.preview.set_mesh_reference(reference.id, reference.name, models[reference_port])
            self.run_reference_loaded = self.preview.reference.vertices is not None
        candidates = self.run_preview_ports.get(node_id, ())
        model = next((models[port] for port in (*candidates, *models)
                      if port in models and port != reference_port), None)
        if model is None and not reference_port and node.kind in FEATURE_LABELS:
            model = self.preview_model(inputs.get("model"))
        if model is not None:
            features = self.mesh_feature_request(node, model, result, inputs)
            self.preview.enqueue_mesh(MeshFrame(node_id, node.name, model, started, finished, features))

    def set_running(self, running):
        self.project_pages.setEnabled(not running)
        self.run_button.setEnabled(not running)
        self.run_to_button.setEnabled(not running and sum(isinstance(item, NodeItem) for item in self.scene.selectedItems()) == 1)
        self.scene.set_status_animation(running)
        if running and self.scene.mesh_preview_nodes:
            self.view.follow_mesh_preview(self.scene.mesh_preview_nodes)
        self.layout_button.setEnabled(not running and self.scene.network_view_mode != "modules")
        self.module_shelf.setEnabled(not running)
        self.add_variable_button.setEnabled(not running)
        self.variable_list.setEnabled(not running)
        for button in self.category_buttons.values():
            button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.api_button.setEnabled(not running)
        self.mode.setEnabled(not running)
        self.budget_button.setEnabled(not running)
        self.view.setEnabled(not running)
        self.library.setEnabled(not running)
        self.inspector.scroll.setEnabled(not running)
        self.inspector.set_api_profiles_enabled(not running)
        for action in (self.new_action, self.open_action, self.save_action, self.undo_action, self.redo_action):
            action.setEnabled(not running)

    def on_node_status(self, nid, state, result):
        self.states[nid] = state
        if result is not None:
            self.results[nid] = result
            self.inspector.refresh_values(self.graph, self.results)
            if "work_items" in result or "validation_loop" in result:
                self.update_work_items()
        item = self.scene.node_items.get(nid)
        if item:
            item.state, item.result = state, result
            item.refresh()
        if state in ("done", "warning", "skipped"):
            count = sum(self.states.get(i) in ("done", "warning", "skipped") for i in self.active_order)
            self.progress.setValue(round(count / len(self.active_order) * 100))
            if result:
                self.update_mesh_preview(self.inspector.node, activate=False)
                self.preview.show_result(result, switch=self.preview.tabs.currentIndex() not in (
                    self.preview.nucleus_tab, self.preview.mesh_tab
                ))
        if state in ("done", "warning") and any(n.kind in ("switch", "exec_switch") for n in self.graph.nodes.values()):
            self.scene.set_frozen_nodes(self.scene.frozen_nodes, self.results)
        self.update_tasks()

    def on_completed(self, results, directory):
        self.results.update(results)
        self.last_output = directory
        self.inspector.refresh_values(self.graph, self.results)
        self.update_mesh_preview(self.inspector.node, activate=False)
        self.status.setText("  ●  产线执行完成")
        self.status.setStyleSheet("color:#8db49e;")
        self.log("产线完成 · " + directory)
        packages = [r["package"] for r in results.values() if "package" in r]
        if packages:
            self.log("资产包: " + packages[-1])
        self.progress.setValue(100)

    def on_failed(self, message, cancelled):
        if self.worker and getattr(self.worker, "failed_directory", None):
            self.last_output = str(self.worker.failed_directory)
        self.notify(("已停止: " if cancelled else "执行失败: ") + message)
        self.log_tabs.setCurrentIndex(0)

    def on_finished(self):
        self.billing_running = False
        self.refresh_project_cost()
        self.set_running(False)
        self.sync_ai_edges()
        if self.preview.playback:
            self.preview.finish_mesh_playback()
        self.selection_changed(preserve_playback=True)
        self.undo_action.setEnabled(self.history_index > 0)
        self.redo_action.setEnabled(self.history_index < len(self.history)-1)
        if self.pending_close:
            self.close()

    def stop(self):
        if self.worker:
            self.worker.cancelled.set()
            self.stop_button.setEnabled(False)
            self.notify("正在停止，等待当前网络请求返回；已提交的云端任务可能继续执行")

    def update_tasks(self):
        if not hasattr(self, "tasks"):
            return
        self.task_ids = list(self.graph.nodes)
        self.tasks.setRowCount(len(self.task_ids))
        labels = {"idle": "等待", "running": "运行中", "done": "完成", "warning": "有警告",
                  "error": "失败", "cancelled": "已停止", "skipped": "跳过"}
        colors = {"done": "#9fbeab", "warning": "#e8c26f", "running": "#70b9ff"}
        for row, nid in enumerate(self.task_ids):
            node = self.graph.nodes[nid]
            state = self.states.get(nid, "idle")
            for col, value in enumerate([node.name, node.provider or "Local", labels[state]]):
                item = QTableWidgetItem(value)
                item.setForeground(QColor(colors.get(state, "#b7bec6")))
                self.tasks.setItem(row, col, item)

    def task_selected(self, row, col):
        nid = self.task_ids[row]
        self.select_node(nid)
        self.view.ensureVisible(self.scene.node_items[nid])

    def show_result(self, result):
        if "package" in result:
            QDesktopServices.openUrl(QUrl.fromLocalFile(result["package"]))
        else:
            self.preview.show_result(result, switch=self.pinned_mesh_preview is None)

    def open_output(self):
        path = Path(self.last_output) if self.last_output else self.output_dir
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def help(self):
        QMessageBox.information(self, "操作指南", "1. 左侧双击节点，或将节点拖入画布。\n2. 从右侧输出端口拖动到相同颜色的输入端口。\n3. 在节点卡片中编辑参数，点击右下角三横线图标，循环切换折叠、部分展开和完全展开。\n4. 先使用演示模式运行整条产线。\n5. 在 API 连接中填入密钥，切换 API 实时进行真实生成。\n\nTab 添加节点 · F 适应画布 · Delete 删除\nCtrl+D 复制 · Ctrl+Z 撤销 · Ctrl+Shift+Z 重做\nCtrl+S 保存 · Ctrl+Enter 运行\n中键 / 空格拖动画布，滚轮缩放\n3D 视口：左键旋转，Alt + 左键反转水平旋转，Alt + 中键拖动平移，Alt + 右键右拉推进、左拉远离\n滚轮缩放，左键双击重置视角。「线框」右侧的「透视」按钮开启为透视，关闭为正交。\n\n物理参数是作者配置数据，导出后仍需仿真引擎适配。")

    def closeEvent(self, event):
        if not self.project_pages.available:
            self.pending_close = True
            self.stop()
            event.ignore()
            return
        if self.inspector.skill_editor.drafts and QMessageBox.question(
            self, "技能文件尚未保存", "退出会丢弃尚未保存的技能文件草稿。仍要退出？",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Discard:
            self.pending_close = False
            event.ignore()
            return
        if self.project_pages.maybe_save_all():
            if self.assistant is not None:
                self.assistant.stop()
            self.preview.stop_mesh_playback()
            self.preview.hide_nucleus()
            self.preview.nucleus.stop()
            event.accept()
        else:
            self.pending_close = False
            event.ignore()

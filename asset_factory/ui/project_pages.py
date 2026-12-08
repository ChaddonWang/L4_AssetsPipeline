"""Project tabs for the shared workbench UI."""
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, QSize, Qt
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QTabBar, QToolButton, QWidget

from ..cloth_workspace import check_project
from ..graph import Graph
from .graph_view import GroupVariableItem, NodeItem
from .theme import icon


PROJECT_FIELDS = ("path", "dirty", "history", "history_index", "results", "states",
                  "last_output", "last_billing", "pinned_mesh_preview")
WORKBENCH_FIELDS = ("project_id", "focus", "runs", "requests", "active_run", "force_next")


class ProjectPages(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.pages = [None]  # The active project's state lives in MainWindow.
        self.active = 0
        self.setObjectName("projectPages")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 3, 16, 0)
        row.setSpacing(5)

        self.tabs = QTabBar()
        self.tabs.setObjectName("projectTabs")
        self.tabs.setAccessibleName("项目标签页")
        self.tabs.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideRight)
        self.tabs.setTabsClosable(True)
        self.tabs.addTab("")
        self.tabs.currentChanged.connect(self.switch)
        self.tabs.tabCloseRequested.connect(self.close_tab)
        row.addWidget(self.tabs)

        for symbol, label, callback in (("plus", "新建项目  Ctrl+N", window.new_project),
                                        ("folder", "打开项目  Ctrl+O", window.open_project)):
            button = QToolButton()
            button.setObjectName("projectTabAction")
            button.setIcon(icon(symbol))
            button.setIconSize(QSize(15, 15))
            button.setFixedSize(27, 25)
            button.setAccessibleName(label.split("  ")[0])
            button.setToolTip(label)
            button.clicked.connect(callback)
            row.addWidget(button)
        row.addStretch(1)
        self.refresh_title()

    @property
    def available(self):
        return self.isEnabled() and not self.window.busy

    def set_title(self, index, name, path, dirty):
        title = Path(path).stem if path else name
        self.tabs.setTabText(index, title.replace("&", "&&") + (" *" if dirty else ""))
        self.tabs.setTabToolTip(index, str(path) if path else name)

    def refresh_title(self):
        w = self.window
        self.set_title(self.active, w.graph.name, w.path, w.dirty)

    def attach_reload_controller(self, controller):
        # The stable reload host already restores the active project.
        session = getattr(controller, "project_page_session", None)
        if session is not None and self.pages is not session[0]:
            self.pages, self.active = session
            with QSignalBlocker(self.tabs):
                while self.tabs.count():
                    self.tabs.removeTab(self.tabs.count() - 1)
                for state in self.pages:
                    index = self.tabs.addTab("")
                    if state is not None:
                        self.set_title(index, state["graph"]["name"], state["path"], state["dirty"])
        self.sync_tabs()

    def sync_tabs(self):
        with QSignalBlocker(self.tabs):
            self.tabs.setCurrentIndex(self.active)
        self.refresh_title()
        if controller := self.window.reload_controller:
            controller.project_page_session = self.pages, self.active

    def path_index(self, path):
        path = Path(path).resolve()
        for index, state in enumerate(self.pages):
            other = self.window.path if index == self.active else state["path"]
            if other and Path(other).resolve() == path:
                return index
        return -1

    def contains_other_path(self, path):
        index = self.path_index(path)
        return index != -1 and index != self.active

    def open_path(self, path):
        path = Path(path).resolve()
        if (index := self.path_index(path)) != -1:
            self.tabs.setCurrentIndex(index)
        else:
            self.add(Graph.load(path), str(path))

    def capture(self):
        w = self.window
        w.commit(finish_input=True)
        selected = w.scene.selectedItems()
        return {
            **{key: getattr(w, key) for key in PROJECT_FIELDS},
            "graph": w.graph.to_dict(),
            "workbench": {key: getattr(w.workbench, key) for key in WORKBENCH_FIELDS},
            "mode": w.mode.currentIndex(),
            "display_modes": dict(w.scene.display_modes),
            "group_variable_states": dict(w.scene.group_variable_states),
            "network_mode": w.scene.network_view_mode,
            "detail_camera": w.network_detail_camera,
            "transform": w.view.transform(),
            "center": w.view.mapToScene(w.view.viewport().rect().center()),
            "nodes": {item.node.id: item.cap_focused for item in selected if isinstance(item, NodeItem)},
            "references": {item.key: item.selected_input for item in selected if isinstance(item, GroupVariableItem)},
            "log": w.console.toPlainText(),
            "log_tab": w.log_tabs.currentIndex(),
            "progress": w.progress.value(),
            "minimap_progress": w.view.minimap.progress,
            "status": (w.status.text(), w.status.styleSheet()),
            "preview_tab": w.preview.tabs.currentIndex(),
            "outline": w.preview.file_outline.outline,
            "images": [w.preview.images.itemData(i) for i in range(w.preview.images.count())],
            "image_index": w.preview.images.currentIndex(),
        }

    def prepare(self, network_mode, detail_camera):
        w = self.window
        w.view.preview_pan.stop()
        w.preview.stop_mesh_playback()
        w.scene.network_view_mode = network_mode
        with QSignalBlocker(w.network_view):
            w.network_view.setCurrentIndex(w.network_view.findData(network_mode))
        w.layout_button.setEnabled(network_mode != "modules")
        w.network_detail_camera = detail_camera

    def start(self, graph, path=None):
        w = self.window
        self.prepare("full", None)
        w.mode.setCurrentIndex(w.mode.findData(True))
        w.console.clear()
        w.log_tabs.setCurrentIndex(0)
        w.status.setText("  ●  就绪")
        w.status.setStyleSheet("color:#8ba394;")
        w.reset_project(graph, path)
        self.sync_tabs()

    def add(self, graph, path=None):
        if self.window.cloth_only:
            check_project(graph)
        self.pages[self.active] = self.capture()
        self.pages.append(None)
        with QSignalBlocker(self.tabs):
            self.active = self.tabs.addTab("")
        self.start(graph, path)

    def restore(self, index, graph):
        w = self.window
        state = self.pages[index]
        self.pages[index] = None
        self.active = index
        self.prepare(state["network_mode"], state["detail_camera"])
        w.preview.reset_result()
        w.graph = graph
        for key in PROJECT_FIELDS:
            setattr(w, key, state[key])
        w.workbench.reset()
        for key, value in state["workbench"].items():
            setattr(w.workbench, key, value)
        w.mode.setCurrentIndex(state["mode"])
        w.scene.display_modes = dict(state["display_modes"])
        w.scene.group_variable_states = dict(state["group_variable_states"])
        w.console.setPlainText(state["log"])
        w.log_tabs.setCurrentIndex(state["log_tab"])
        w.progress.setValue(state["progress"])
        w.view.minimap.set_progress(state["minimap_progress"])
        w.status.setText(state["status"][0])
        w.status.setStyleSheet(state["status"][1])
        w.refresh_project_cost()
        w.reload_scene()
        with QSignalBlocker(w.scene):
            for nid, cap_focused in state["nodes"].items():
                if item := w.scene.node_items.get(nid):
                    item.setSelected(True)
                    item.focus_cap(cap_focused)
            for key, selected_input in state["references"].items():
                if endpoint := w.scene.group_variables.get(key):
                    endpoint.selected_input = selected_input
                    endpoint.setSelected(True)
        w.scene.update_connection_highlights()
        w.selection_changed()
        if state["outline"]:
            w.preview.show_file_outline(state["outline"], activate=False)
        if state["images"]:
            w.preview.show_result({"images": state["images"]}, switch=False)
            w.preview.images.setCurrentIndex(state["image_index"])
        if w.preview.tabs.isTabVisible(state["preview_tab"]):
            w.preview.tabs.setCurrentIndex(state["preview_tab"])
        w.view.setTransform(state["transform"])
        w.view.centerOn(state["center"])
        w.view.minimap.update()
        w.assistant.changed_project()
        self.sync_tabs()

    def switch(self, index):
        if index == self.active or index < 0:
            return
        if not self.available:
            self.sync_tabs()
            return
        state = self.pages[index]
        graph = Graph.from_dict(state["graph"], project_file=state["path"])
        self.pages[self.active] = self.capture()
        self.restore(index, graph)

    def close_tab(self, index):
        w = self.window
        if not self.available:
            return
        if index != self.active and self.pages[index]["dirty"]:
            self.tabs.setCurrentIndex(index)
        if index == self.active and not w.maybe_save():
            return
        if len(self.pages) == 1:
            self.start(Graph())
            return
        self.pages.pop(index)
        with QSignalBlocker(self.tabs):
            self.tabs.removeTab(index)
        if index == self.active:
            index = min(index, len(self.pages) - 1)
            state = self.pages[index]
            self.restore(index, Graph.from_dict(state["graph"], project_file=state["path"]))
        else:
            if index < self.active:
                self.active -= 1
            self.sync_tabs()

    def maybe_save_all(self):
        w = self.window
        if not w.maybe_save():
            return False
        dirty = [i for i, state in enumerate(self.pages) if state is not None and state["dirty"]]
        for index in dirty:
            self.tabs.setCurrentIndex(index)
            if not w.maybe_save():
                return False
        return True

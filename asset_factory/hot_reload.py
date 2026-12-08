"""In-process source reload with a stable Qt host and transactional UI swap."""
from __future__ import annotations

import copy
import importlib
import importlib.abc
import importlib.util
from pathlib import Path
import sys

from PySide6.QtCore import QObject, QFileSystemWatcher, QTimer, Signal
from PySide6.QtWidgets import QApplication, QCheckBox, QSplitter


EXCLUDED = {"asset_factory", "asset_factory.app", "asset_factory.hot_reload"}


class SourceSnapshot(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Execute the checked source snapshot, bypassing timestamp-based .pyc caches."""
    def __init__(self, root):
        self.modules = {}
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            parts = list(path.relative_to(root).with_suffix("").parts)
            package = parts[-1] == "__init__"
            if package:
                parts.pop()
            name = ".".join(["asset_factory", *parts])
            if name not in EXCLUDED:
                self.modules[name] = (path, compile(path.read_bytes(), str(path), "exec"), package)

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            return None
        filename, _, package = self.modules[fullname]
        return importlib.util.spec_from_file_location(
            fullname, filename, loader=self,
            submodule_search_locations=[str(filename.parent)] if package else None)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        exec(self.modules[module.__name__][1], module.__dict__)


class HotReloadController(QObject):
    reloaded = Signal(bool, str)

    def __init__(self, app, window, *, source_root=None, watch=True):
        super().__init__(app)
        self.app, self.window = app, window
        self.root = Path(source_root or Path(__file__).parent).resolve()
        self.automatic = True
        self.pending = False
        self.reloading = False
        self.count = 0
        self.watcher = QFileSystemWatcher(self)
        self.watching = watch
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(650)
        self.debounce.timeout.connect(self.request_reload)
        self.retry = QTimer(self)
        self.retry.setSingleShot(True)
        self.retry.setInterval(300)
        self.retry.timeout.connect(self.request_reload)
        self.watcher.fileChanged.connect(self.source_changed)
        self.watcher.directoryChanged.connect(self.source_changed)
        self.attach(window)
        self.refresh_watch()
        app.aboutToQuit.connect(self.shutdown)

    def attach(self, window):
        self.window = window
        window.reload_controller = self
        window.auto_reload_action.blockSignals(True)
        window.auto_reload_action.setChecked(self.automatic)
        window.auto_reload_action.blockSignals(False)

    def refresh_watch(self):
        if not self.watching:
            return
        paths = {str(self.root)}
        for path in self.root.rglob("*.py"):
            if "__pycache__" not in path.parts and path.name not in ("app.py", "hot_reload.py"):
                paths.update((str(path), str(path.parent)))
        existing = set(self.watcher.files()) | set(self.watcher.directories())
        if existing - paths:
            self.watcher.removePaths(sorted(existing-paths))
        if paths - existing:
            self.watcher.addPaths(sorted(paths-existing))

    def source_changed(self, *_):
        self.refresh_watch()  # Editors often replace a file via an atomic rename.
        if self.automatic:
            self.debounce.start()

    def set_automatic(self, enabled):
        self.automatic = bool(enabled)
        self.window.auto_reload_action.blockSignals(True)
        self.window.auto_reload_action.setChecked(self.automatic)
        self.window.auto_reload_action.blockSignals(False)
        if not enabled:
            self.debounce.stop()
        self.window.notify("自动热更新已开启" if enabled else "自动热更新已关闭，可用右上角快速重载")

    def snapshot(self):
        w = self.window
        focus = w.focusWidget()
        if focus:
            focus.clearFocus()  # Flush pending QLineEdit.editingFinished values.
        w.commit()
        selected = [i.node.id for i in w.scene.selectedItems() if hasattr(i, "node") and hasattr(i.node, "id")]
        skill_editor = getattr(w.inspector, "skill_editor", None)
        mesh_keys = ("vertices", "faces", "yaw", "pitch", "zoom", "perspective", "wireframe", "name", "demo", "counts",
                     "volume_points", "tetrahedra", "face_colors", "tet_count", "center", "extent",
                     "bounds", "features", "feature_label")
        return {
            "graph": w.graph.to_dict(), "path": w.path, "dirty": w.dirty,
            "results": copy.deepcopy(w.results), "states": dict(w.states),
            "history": copy.deepcopy(w.history), "history_index": w.history_index,
            "keys": dict(w.config.keys), "bases": dict(w.config.bases),
            "profiles": copy.deepcopy(getattr(w.config, "profiles", None)),
            "nucleus": dict(getattr(w.config, "nucleus", {})),
            "output_dir": w.output_dir, "last_output": w.last_output, "mode": w.mode.currentData(),
            "geometry": w.saveGeometry(), "docks": w.saveState(),
            "splitters": [s.sizes() for s in w.findChildren(QSplitter)],
            "selected": selected, "transform": w.view.transform(),
            "selected_ai_caps": [nid for nid in selected if getattr(w.scene.node_items[nid], "cap_focused", False)],
            "display_modes": dict(getattr(w.scene, "display_modes", {})),
            "network_view_mode": getattr(w.scene, "network_view_mode", "full"),
            "network_detail_camera": getattr(w, "network_detail_camera", None),
            "group_variable_states": copy.deepcopy(getattr(w.scene, "group_variable_states", {})),
            "selected_group_variables": [key for key, item in getattr(w.scene, "group_variables", {}).items() if item.isSelected()],
            "center": w.view.mapToScene(w.view.viewport().rect().center()),
            "log": w.console.toPlainText(), "log_tab": w.log_tabs.currentIndex(),
            "skill_drafts": dict(skill_editor.drafts) if skill_editor else {},
            "inspector_tab": w.inspector.tabs.currentIndex(),
            "inspector_scroll": w.inspector.scroll.verticalScrollBar().value(),
            "preview_tab": w.preview.tabs.currentIndex(), "filename": w.preview.filename.text(),
            "pinned_mesh_preview": getattr(w, "pinned_mesh_preview", None),
            "file_outline": copy.deepcopy(getattr(w.preview, "file_outline", None).outline) if hasattr(w.preview, "file_outline") else None,
            "mesh": {k: getattr(w.preview.mesh, k) for k in mesh_keys if hasattr(w.preview.mesh, k)},
            "images": [(w.preview.images.itemText(i), w.preview.images.itemData(i)) for i in range(w.preview.images.count())],
            "image_index": w.preview.images.currentIndex(), "pixmap": w.preview.image.pix,
            "slice": w.preview.slice_slider.value() if hasattr(w.preview, "slice_slider") else 100,
            "progress": w.progress.value(),
            "last_billing": getattr(w, "last_billing", None),
        }

    def restore(self, w, state):
        graph_module = importlib.import_module("asset_factory.graph")
        provider_module = importlib.import_module("asset_factory.providers")
        profiles_module = importlib.import_module("asset_factory.api_profiles")
        w.graph = graph_module.Graph.from_dict(state["graph"], project_file=state["path"])
        for name in ("path", "dirty", "results", "states", "history", "history_index", "output_dir", "last_output"):
            setattr(w, name, state[name])
        w.config = provider_module.APIConfig(keys=state["keys"], bases=state["bases"], nucleus=state["nucleus"])
        if state.get("profiles") is not None:
            w.config.profiles = profiles_module.upgrade_profiles(state["profiles"], w.settings)
        w.mode.setCurrentIndex(w.mode.findData(state["mode"]))
        w.scene.display_modes.update(state.get("display_modes", {}))
        w.scene.group_variable_states.update(state.get("group_variable_states", {}))
        if hasattr(w, "pinned_mesh_preview"):
            w.pinned_mesh_preview = state.get("pinned_mesh_preview")
        if hasattr(w.inspector, "skill_editor"):
            w.inspector.skill_editor.drafts.update(state.get("skill_drafts", {}))
        w.reload_scene()
        if hasattr(w, "network_view"):
            w.network_view.setCurrentIndex(w.network_view.findData(state.get("network_view_mode", "full")))
            w.network_detail_camera = state.get("network_detail_camera")
        for nid in state["selected"]:
            if nid in w.scene.node_items:
                item = w.scene.node_items[nid]
                item.setSelected(True)
                if nid in state.get("selected_ai_caps", ()):
                    item.focus_cap(True)
        for key in state.get("selected_group_variables", []):
            if key in w.scene.group_variables:
                w.scene.group_variables[key].setSelected(True)
        w.inspector.tabs.setCurrentIndex(state["inspector_tab"])
        w.restoreGeometry(state["geometry"])
        w.restoreState(state["docks"])
        for splitter, sizes in zip(w.findChildren(QSplitter), state["splitters"]):
            splitter.setSizes(sizes)
        w.console.setPlainText(state["log"])
        w.log_tabs.setCurrentIndex(state["log_tab"])
        w.progress.setValue(state["progress"])
        if state.get("last_billing") is not None and hasattr(w, "on_budget_status"):
            w.on_budget_status(state["last_billing"])
        if hasattr(w, "refresh_project_cost"):
            w.refresh_project_cost()
        # Restore the currently displayed geometry directly, including an unsaved tet slice.
        wireframe = getattr(w.preview, "wireframe_button", None)
        if wireframe is None:
            wireframe = next((checkbox for checkbox in w.preview.findChildren(QCheckBox)
                              if checkbox.text() == "线框"), None)
        if wireframe is not None:
            wireframe.setChecked(state["mesh"].get("wireframe", False))
        for key, value in state["mesh"].items():
            setattr(w.preview.mesh, key, value)
        if hasattr(w.preview, "sync_mesh_camera"):
            w.preview.sync_mesh_camera(w.preview.mesh)
        if hasattr(w.preview, "perspective_button"):
            w.preview.perspective_button.setChecked(w.preview.mesh.perspective)
        w.preview.filename.setText(state["filename"])
        w.preview.images.blockSignals(True)
        w.preview.images.clear()
        for label, path in state["images"]:
            w.preview.images.addItem(label, path)
        w.preview.images.setCurrentIndex(state["image_index"])
        w.preview.images.blockSignals(False)
        w.preview.image.pix = state["pixmap"]
        if hasattr(w.preview, "slice_slider"):
            w.preview.slice_slider.blockSignals(True)
            w.preview.slice_slider.setValue(state["slice"])
            w.preview.slice_slider.blockSignals(False)
            w.preview.slice_slider.setVisible(w.preview.mesh.tetrahedra is not None)
            w.preview.slice_label.setVisible(w.preview.mesh.tetrahedra is not None)
        if state.get("file_outline"):
            w.preview.show_file_outline(state["file_outline"], activate=False)
        if w.preview.tabs.isTabVisible(state["preview_tab"]):
            w.preview.tabs.setCurrentIndex(state["preview_tab"])
        w.view.setTransform(state["transform"])
        w.view.centerOn(state["center"])

    @staticmethod
    def replaceable(name):
        return name.startswith("asset_factory.") and name not in EXCLUDED

    def request_reload(self):
        self.debounce.stop()
        from shiboken6 import isValid
        if not isValid(self.window) or not self.window.isVisible():
            return
        mesh_timer = getattr(self.window.preview, "mesh_timer", None)
        if (self.reloading or self.window.busy or getattr(getattr(self.window, "assistant", None), "process", None) or (mesh_timer and mesh_timer.isActive())
                or self.app.activeModalWidget() or self.app.activePopupWidget()):
            if not self.pending:
                self.window.notify("热更新已排队，将在当前任务或对话框结束后执行")
            self.pending = True
            self.retry.start()
            return
        self.pending = False
        self.retry.stop()
        self.reloading = True
        old = self.window
        old_modules = {name: module for name, module in sys.modules.copy().items() if self.replaceable(name)}
        bindings = []
        for name in old_modules:
            parent_name, _, attr = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent:
                bindings.append((parent, attr, getattr(parent, attr, None)))
        old_style = self.app.styleSheet()
        existing_widgets = set(self.app.topLevelWidgets())
        try:
            # Compile everything before touching any live module or widget.
            source = SourceSnapshot(self.root)
            state = self.snapshot()
            for name in old_modules:
                del sys.modules[name]
            sys.meta_path.insert(0, source)
            try:
                module = importlib.import_module("asset_factory.ui.main_window")
                theme = importlib.import_module("asset_factory.ui.theme")
                new = module.MainWindow(restoring=True, assistant_enabled=old.assistant_enabled,
                                        cloth_only=old.cloth_only)
                if hasattr(old, "workbench"):
                    for key in ("project_id","focus","runs","requests","active_run","force_next"):
                        setattr(new.workbench,key,getattr(old.workbench,key))
                    if new.assistant is not None and old.assistant is not None:
                        new.assistant.store.current.update(old.assistant.store.current)
                self.restore(new, state)
                self.app.setStyleSheet(theme.application_stylesheet())
            finally:
                sys.meta_path.remove(source)
            self.attach(new)
            new.show()
            # Apply viewport positions again after Qt allocates final dock sizes.
            def finish_layout():
                if isValid(new):
                    new.view.setTransform(state["transform"])
                    new.view.centerOn(state["center"])
                    new.inspector.scroll.verticalScrollBar().setValue(state["inspector_scroll"])
                    new.view.minimap.update()
            QTimer.singleShot(0, finish_layout)
            old.edit_timer.stop()
            old.scene.blockSignals(True)
            if preview := getattr(old.preview, "nucleus", None):
                preview.stop()
            old.hide()
            old.deleteLater()  # Never call close(): no save prompt or process restart.
            self.count += 1
            new.notify(f"热更新完成 · 第 {self.count} 次 · 产线与会话已保留")
            self.reloaded.emit(True, "热更新完成")
        except Exception as exc:
            # A bad import/constructor must not damage the usable old window.
            for name in list(sys.modules):
                if self.replaceable(name):
                    del sys.modules[name]
            sys.modules.update(old_modules)
            for parent, attr, value in bindings:
                setattr(parent, attr, value)
            for widget in set(self.app.topLevelWidgets())-existing_widgets:
                widget.hide()
                widget.deleteLater()
            self.app.setStyleSheet(old_style)
            self.attach(old)
            message = old.config.redact(f"热更新失败，保留当前界面: {type(exc).__name__}: {exc}")
            old.notify(message)
            self.reloaded.emit(False, message)
        finally:
            self.reloading = False
            self.refresh_watch()

    def shutdown(self):
        self.watching = False
        self.debounce.stop()
        self.retry.stop()
        paths = self.watcher.files()+self.watcher.directories()
        if paths:
            self.watcher.removePaths(paths)

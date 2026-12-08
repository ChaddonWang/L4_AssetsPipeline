from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .branding import PRODUCT_NAME


def main():
    if sys.argv[1:2] == ["cloth"]:
        from .cloth_command import main as cloth_main

        return cloth_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=f"{PRODUCT_NAME} · 布料资产工作台")
    parser.epilog = "服装批处理入口：1011usd cloth --help"
    parser.add_argument("project", nargs="?", help="A .ozoo project file (also accepts legacy .1011)")
    parser.add_argument("--screenshot", help="Save a UI screenshot and exit")
    parser.add_argument("--smoke", action="store_true", help="Execute offline example and exit")
    parser.add_argument("--physics", action="store_true", help="Select the surface physics node")
    args = parser.parse_args()
    from .cloth_workspace import check_project
    from .graph import Graph

    project = None
    if args.project:
        if Path(args.project).suffix.lower() not in (".ozoo", ".1011", ".json"):
            parser.error("请提供 .ozoo、.1011 或 .json 布料项目")
        try:
            project = Graph.load(args.project)
            check_project(project)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QFont, QPalette, QColor
    from PySide6.QtWidgets import QApplication
    from .ui.theme import application_stylesheet
    from .ui.main_window import MainWindow
    from .hot_reload import HotReloadController

    app = QApplication(sys.argv[:1])
    app.setApplicationName("1011USD")
    app.setApplicationDisplayName(PRODUCT_NAME)
    app.setOrganizationName("1011USD")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI" if sys.platform == "win32" else "Noto Sans CJK SC", 10))
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#26292e"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#c7cdd5"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#22252a"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#c7cdd5"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#30343a"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#c7cdd5"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#67513a"))
    app.setPalette(palette)
    app.setStyleSheet(application_stylesheet())
    window = MainWindow(assistant_enabled=False, cloth_only=True)
    app.setWindowIcon(window.windowIcon())
    if project is not None:
        window.reset_project(project, str(Path(args.project).resolve()))
    window.show()
    reload_controller = HotReloadController(app, window)
    window.notify("自动热更新已开启 · 保存代码即生效 · Ctrl+R 快速重载")
    if args.physics:
        def open_physics():
            window = reload_controller.window
            surface = next((n for n in window.graph.nodes.values() if n.kind == "surface_physics"), None)
            if surface:
                window.select_node(surface.id)
                window.view.ensureVisible(window.scene.node_items[surface.id])
        QTimer.singleShot(200, open_physics)
    if args.screenshot:
        def screenshot():
            window = reload_controller.window
            window.view.fit_nodes()
            app.processEvents()
            path = Path(args.screenshot).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(path))
            app.quit()
        QTimer.singleShot(1000, screenshot)
    if args.smoke:
        def start():
            window = reload_controller.window
            window.run_pipeline()
            if window.worker:
                outcome = {"failed": False}
                window.worker.completed.connect(lambda results, directory: print("SMOKE_OK", len(results), directory, flush=True))
                def failed(message, _):
                    outcome["failed"] = True
                    print("SMOKE_FAILED", message, flush=True)
                window.worker.failed.connect(failed)
                window.worker.finished.connect(lambda: QTimer.singleShot(200, lambda: app.exit(1 if outcome["failed"] else 0)))
            else:
                app.exit(1)
        QTimer.singleShot(300, start)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

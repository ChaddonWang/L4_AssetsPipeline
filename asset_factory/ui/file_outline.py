"""File-package outline shared by the normalization node and bottom preview."""
from pathlib import PurePosixPath

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem, QHeaderView

from .theme import icon


class FileOutline(QWidget):
    def __init__(self):
        super().__init__()
        self.outline = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        self.summary = QLabel()
        self.summary.setObjectName("info")
        self.summary.setWordWrap(True)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["文件 / 目录", "状态", "大小"])
        self.tree.header().setStyleSheet("QHeaderView::section{background:#2c3036;color:#aeb8c6;border:0;padding:4px 7px;}")
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setRootIsDecorated(True)
        self.tree.setAlternatingRowColors(False)
        layout.addWidget(self.summary)
        layout.addWidget(self.tree, 1)

    def show_outline(self, outline):
        self.outline = outline
        self.tree.clear()
        planned = outline.get("status") == "planned"
        status_label = {"planned": "预期原始文件结构（尚未运行 AI）", "ready": "文件已生成",
                        "surface_asset": "柔体 USD 资产已生成", "physx_ready": "PhysX USDC 已生成", "geometry_ready": "几何交付文件已生成", "written": "交付已写入目标目录"
                        }.get(outline.get("status"), "已归一化，等待后续处理")
        self.summary.setText(status_label + "\n" + outline["path"])
        root = QTreeWidgetItem(self.tree, [PurePosixPath(outline["path"]).name, "预期" if planned else "输出目录", ""])
        root.setToolTip(0, outline["path"])
        root.setIcon(0, icon("folder"))
        nodes = {"": root}
        statuses = {"planned": "预期", "actual": "已生成", "ready": "已生成", "optional": "有贴图时",
                    "written": "已写出", "reused": "沿用同内容文件"}
        for row in sorted(outline.get("entries", []), key=lambda r: (r["path"].count("/"), not r["directory"], r["path"].casefold())):
            parts = PurePosixPath(row["path"]).parts
            parent = root
            for index, name in enumerate(parts):
                path = "/".join(parts[:index + 1])
                if path not in nodes:
                    item = QTreeWidgetItem(parent, [name, "", ""])
                    directory = index < len(parts) - 1 or row["directory"]
                    item.setIcon(0, icon("folder" if directory else "cube", "#a4b7ca"))
                    item.setToolTip(0, path)
                    nodes[path] = item
                parent = nodes[path]
            parent.setText(1, statuses.get(row["status"], row["status"]))
            if row.get("size"):
                parent.setText(2, f"{row['size'] / 1024:,.1f} KiB")
            if row.get("reason"):
                parent.setToolTip(1, row["reason"])
            if row["status"] == "optional":
                from PySide6.QtGui import QColor
                parent.setForeground(1, QColor("#8995a2"))
        prim_root = nodes.get(outline.get("primary_file"))
        prims = {}
        if prim_root is not None:
            for row in outline.get("prims", []):
                path = PurePosixPath(row["path"])
                parent = prims.get(str(path.parent), prim_root)
                item = QTreeWidgetItem(parent, [path.name, row["type"], ""])
                item.setIcon(0, icon("cube", "#b8a1d1"))
                prims[row["path"]] = item
        self.tree.expandToDepth(1)

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
from time import monotonic
from PySide6.QtCore import Qt, QEasingCurve, QLineF, QPoint, QPointF, QRectF, QSize, QSignalBlocker, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (
    QColor, QCursor, QPainter, QPainterPath, QPainterPathStroker, QPen, QFont, QFontMetricsF,
    QPolygonF, QTransform, QLinearGradient, QContextMenuEvent,
)
from PySide6.QtWidgets import (
    QApplication, QGraphicsEllipseItem, QGraphicsItem, QGraphicsObject, QGraphicsPathItem, QGraphicsProxyWidget,
    QGraphicsScene, QGraphicsView, QMenu, QStyleOptionGraphicsItem, QToolButton, QWidget,
)

from ..api_profiles import NODE_PROVIDERS, resolve_profile
from ..graph import SPECS, BOUNDARY_KINDS, PATH_SWITCH_INPUTS, VIEW_BINDINGS, view_output
from ..providers import APIConfig
from ..stage_validation import execution_with_validation_loops
from ..normalization import AI_KINDS
from ..recognition import SKILL_NODES, skill_display_name
from .node_parameters import NodeParameters, global_variable_rows
from .module_overview import build_overview
from .network_labels import (MIN_TITLE_SIZE, MODULE_TITLE_SIZE, NODE_TITLE_SIZE, SCOPE_TITLE_SIZE,
                             NetworkLabel, label_font, paint_labels, title_needs_label)
from .offscreen_connections import hidden_endpoints, paint_previews, place_cards
from .theme import parameter_rows_icon

DISPLAY_MODES = {
    "collapsed": ("Collapsed", 0),
    "partial": ("Partial", 1),
    "full": ("Full", 3),
}
NETWORK_VIEW_MODES = {
    "full": "完整视图",
    "validation": "AI 校验",
    "analysis": "AI 分析",
    "functions": "功能节点",
    "modules": "功能模块",
}

PORT_COLORS = {"exec": "#f2f3f5", "image": "#77a8c8", "text": "#b19bd1", "model": "#7cb19c", "asset": "#ca9375", "package": "#83a7bd",
               "omni_path": "#79afc3", "report": "#c7a467", "asset_files": "#c4a2d9", "file_path": "#86b6ce",
               "asset_source": "#d0ad89", "integer": "#b4b0d5", "work_items": "#a5bd89", "boolean": "#d88389",
               "number": "#9cb77f", "array": "#b1a0c9", "object": "#b1a0c9", "document": "#b19bd1"}
PORT_NAMES = {"exec": "执行", "images": "image", "text": "text", "model": "geometry", "asset": "asset", "package": "package",
              "omni_path": "omni_path", "report": "report", "reference": "reference", "asset_files": "asset files", "target_file_path": "target path", "file_path": "file path",
              "ai_context": "分析报告", "bind_sim": "bind sim", "bind_high": "bind high", "asset_source": "asset source",
              "array": "Array", "completed": "Completed", "validation": "校验结果",
              "exec_true": "True", "exec_false": "False",
              "array_element": "Array Element", "array_index": "Array Index", "work_items": "Work Items"}
CAP_HEADER_HEIGHT = 28
CAP_INPUT_SPACING = 22
CAP_FORWARD_COLOR = "#79aef2"
NODE_MIME_TYPE = "application/x-1011-node"
SKILL_DRAG_PREFIX = "agent_skill:"
STATE_LABELS = {"idle": ("#66717f", "等待执行"), "skipped": ("#66717f", "跳过"), "running": ("#70b9ff", "执行中…"),
                "done": ("#87cfa1", "已完成"), "warning": ("#e8c26f", "完成 / 有警告"),
                "error": ("#d17e7e", "执行失败"), "cancelled": ("#b69a73", "已停止")}


def billing_label(billing):
    if billing.get("blocked") and billing.get("amount") == 0:
        return "预算拦截"
    amount = billing.get("amount")
    if amount is None:
        return "费用未知"
    sign = "≈" if billing.get("estimated") else ""
    if 0 < amount < .0001:
        return sign + "<$0.0001"
    return sign + (f"${amount:.4f}" if amount and amount < 1 else f"${amount:,.2f}")


def curve(a, b):
    path = QPainterPath(a)
    dx = max(70., abs(a.x() - b.x()) * .5)
    path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
    return path


class Port(QGraphicsEllipseItem):
    def __init__(self, node, name, datatype, output, x, y):
        super().__init__(-5, -5, 10, 10, node)
        self.node, self.name, self.datatype, self.output = node, name, datatype, output
        self.reference = None
        self.connection_highlight = False
        self.setPos(x, y)
        self.setBrush(QColor(PORT_COLORS[datatype]))
        self.setPen(QPen(QColor("#191c20"), 2))
        if datatype == "exec":
            self.setRect(-7, -8, 14, 16)
            self.setToolTip(f"执行{'出口' if output else '入口'} · 粗白线控制执行顺序\n仅可连接白色执行端口；不传递数据")
            if output and node.node.kind == "foreach":
                self.setToolTip("Loop Body · 每个资产执行一次" if name == "exec" else "Completed · 所有循环项结束后执行一次")
        else:
            self.setToolTip(f"{name} · {datatype} · {'输出' if output else '输入'}\n彩色线传递数据，拖动连接同类型端口")
        self.setZValue(5)
        self.setCursor(Qt.CursorShape.CrossCursor)

    @property
    def label(self):
        if self.node.node.kind == "exec_gate":
            if not self.output:
                return {"exec_a": "A 执行", "exec_b": "B 执行"}[self.name]
            return {"exec": "两路完成", "exec_a": "A 独立", "exec_b": "B 独立"}[self.name]
        if self.output and self.node.node.kind == "foreach" and self.name == "exec":
            return "Loop Body"
        if self.output and self.node.node.kind == "exec_switch" and self.name in ("exec_true", "exec_false"):
            if label := self.node.node.params.get(f"{self.name.removeprefix('exec_')}_label"):
                return label
        return PORT_NAMES.get(self.name, self.name.removeprefix("param_"))

    def shape(self):
        path = QPainterPath()
        if self.reference is not None and not self.reference.expanded:
            path.addRoundedRect(QRectF(-14, -10, 28, 20), 3, 3)
            return path
        path.addEllipse(QRectF(-11, -11, 22, 22))
        return path

    def paint(self, painter, option, widget=None):
        if self.datatype != "exec":
            if self.reference is not None and not self.reference.expanded:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                color = QColor(PORT_COLORS[self.datatype])
                painter.setBrush(color)
                painter.setPen(QPen(color if self.connection_highlight else QColor("#191c20"),
                                    2 if self.connection_highlight else 1.4))
                painter.drawRoundedRect(QRectF(-11, -6, 22, 12), 3, 3)
                return
            return super().paint(painter, option, widget)
        scene = self.scene()
        graph = getattr(scene, "graph", None)
        connected = graph and any(
            e.is_execution and ((e.source, e.output) if self.output else (e.target, e.input))
            == (self.node.node.id, self.name)
            for e in graph.edges)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(PORT_COLORS["exec"]), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(QColor(PORT_COLORS["exec"] if connected else "#2b2e33"))
        painter.drawPolygon(QPolygonF([QPointF(-5, -6), QPointF(0, -6), QPointF(6, 0), QPointF(0, 6), QPointF(-5, 6)]))


class NodeItem(QGraphicsObject):
    W = 244
    FOOTER_HEIGHT = 27
    BODY_MARGIN = 10
    SKILL_HEADER_HEIGHT = 26
    SKILL_ROW_HEIGHT = 18
    GLOBAL_ROW_HEIGHT = 20
    GLOBAL_PADDING = 4
    API_BADGE_HEIGHT = 22
    API_BADGE_GAP = 5

    def __init__(self, node, graph=None, display_mode="partial"):
        super().__init__()
        self.node, self.spec = node, node.spec
        self.is_boundary = node.kind in BOUNDARY_KINDS
        self.is_variable = node.kind == "variable_get"
        self.is_null = node.kind == "null"
        if self.is_variable:
            self.W = 166
        elif self.is_null:
            self.W = 22
        data_rows = max(sum(t != "exec" for t in node.input_ports.values()),
                        sum(t != "exec" for t in node.output_ports.values()))
        exec_rows = max(list(ports.values()).count("exec") for ports in (node.input_ports, node.output_ports))
        additional_exec_height = 22 * max(0, exec_rows - 1)
        self.exec_divider = 79 + additional_exec_height
        self.body_top = (112 if self.spec.executable and data_rows else 86) + max(0, data_rows - 1) * 22 + additional_exec_height
        self.H = self.body_top + self.FOOTER_HEIGHT
        if self.is_boundary:
            self.H = 100
        elif self.is_variable:
            self.H = 38
        elif self.is_null:
            self.H = 20
        self.footer_bottom = self.H
        self.global_rows = ()
        self.network_presentation = "normal"
        self.network_api_models = ()
        self.compact_height = 0
        self.skill_drop_highlight = False
        self.pressed_skill = None
        self.state = "idle"
        self.result = None
        self.loop_member = False
        self.connection_colors = set()
        self.cap_focused = False
        self.mesh_reference = graph is not None and graph.mesh_reference == node.id
        self.mesh_preview_color = None
        self.ports = {}
        self.bound_views = []
        self.view_owner = None
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPos(node.x, node.y)
        self.setCacheMode(QGraphicsItem.CacheMode.DeviceCoordinateCache)
        self.setZValue(2)
        self.frozen = False
        inputs = node.input_ports
        self.switch_input_index = (
            {name: index for index, name in PATH_SWITCH_INPUTS.items()} if node.kind == "path_switch" else {}
        )
        cap = node.ai_cap
        cap_inputs = ()
        if cap:
            cap_inputs = tuple(inputs) if cap["enabled"] else ("ai_context",)
        cap_height = CAP_HEADER_HEIGHT + CAP_INPUT_SPACING * len(cap_inputs) + 4
        self.cap_rect = QRectF(0, -cap_height - 8, self.W, cap_height) if cap_inputs else None
        self.cap_input_y = {name: -cap_height - 8 + CAP_HEADER_HEIGHT + (index + .5) * CAP_INPUT_SPACING
                            for index, name in enumerate(cap_inputs)}
        self.body_input_y = {}
        for output, ports in [(False, inputs), (True, node.output_ports)]:
            execution_y = 65
            data_y = (93 + additional_exec_height) if self.spec.executable else 67
            for name, datatype in ports.items():
                if datatype == "exec":
                    y = execution_y
                    execution_y += 22
                else:
                    y = data_y
                    data_y += 22
                if self.is_boundary or self.is_variable or self.is_null:
                    y = self.H / 2
                if not output and name != "ai_context":
                    self.body_input_y[name] = y
                port_y = y if output else self.cap_input_y.get(name, y)
                port = Port(self, name, datatype, output, self.W if output else 0, port_y)
                if self.is_null:
                    port.setRect(-3, -3, 6, 6)
                if not output and name in self.switch_input_index:
                    port.setToolTip(f"输入链路 {self.switch_input_index[name]} · " + port.toolTip())
                if not output and name in self.cap_input_y:
                    port.setToolTip("AI 输入分析 · " + port.toolTip())
                self.ports[(output, name)] = port
        self.normal_port_positions = {key: port.pos() for key, port in self.ports.items()}
        self.parameters = NodeParameters(node, graph)
        self.display_mode = display_mode
        if self.parameters.fields:
            self.parameter_proxy = QGraphicsProxyWidget(self)
            self.parameter_proxy.setWidget(self.parameters)
            self.parameter_proxy.setPos(self.BODY_MARGIN, self.body_top)

            self.display_button = QToolButton()
            self.display_button.setObjectName("nodeDisplayButton")
            self.display_button.setFixedSize(24, 19)
            self.display_button.setIconSize(QSize(18, 18))
            self.display_button.setAccessibleName("Parameter Display")
            self.display_button.clicked.connect(self.cycle_display_mode)
            self.display_proxy = QGraphicsProxyWidget(self)
            self.display_proxy.setWidget(self.display_button)
            self.parameters.edited.connect(self.adjust_height)
            self.set_display_mode(display_mode)
        self.refresh()

    def cycle_display_mode(self):
        modes = tuple(DISPLAY_MODES)
        next_index = (modes.index(self.display_mode) + 1) % len(modes)
        self.set_display_mode(modes[next_index])

    def set_display_mode(self, mode):
        self.display_mode = mode
        label, filled_rows = DISPLAY_MODES[mode]
        self.display_button.setIcon(parameter_rows_icon(filled_rows))
        self.display_button.setToolTip(f"Parameter Display · {label}")
        self.display_button.setAccessibleDescription(label)
        self.adjust_height()
        if self.scene():
            self.scene().display_modes[self.node.id] = mode

    def adjust_height(self):
        height = self.parameters.show_rows(self.display_mode, self.W - 2 * self.BODY_MARGIN)
        self.parameter_proxy.setVisible(height > 0 and self.network_presentation != "compact")
        self.footer_bottom = self.body_top + (height + 8 if height else 0) + self.FOOTER_HEIGHT
        total = self.footer_bottom
        if self.node.kind in SKILL_NODES:
            files = self.node.params["skill_files"]
            self.skill_names = [skill_display_name(path) for path in files]
            total += self.SKILL_HEADER_HEIGHT + (len(files) * self.SKILL_ROW_HEIGHT + 4 if files else 0)
        elif self.node.kind == "global_variables":
            self.global_rows = global_variable_rows(self.node)
            if self.global_rows:
                total += len(self.global_rows) * self.GLOBAL_ROW_HEIGHT + 2 * self.GLOBAL_PADDING
        resized = total != self.H
        if resized:
            self.prepareGeometryChange()
            self.H = total
        self.display_proxy.setPos(self.W - self.display_button.width() - 7, self.footer_bottom - 23)
        self.layout_bound_views()
        if resized and self.scene():
            self.scene().update_edges()
        self.update()

    def set_network_presentation(self, presentation, api_models=()):
        presentation_changed = self.network_presentation != presentation
        models_changed = self.network_api_models != api_models
        if not (presentation_changed or models_changed):
            return
        self.prepareGeometryChange()
        self.network_api_models = api_models
        if models_changed:
            self.refresh()
        if not presentation_changed:
            return
        self.network_presentation = presentation
        compact = presentation == "compact"
        self.setScale({"normal": 1, "focus": 1.19, "compact": .72}[presentation])
        self.setZValue(3 if presentation == "focus" else 2)
        self.setOpacity(.76 if compact else 1)
        if compact:
            sides = [[port for (output, _), port in self.ports.items() if output == direction]
                     for direction in (False, True)]
            self.compact_height = max(38, max(map(len, sides)) * 8 + 12)
            if not self.is_null:
                for ports in sides:
                    for index, port in enumerate(ports):
                        port.setY(self.compact_height / 2 + (index - (len(ports) - 1) / 2) * 8)
        else:
            for key, port in self.ports.items():
                port.setPos(self.normal_port_positions[key])
        if self.parameters.fields:
            self.parameter_proxy.setVisible(not compact and self.footer_bottom > self.body_top + self.FOOTER_HEIGHT)
            self.display_proxy.setVisible(not compact)
        self.update()

    def layout_bound_views(self):
        y = self.y() + self.H
        for view in self.bound_views:
            y += 14 + max(0, -view.boundingRect().top() - 8)
            view.setPos(self.x(), y)
            y += view.H

    def boundingRect(self):
        if self.network_presentation == "compact" and not self.is_null:
            return QRectF(-8, -8, self.W + 16, self.compact_height + 16)
        if self.cap_rect is not None:
            bounds = QRectF(-18, self.cap_rect.top() - 5, self.W + 36, self.H - self.cap_rect.top() + 13)
        else:
            bounds = QRectF(-8, -8, self.W + 16, self.H + 16)
        if self.network_api_models:
            top = self.cap_rect.top() if self.cap_rect is not None else 0
            bounds.setTop(top - len(self.network_api_models) * (self.API_BADGE_HEIGHT + self.API_BADGE_GAP) - 2)
        return bounds

    def boundary_path(self):
        path = QPainterPath()
        if self.node.kind == "begin":
            path.addRoundedRect(QRectF(0, 0, self.W, self.H), self.H / 2, self.H / 2)
        else:
            cut = 20
            path.addPolygon(QPolygonF([QPointF(cut, 0), QPointF(self.W - cut, 0),
                                      QPointF(self.W, cut), QPointF(self.W, self.H - cut),
                                      QPointF(self.W - cut, self.H), QPointF(cut, self.H),
                                      QPointF(0, self.H - cut), QPointF(0, cut)]))
            path.closeSubpath()
        return path

    def shape(self):
        return self.boundary_path() if self.is_boundary else super().shape()

    def paint_boundary(self, p):
        begin = self.node.kind == "begin"
        accent = QColor("#68e2a0" if begin else "#f09a9b")
        outline = QColor("#efbc75") if self.isSelected() else accent
        path = self.boundary_path()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 60))
        p.drawPath(path.translated(2, 4))
        halo = QColor(outline)
        halo.setAlpha(42 if self.isSelected() else 20)
        p.setPen(QPen(halo, 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        fill = QLinearGradient(0, 0, self.W, self.H)
        fill.setColorAt(0, QColor("#23563f" if begin else "#61373d"))
        fill.setColorAt(1, QColor("#142e27" if begin else "#34212a"))
        p.setBrush(fill)
        p.setPen(QPen(outline, 2.5 if self.isSelected() else 1.8, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)

        p.setPen(QPen(accent, 1.4))
        p.setBrush(QColor("#183d2e" if begin else "#41262e"))
        p.drawEllipse(QPointF(35, 50), 21, 21)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(accent)
        if begin:
            p.drawPolygon(QPolygonF([QPointF(30, 39), QPointF(30, 61), QPointF(46, 50)]))
        else:
            p.drawRoundedRect(QRectF(26, 41, 18, 18), 2, 2)

        p.setPen(QColor("#f0fff6" if begin else "#fff2f3"))
        p.setFont(QFont("Noto Sans CJK SC", 15, QFont.Weight.Bold))
        title = QFontMetricsF(p.font()).elidedText(self.node.name, Qt.TextElideMode.ElideRight, self.W - 94)
        p.drawText(QRectF(68, 15, self.W - 94, 28), Qt.AlignmentFlag.AlignVCenter, title)
        p.setPen(accent)
        p.setFont(QFont("Noto Sans CJK SC", 8))
        p.drawText(QRectF(69, 44, self.W - 94, 18), "执行开始" if begin else "执行结束")
        color, label = STATE_LABELS[self.state]
        p.setBrush(QColor(color if self.state != "idle" else "#a4b4ae" if begin else "#baa6ad"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(72, 77), 2.7, 2.7)
        p.setPen(QColor(color if self.state != "idle" else "#bccac4" if begin else "#d1bfc5"))
        p.setFont(QFont("Noto Sans CJK SC", 7))
        p.drawText(QRectF(81, 67, self.W - 104, 19), Qt.AlignmentFlag.AlignVCenter, label)

    def paint_cap(self, painter):
        cap = self.node.ai_cap
        outcome = (self.result or {}).get("ai_cap", {})
        source = outcome.get("source")
        color = "#d8a958" if cap["enabled"] else "#818890"
        selected = self.isSelected() and self.cap_focused
        painter.setPen(QPen(QColor("#efbc75" if selected else color), 2.2 if selected else 1.4))
        painter.setBrush(QColor("#383028" if cap["enabled"] else "#2b2f34"))
        rect = self.cap_rect
        painter.drawRoundedRect(rect, 5, 5)
        header = QRectF(0, rect.top(), self.W, CAP_HEADER_HEIGHT)
        painter.setFont(QFont("Noto Sans CJK SC", 9, QFont.Weight.DemiBold))
        painter.drawText(header.adjusted(14, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, "✧  AI 输入分析")
        status = ("Bypass · 已旁路" if not cap["enabled"] else "固定缓存" if self.frozen else
                  "等待快照" if cap["frozen"] else {"api": "已缓存", "cache": "缓存命中", "not_needed": "无需调参"}.get(source, "自动缓存"))
        if "billing" in (self.result or {}).get("ai_cap", {}):
            status += "  " + self.cost_label(analysis=True)
        elif cap["enabled"] and self.state == "running":
            status = "计费中…"
        painter.setFont(QFont("Noto Sans CJK SC", 8))
        painter.drawText(header.adjusted(10, 0, -10, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, status)
        painter.setPen(QColor("#c4d5e9" if cap["enabled"] else "#929aa5"))
        painter.fillRect(QRectF(1, header.bottom(), self.W - 2, rect.bottom() - header.bottom() - 4),
                         QColor("#27394d" if cap["enabled"] else "#292d32"))
        for name, y in self.cap_input_y.items():
            label = PORT_NAMES.get(name, name.removeprefix("param_"))
            if name in self.switch_input_index:
                label = f"{self.switch_input_index[name]} · {label}"
            painter.drawText(QRectF(14, y - 9, self.W - 28, 18),
                             Qt.AlignmentFlag.AlignVCenter, label)

    def paint_cap_forwarding(self, painter):
        color = QColor(CAP_FORWARD_COLOR)
        style = Qt.PenStyle.DashLine if self.frozen else Qt.PenStyle.SolidLine
        painter.setPen(QPen(color, 1.7, style, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        if not self.body_input_y:
            painter.drawLine(QPointF(15, self.cap_rect.bottom()), QPointF(15, -3))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawPolygon(QPolygonF([QPointF(11, -4), QPointF(15, 3), QPointF(19, -4)]))
            return
        rail = QPainterPath(QPointF(15, self.cap_rect.bottom()))
        for point in ((15, -4), (-11, -4), (-11, max(self.body_input_y.values()))):
            rail.lineTo(*point)
        painter.drawPath(rail)
        for name, y in self.body_input_y.items():
            pin_color = QColor(PORT_COLORS[self.ports[(False, name)].datatype])
            painter.setPen(QPen(pin_color, 1.7, style, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(-11, y), QPointF(-4, y))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(pin_color)
            painter.drawPolygon(QPolygonF([QPointF(-5, y - 4), QPointF(3, y), QPointF(-5, y + 4)]))

    def refresh(self):
        self.parameters.update_enabled_fields()
        if self.node.ai_cap:
            self.parameters.show_ai_parameters((self.result or {}).get("ai_cap"))
        tooltip = f"{self.node.name}\n{self.spec.subtitle}"
        if self.node.kind in ("begin", "end"):
            tooltip += "\n必需节点：不能删除或复制。完整运行从 Begin 开始，在 End 结束。"
        if self.node.ai_cap and self.node.ai_cap["enabled"]:
            tooltip += "\nAI 输入分析费用（USD）：" + self.cost_label(analysis=True)
        if self.node.kind in AI_KINDS:
            tooltip += "\n最近一次执行费用（USD）：" + self.cost_label()
            if self.result and self.result.get("billing", {}).get("demo"):
                tooltip += "\n演示模式，未调用外部 API"
            elif (self.result or {}).get("billing", {}).get("estimated"):
                tooltip += "\n按服务商返回的用量和公开费率估算"
            elif self.result and self.result.get("billing", {}).get("amount") is None:
                tooltip += "\n接口未返回可计费数据"
        if self.node.kind in SKILL_NODES and (files := self.node.params["skill_files"]):
            tooltip += "\nAgentSkill\n" + "\n".join(files)
        if self.global_rows or self.network_api_models:
            entries = [tooltip, *self.network_api_models, *(f"{name} = {value}" for name, value in self.global_rows)]
            tooltip = "<qt>" + "<br>".join(escape(line) for line in "\n".join(entries).splitlines()) + "</qt>"
        self.setToolTip(tooltip)
        self.update()

    def cost_label(self, *, analysis=False):
        result = (self.result or {}).get("ai_cap") if analysis else self.result
        if not result:
            if self.state == "idle":
                return "$0.00"
            return "计费中…" if self.state == "running" else "费用未知"
        return billing_label(result.get("billing", {}))

    def paint(self, p, option, widget=None):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = QStyleOptionGraphicsItem.levelOfDetailFromTransform(p.worldTransform())
        show_title = not title_needs_label(scale, NODE_TITLE_SIZE)
        task_supervisor = self.node.kind == "task_supervisor"
        if self.network_presentation == "compact" and not self.is_null:
            rect = QRectF(0, 0, self.W, self.compact_height)
            p.setBrush(QColor("#342b24" if task_supervisor else "#292e35"))
            border = "#b68555" if task_supervisor else "#515b68"
            p.setPen(QPen(QColor("#dda05d" if self.isSelected() else border), 1.5))
            p.drawRoundedRect(rect, 6, 6)
            p.setPen(QColor(self.spec.color))
            p.setFont(QFont("Noto Sans CJK SC", 13))
            p.drawText(QRectF(9, 0, 23, rect.height()), Qt.AlignmentFlag.AlignCenter, self.spec.icon)
            if show_title:
                p.setPen(QColor("#c9ced5"))
                p.setFont(label_font(NODE_TITLE_SIZE))
                title = QFontMetricsF(p.font()).elidedText(self.node.name, Qt.TextElideMode.ElideRight, self.W - 45)
                p.drawText(QRectF(36, 0, self.W - 44, rect.height()), Qt.AlignmentFlag.AlignVCenter, title)
            return
        if self.is_null:
            if self.state in ("done", "warning"):
                self.paint_status_glow(p)
            color = QColor(PORT_COLORS[self.node.params["datatype"]])
            p.setBrush(color)
            p.setPen(QPen(QColor("#dda05d") if self.isSelected() else QColor("#26292e"), 1.5))
            p.drawEllipse(QRectF(4, 3, self.W - 8, self.H - 6))
            return
        if self.connection_colors:
            color = QColor(sorted(self.connection_colors)[0])
            halo = QColor(color)
            halo.setAlpha(60)
            path = self.boundary_path() if self.is_boundary else QPainterPath()
            if not self.is_boundary:
                path.addRoundedRect(QRectF(0, 0, self.W, self.H), 17 if self.is_variable else 7, 17 if self.is_variable else 7)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(halo, 10, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPath(path)
            p.setPen(QPen(color, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPath(path)
        if self.state in ("done", "warning"):
            self.paint_status_glow(p)
        if self.is_boundary:
            self.paint_boundary(p)
            return
        if self.is_variable:
            rect = QRectF(0, 0, self.W, self.H)
            p.setBrush(QColor("#2e3953" if self.loop_member else "#303047"))
            border = "#dda05d" if self.isSelected() else "#828fc2" if self.loop_member else "#686387"
            p.setPen(QPen(QColor(border), 1.2))
            p.drawRoundedRect(rect, 17, 17)
            if show_title:
                p.setPen(QColor("#ddd1fb"))
                p.setFont(label_font(NODE_TITLE_SIZE))
                name = QFontMetricsF(p.font()).elidedText(self.node.name, Qt.TextElideMode.ElideRight, self.W - 28)
                p.drawText(rect.adjusted(12, 0, -12, 0), Qt.AlignmentFlag.AlignVCenter, name)
            return
        if self.cap_rect is not None and self.node.ai_cap:
            self.paint_cap(p)
        supervisor = task_supervisor or self.node.kind == "ai_validate"
        loop_body = self.loop_member and not supervisor
        radius = 11 if supervisor else 6
        rect = QRectF(0, 0, self.W, self.H)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 35))
        p.drawRoundedRect(rect.translated(3, 5), radius, radius)
        body_color, header_color, border = "#2b2e33", "#34373c", "#454a52"
        if task_supervisor:
            body_color, header_color, border = "#342b24", "#523b2a", "#b68555"
        elif supervisor:
            body_color, header_color, border = "#223234", "#314d47", "#528e82"
        elif loop_body:
            body_color, header_color, border = "#272f43", "#374566", "#7889bd"
        focused = self.network_presentation == "focus"
        if focused:
            border = self.spec.color
        p.setBrush(QColor(body_color))
        selected = self.isSelected() and not self.cap_focused
        outline = QPen(QColor("#dda05d" if selected else border),
                       1.5 if focused else 1.7 if supervisor or loop_body or selected else 1)
        outline.setCosmetic(focused)
        p.setPen(outline)
        p.drawRoundedRect(rect, radius, radius)
        clip = QPainterPath()
        clip.addRoundedRect(rect.adjusted(1, 1, -1, -1), radius - 1, radius - 1)
        p.setClipPath(clip)
        p.fillRect(QRectF(1, 1, self.W - 2, 47), QColor(header_color))
        p.fillRect(QRectF(1, 1, 3, 47), QColor(self.spec.color))
        p.setPen(QColor(self.spec.color))
        p.setFont(QFont("Sans", 18))
        p.drawText(QRectF(14, 7, 27, 30), Qt.AlignmentFlag.AlignCenter, self.spec.icon)
        title_right = self.W - 12
        if self.mesh_reference:
            badge = QRectF(self.W - 30, 9, 20, 20)
            p.setPen(QPen(QColor("#a3cbb6"), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(badge)
            p.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, "R")
            title_right = badge.left() - 7
        if self.node.kind in AI_KINDS:
            label = self.cost_label()
            p.setFont(QFont("Noto Sans CJK SC", 8))
            width = QFontMetricsF(p.font()).horizontalAdvance(label) + 14
            badge = QRectF(self.W - 10 - width, 8, width, 20)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#263d36"))
            p.drawRoundedRect(badge, 4, 4)
            p.setPen(QColor("#a3cbb6"))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)
            title_right = badge.left() - 7
        if show_title:
            p.setFont(label_font(NODE_TITLE_SIZE))
            p.setPen(QColor("#dfe1e4"))
            title_width = max(0, title_right - 48)
            title = QFontMetricsF(p.font()).elidedText(self.node.name, Qt.TextElideMode.ElideRight, title_width)
            p.drawText(QRectF(48, 6, title_width, 24), Qt.AlignmentFlag.AlignVCenter, title)
        p.setFont(QFont("Sans", 7))
        p.setPen(QColor("#8f959e"))
        p.drawText(QRectF(49, 28, 190, 14), self.spec.subtitle)
        if self.loop_member:
            p.setFont(QFont("Sans", 11))
            p.setPen(QColor("#b4c5fa"))
            p.drawText(QRectF(self.W - 28, 25, 19, 19), Qt.AlignmentFlag.AlignCenter, "↻")
        p.setFont(QFont("Sans", 8))
        for (output, name), port in self.ports.items():
            if name == "ai_context":
                continue
            p.setPen(QColor("#e1e3e7" if port.datatype == "exec" else "#929ba5"))
            y = port.y() if output else self.body_input_y[name]
            rect = QRectF(self.W - 103 if output else 14, y - 9, 89, 18)
            label = port.label
            if not output and name in self.switch_input_index:
                index = self.switch_input_index[name]
                label = f"{index} · {label}"
                if self.node.params["source"] == index:
                    p.setPen(QColor("#e8b979"))
            p.drawText(rect, Qt.AlignmentFlag.AlignRight if output else Qt.AlignmentFlag.AlignLeft, label)
        if self.spec.executable and (self.spec.inputs or self.spec.outputs):
            p.setPen(QPen(QColor("#3b4047"), 1))
            p.drawLine(14, self.exec_divider, self.W - 14, self.exec_divider)
        if self.node.kind in SKILL_NODES:
            self.paint_skills(p)
        elif self.global_rows:
            self.paint_global_variables(p)
        p.setClipping(False)
        if self.cap_rect is not None and self.node.ai_cap and self.node.ai_cap["enabled"]:
            self.paint_cap_forwarding(p)
        p.setPen(QPen(QColor("#3b4047"), 1))
        p.drawLine(1, self.footer_bottom - self.FOOTER_HEIGHT, self.W - 1, self.footer_bottom - self.FOOTER_HEIGHT)
        color, label = STATE_LABELS[self.state]
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(15, self.footer_bottom - 13), 2.7, 2.7)
        p.setPen(QColor(color))
        p.setFont(QFont("Noto Sans CJK SC", 7))
        p.drawText(QRectF(25, self.footer_bottom - 22, 130, 18), label)
        p.setPen(QColor("#67717e"))
        id_right = self.display_proxy.x() - 7 if self.parameters.fields else self.W - 13
        p.drawText(QRectF(id_right - 45, self.footer_bottom - 22, 45, 18), Qt.AlignmentFlag.AlignRight, self.node.id[:6])

    def paint_global_variables(self, painter):
        top = self.footer_bottom
        painter.fillRect(QRectF(1, top, self.W - 2, self.H - top), QColor("#25282d"))
        painter.setPen(QColor("#454a52"))
        painter.drawLine(1, top, self.W - 1, top)
        painter.setFont(QFont("Noto Sans CJK SC", 8))
        metrics = QFontMetricsF(painter.font())
        for index, (name, value) in enumerate(self.global_rows):
            y = top + self.GLOBAL_PADDING + index * self.GLOBAL_ROW_HEIGHT
            key_box = QRectF(14, y, 106, self.GLOBAL_ROW_HEIGHT)
            value_box = QRectF(126, y, self.W - 140, self.GLOBAL_ROW_HEIGHT)
            painter.setPen(QColor("#d5c9e9"))
            painter.drawText(key_box, Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(name, Qt.TextElideMode.ElideRight, key_box.width()))
            painter.setPen(QColor("#b7c0ca"))
            painter.drawText(value_box, Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(value or '""', Qt.TextElideMode.ElideMiddle, value_box.width()))

    def paint_skills(self, painter):
        y = self.footer_bottom
        files = self.node.params["skill_files"]
        painter.fillRect(QRectF(1, y, self.W - 2, self.H - y),
                         QColor("#303d57" if self.skill_drop_highlight else "#25282d"))
        painter.setPen(QColor("#79aef2" if self.skill_drop_highlight else "#454a52"))
        painter.drawLine(1, y, self.W - 1, y)
        label = "AgentSkill" if files else "拖入 AgentSkill 以挂载"
        painter.setFont(QFont("Noto Sans CJK SC", 8))
        painter.setPen(QColor("#afcbf5" if self.skill_drop_highlight else "#9ba5b2"))
        painter.drawText(QRectF(14, y, self.W - 28, self.SKILL_HEADER_HEIGHT), Qt.AlignmentFlag.AlignVCenter, label)
        y += self.SKILL_HEADER_HEIGHT
        metrics = QFontMetricsF(painter.font())
        for index, title in enumerate(self.skill_names):
            painter.fillRect(QRectF(14, y + 6, 3, 6), QColor(self.spec.color))
            painter.setPen(QColor("#d5c9e9"))
            remove = self.skill_remove_rect(index)
            row = QRectF(24, y, remove.left() - 28, self.SKILL_ROW_HEIGHT)
            name = metrics.elidedText(title, Qt.TextElideMode.ElideRight, row.width())
            painter.drawText(row, Qt.AlignmentFlag.AlignVCenter, name)
            painter.setPen(QColor("#bbc0c9"))
            painter.drawText(remove, Qt.AlignmentFlag.AlignCenter, "×")
            y += self.SKILL_ROW_HEIGHT

    def skill_remove_rect(self, index):
        y = self.footer_bottom + self.SKILL_HEADER_HEIGHT + index * self.SKILL_ROW_HEIGHT
        return QRectF(self.W - 30, y, 24, self.SKILL_ROW_HEIGHT)

    def skill_remove_at(self, pos):
        if self.node.kind in SKILL_NODES and self.network_presentation != "compact":
            for index, path in enumerate(self.node.params["skill_files"]):
                if self.skill_remove_rect(index).contains(pos):
                    return index, path
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed_skill = self.skill_remove_at(event.pos())
            if self.pressed_skill is not None:
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.pressed_skill is not None:
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.pressed_skill is not None:
            pressed, self.pressed_skill = self.pressed_skill, None
            if pressed == self.skill_remove_at(event.pos()):
                self.scene().remove_skill_requested.emit(self.node.id, pressed[0])
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def status_outline(self):
        path = self.boundary_path() if self.is_boundary else QPainterPath()
        if not self.is_boundary:
            corner = 17 if self.is_variable else 11 if self.node.kind == "ai_validate" else 6
            path.addRoundedRect(QRectF(0, 0, self.W, self.H), corner, corner)
        return path

    def paint_status_glow(self, painter):
        color = QColor(STATE_LABELS[self.state][0])
        path = self.status_outline()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for ring in range(6, 0, -1):
            color.setAlpha(22 + (6 - ring) * 16)
            painter.setPen(QPen(color, 2 * 7.8 * ring / 6))
            painter.drawPath(path)

    def focus_cap(self, focused):
        focused = focused and self.cap_rect is not None
        if self.cap_focused != focused:
            self.cap_focused = focused
            if scene := self.scene():
                scene.update_connection_highlights()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged and not value:
            self.cap_focused = False
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.scene():
            self.node.x, self.node.y = value.x(), value.y()
            self.layout_bound_views()
            self.scene().update_edges()
        return super().itemChange(change, value)


class GroupVariableItem(QGraphicsObject):
    """A shared cross-group value, compact until explicitly opened."""

    def __init__(self, key, datatype, output, name, state):
        super().__init__()
        self.key, self.datatype, self.output, self.name = key, datatype, output, name
        self.edges = []
        self.color = QColor(PORT_COLORS[datatype])
        self.title = f"{'OUT' if output else 'IN'}  ·  {name}"
        self.peers = []
        self.connection_highlight = False
        self.selected_input = None
        self.expanded = state.get("expanded", False)
        self.offset = state.get("offset") if state.get("layout") == "port" else None
        self.owner = None
        self.source_name = ""
        self.setZValue(3)
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable | QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    @property
    def W(self):
        return 224 if self.expanded else 24

    @property
    def H(self):
        return 94 if self.expanded else 14

    @property
    def edge(self):
        return self.edges[0]

    @property
    def peer(self):
        return self.peers[0] if self.peers else None

    @property
    def highlighted(self):
        return self.isSelected() or self.connection_highlight

    @property
    def selected_edge(self):
        return next((edge for edge in self.edges if (edge.target, edge.input) == self.selected_input), self.edge)

    def select_port(self, port=None):
        selected_input = (port.node.node.id, port.name) if port is not None and not self.output else None
        scene = self.scene()
        if not self.isSelected():
            scene.clearSelection()
            self.selected_input = selected_input
            self.setSelected(True)
        elif self.selected_input != selected_input:
            self.selected_input = selected_input
            scene.update_connection_highlights()

    def toggle_expanded(self):
        self.prepareGeometryChange()
        self.expanded = not self.expanded
        if self.scene():
            self.save_state()
            self.scene().update_edges()
        self.update()

    def save_state(self):
        self.scene().group_variable_states[self.key] = {"expanded": self.expanded, "offset": self.offset, "layout": "port"}

    def anchor(self):
        if not self.expanded:
            return self.primary_port.scenePos()
        return self.pos() + QPointF(0, self.H / 2)

    def target_anchor(self):
        return self.pos() + QPointF(self.W, self.H / 2) if self.expanded else self.anchor()

    @property
    def primary_port(self):
        edge = self.edge
        return self.owner.ports[(True, edge.output)] if self.output else self.owner.ports[(False, edge.input)]

    def boundingRect(self):
        return QRectF(-6, -6, self.W + 12, self.H + 12)

    def shape(self):
        path = QPainterPath()
        rect = QRectF(0, 0, self.W, self.H)
        if self.expanded:
            path.addRoundedRect(rect, 6, 6)
        else:
            path.addRoundedRect(rect, 3, 3)
        return path

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged and not value:
            self.selected_input = None
        scene = self.scene()
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and scene and self.owner and self.expanded and not scene.laying_out_groups:
            delta = value - self.owner.pos()
            self.offset = [delta.x(), delta.y()]
            self.save_state()
            scene.update_edges()
        return super().itemChange(change, value)

    def paint(self, painter, option, widget=None):
        if not self.expanded:
            return  # The folded reference is the original port, painted as a solid pad.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.highlighted:
            glow = QColor(self.color)
            glow.setAlpha(50)
            painter.setPen(QPen(glow, 9))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(self.shape())
        painter.setPen(QPen(self.color,
                            2.5 if self.highlighted else 1.5))
        painter.setBrush(QColor("#2b2e33"))
        painter.drawPath(self.shape())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#34373c"))
        painter.drawRoundedRect(QRectF(2, 2, self.W - 4, 29), 4, 4)
        painter.setBrush(self.color)
        painter.drawEllipse(QPointF(0, self.H / 2), 4, 4)
        painter.setPen(self.color.lighter(120))
        painter.setFont(QFont("Noto Sans CJK SC", 8, QFont.Weight.DemiBold))
        title = QFontMetricsF(painter.font()).elidedText(self.title, Qt.TextElideMode.ElideRight, self.W - 24)
        painter.drawText(QRectF(12, 8, self.W - 24, 22), Qt.AlignmentFlag.AlignVCenter, title)
        painter.setFont(QFont("Noto Sans CJK SC", 8))
        painter.setPen(QColor("#d7dce2"))
        source = QFontMetricsF(painter.font()).elidedText(self.source_name, Qt.TextElideMode.ElideRight, self.W - 24)
        painter.drawText(QRectF(12, 35, self.W - 24, 22), Qt.AlignmentFlag.AlignVCenter, source)
        painter.setPen(QColor("#a2abb7"))
        painter.drawText(QRectF(12, 64, self.W - 24, 20), f"{len(self.edges)} 处引用 · 中键收起")


class ScopeFrame(QGraphicsObject):
    def __init__(self, *, loop=False):
        super().__init__()
        self.loop = loop
        self.members = ()
        self.rect = QRectF()
        self.setZValue(-4 if loop else -3)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("拖动边框或标题，移动整个循环体" if loop else "拖动边框或标题，移动整组")

    def sync(self, title, color, members, nodes, endpoints=(), *, header_space=0):
        self.members = tuple(members)
        rect = QRectF()
        for nid in self.members:
            if node := nodes.get(nid):
                rect = rect.united(node.sceneBoundingRect())
        for item in endpoints:
            rect = rect.united(item.sceneBoundingRect())
        # Leave a separate gutter when a loop and a manual group surround the same nodes.
        padding = (-36, -79 - header_space, 36, 36) if self.loop else (-25, -43, 25, 25)
        frame = rect.adjusted(*padding)
        if frame != self.rect:
            self.prepareGeometryChange()
            self.rect = frame
        self.title = title
        self.color = QColor(color)
        self.update()

    def boundingRect(self):
        return self.rect.adjusted(-5, -5, 5, 5)

    def shape(self):
        outline = QPainterPath()
        outline.addRoundedRect(self.rect, 10, 10)
        stroke = QPainterPathStroker()
        stroke.setWidth(10)
        edge = stroke.createStroke(outline)
        header = QPainterPath()
        header.addRect(QRectF(self.rect.left(), self.rect.top(), self.rect.width(), 35))
        return edge.united(header)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.update()
        return super().itemChange(change, value)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        selected = self.isSelected()
        border = QColor("#dda05d") if selected else QColor(self.color)
        if not selected:
            border.setAlpha(170)
        fill = QColor(self.color)
        fill.setAlpha(20 if self.loop else 38)
        style = Qt.PenStyle.DashLine if self.loop and not selected else Qt.PenStyle.SolidLine
        painter.setPen(QPen(border, 2.2 if selected else 1.4, style))
        painter.setBrush(fill)
        painter.drawRoundedRect(self.rect, 10, 10)
        scale = QStyleOptionGraphicsItem.levelOfDetailFromTransform(painter.worldTransform())
        if not title_needs_label(scale, SCOPE_TITLE_SIZE):
            title = self.rect.adjusted(15, 5, -15, 0)
            title.setHeight(27)
            painter.setFont(label_font(SCOPE_TITLE_SIZE))
            painter.setPen(border if selected else self.color.lighter(145))
            text = painter.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, int(title.width()))
            painter.drawText(title, Qt.AlignmentFlag.AlignVCenter, text)


class GroupItem(ScopeFrame):
    def __init__(self, group_id):
        super().__init__()
        self.group_id = group_id


@dataclass
class ScopeDrag:
    origin: QPointF
    screen_origin: QPoint
    positions: dict[NodeItem, QPointF]
    started: bool = False


class ReferenceLinkItem(QGraphicsPathItem):
    """Selection-only bridge between two references to the same value."""

    def __init__(self, source, target, target_port):
        super().__init__()
        self.source, self.target, self.target_port = source, target, target_port
        self.setZValue(1)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setVisible(False)

    def refresh(self):
        target = self.target.anchor() if self.target.expanded else self.target_port.scenePos()
        self.setPath(curve(self.source.primary_port.scenePos(), target))
        self.setPen(QPen(self.source.color, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))

    def paint(self, painter, option, widget=None):
        glow = QColor(self.source.color)
        glow.setAlpha(45)
        painter.setPen(QPen(glow, 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(self.path())
        super().paint(painter, option, widget)


class EdgeItem(QGraphicsPathItem):
    def __init__(self, edge, source, target, active=True):
        super().__init__()
        self.edge, self.source, self.target = edge, source, target
        self.active = active
        self.group_variables = ()
        self.link_highlight = False
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(1 if edge.is_execution else 0)
        self.refresh()

    def refresh(self):
        owner, viewer = self.source.node, self.target.node
        if self.group_variables:
            output, input = self.group_variables
            source, target = self.source.scenePos(), self.target.scenePos()
            path = QPainterPath()
            if output.expanded:
                path.addPath(curve(source, output.anchor()))
            if input.expanded:
                path.addPath(curve(input.target_anchor(), target))
            self.setPath(path)
        elif viewer.view_owner is owner and not self.edge.is_execution:
            index = owner.bound_views.index(viewer)
            preceding = owner.bound_views[index - 1] if index else owner
            path = QPainterPath(preceding.pos() + QPointF(preceding.W / 2, preceding.H))
            path.lineTo(viewer.pos() + QPointF(viewer.W / 2, 0))
            self.setPath(path)
        else:
            source, target = self.source.scenePos(), self.target.scenePos()
            if owner.is_null and viewer.is_null and abs(source.y() - target.y()) < .5:
                path = QPainterPath(source)
                path.lineTo(target)
            elif self.edge.output == "completed":
                path = self.completed_path(source, target)
            else:
                path = curve(source, target)
            self.setPath(path)
        if self.edge.is_execution:
            color, width = PORT_COLORS["exec"], 4.5 if self.isSelected() or self.link_highlight else 3.5
        else:
            color = QColor(PORT_COLORS[self.source.datatype])
            width = 3.5 if self.isSelected() else 3 if self.link_highlight else 1.7
        style = Qt.PenStyle.SolidLine if self.active else Qt.PenStyle.DashLine
        self.setPen(QPen(QColor(color), width, style, Qt.PenCapStyle.RoundCap))

    def completed_path(self, source, target):
        scene = self.scene()
        members = getattr(scene, "loop_scopes", {}).get(self.edge.source, ())
        items = [scene.node_items[nid] for nid in members]
        if not any(item.is_null for item in items) or target.x() - source.x() < 90:
            return curve(source, target)
        # Leave the loop below its cards, in the gap above the validation return line.
        y = max(item.sceneBoundingRect().bottom() for item in items if not item.is_null) + 22
        left, right = source.x() + 32, target.x() - 44
        points = [source, QPointF(left, source.y()), QPointF(left, y), QPointF(right, y),
                  QPointF(right, target.y()), target]
        path = QPainterPath(source)
        for previous, corner, following in zip(points, points[1:], points[2:]):
            before, after = QLineF(corner, previous), QLineF(corner, following)
            radius = min(10., before.length() / 2, after.length() / 2)
            before.setLength(radius)
            after.setLength(radius)
            path.lineTo(before.p2())
            path.quadTo(corner, after.p2())
        path.lineTo(target)
        return path

    def shape(self):
        stroker = QPainterPathStroker()
        stroker.setWidth(14)
        return stroker.createStroke(self.path())

    def paint(self, painter, option, widget=None):
        self.refresh()
        if self.link_highlight and not self.edge.is_execution:
            glow = QColor(PORT_COLORS[self.source.datatype])
            glow.setAlpha(55)
            painter.setPen(QPen(glow, 8, self.pen().style(), Qt.PenCapStyle.RoundCap))
            painter.drawPath(self.path())
        if self.active and self.edge.is_execution and self.isSelected():
            painter.setPen(QPen(QColor("#b18c5e"), 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(self.path())
        painter.setPen(self.pen())
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())


class GraphScene(QGraphicsScene):
    remove_skill_requested = Signal(str, int)
    changed_graph = Signal()
    parameters_edited = Signal(str)
    parameter_selected = Signal(str, str)
    message = Signal(str)
    nucleus_login = Signal(str)
    module_opened = Signal(object)

    def __init__(self):
        super().__init__()
        self.graph = None
        self.api_config = APIConfig()
        self.display_modes = {}
        self.network_view_mode = "full"
        self.module_cards, self.module_links = {}, []
        self.frozen_nodes = set()
        self.node_items, self.edge_items = {}, []
        self.group_items = {}
        self.loop_frames = {}
        self.loop_scopes = {}
        self.group_variables = {}
        self.group_variable_states = {}
        self.reference_links = {}
        self.mesh_preview_nodes = {}
        self.laying_out_groups = False
        self.loading = False
        self.pending, self.temporary = None, None
        self.moving_edge = None
        self.dragged_view = None
        self.scope_drag = None
        self.moving_scope = False
        self.setSceneRect(-3000, -2400, 7000, 5600)
        self.selectionChanged.connect(self.update_connection_highlights)
        self.status_timer = QTimer(self)
        self.status_timer.setInterval(40)
        self.status_timer.timeout.connect(self.animate_running_nodes)

    def set_status_animation(self, running):
        if running:
            self.status_timer.start()
        else:
            self.status_timer.stop()

    def animate_running_nodes(self):
        if any(node.state == "running" for node in self.node_items.values()):
            self.update()

    def set_mesh_preview_nodes(self, nodes):
        for nid in self.mesh_preview_nodes.keys() | nodes.keys():
            if item := self.node_items.get(nid):
                item.mesh_preview_color = nodes.get(nid)
                item.update()
        self.mesh_preview_nodes = nodes

    def load(self, graph, states=None, results=None):
        self.loading = True
        self.cancel_connection()
        self.dragged_view = None
        self.scope_drag = None
        self.clear()
        self.graph = graph
        self.node_items, self.edge_items = {}, []
        self.group_items = {}
        self.loop_frames = {}
        self.loop_scopes = {}
        self.group_variables = {}
        self.reference_links = {}
        self.module_cards, self.module_links = {}, []
        for node in graph.nodes.values():
            self.add_node_item(node, (states or {}).get(node.id, "idle"), (results or {}).get(node.id))
        self.update_edges(rebuild=True)
        if results:
            self.set_frozen_nodes(self.frozen_nodes, results)
        self.loading = False
        self.update_connection_highlights()
        self.setSceneRect(self.sceneRect().united(self.content_rect().adjusted(-1000, -600, 1000, 600)))

    def add_node_item(self, node, state="idle", result=None):
        item = NodeItem(node, self.graph, self.display_modes.get(node.id, "partial"))
        item.parameters.edited.connect(lambda nid=node.id: self.parameters_edited.emit(nid))
        item.parameters.message.connect(self.message)
        item.parameters.nucleus_login.connect(self.nucleus_login)
        item.state, item.result = state, result
        item.mesh_preview_color = self.mesh_preview_nodes.get(node.id)
        item.frozen = node.id in self.frozen_nodes
        item.refresh()
        self.node_items[node.id] = item
        self.addItem(item)
        self.present_node(item)
        return item

    def present_node(self, item):
        node = item.node
        mode = self.network_view_mode
        has_analysis = bool(node.ai_cap and node.ai_cap["enabled"])
        focused = (
            mode == "validation" and node.kind == "ai_validate"
            or mode == "analysis" and (
                node.kind in AI_KINDS and node.kind != "ai_validate"
                or has_analysis
            )
            or mode == "functions" and node.kind not in AI_KINDS + ("begin", "end", "exec_switch", "exec_gate", "foreach")
            and not has_analysis and (node.spec.executable or node.kind == "mesh_import")
        )
        presentation = "normal" if mode in ("full", "modules") else "focus" if focused else "compact"
        models = []
        if focused and mode in ("validation", "analysis"):
            if node.kind in NODE_PROVIDERS:
                models.append(self.api_model_label(node.kind, node.params))
            if has_analysis:
                model = self.api_model_label("ai_cap", node.ai_cap)
                models.append(f"输入分析 · {model}" if models else model)
        item.set_network_presentation(presentation, tuple(models))

    def api_model_label(self, kind, params):
        try:
            effective = resolve_profile(kind, params, self.api_config)
        except ValueError:
            return "API 模板不可用"
        return f"{effective['provider']} · {effective['model']}"

    def set_network_view_mode(self, mode):
        if self.network_view_mode == mode:
            return
        self.cancel_connection()
        if mode == "modules":
            self.clearSelection()
        self.network_view_mode = mode
        for item in self.node_items.values():
            self.present_node(item)
        self.update_edges()
        self.setSceneRect(self.sceneRect().united(self.content_rect().adjusted(-600, -400, 600, 400)))

    def sync_network_overview(self, rebuild=False):
        modules = self.network_view_mode == "modules"
        if rebuild or not modules:
            for item in (*self.module_links, *self.module_cards.values()):
                self.removeItem(item)
            self.module_cards, self.module_links = {}, []
        if modules and not self.module_cards and self.graph is not None:
            self.module_cards, self.module_links = build_overview(self, PORT_COLORS)
            for item in (*self.module_links, *self.module_cards.values()):
                self.addItem(item)
        for item in (*self.node_items.values(), *self.edge_items, *self.group_items.values(),
                     *self.loop_frames.values(), *self.group_variables.values()):
            item.setVisible(not modules)
        if modules:
            for item in self.reference_links.values():
                item.hide()

    def add_edge_item(self, edge):
        a, b = self.node_items[edge.source], self.node_items[edge.target]
        item = EdgeItem(edge, a.ports[(True, edge.output)], b.ports[(False, edge.input)],
                        self.graph.active_edge(edge, self.frozen_nodes))
        self.addItem(item)
        self.edge_items.append(item)

    def insert_null(self, edge, position):
        try:
            node = self.graph.insert_null(edge, position.x() - 11, position.y() - 10)
        except ValueError as exc:
            self.message.emit(str(exc))
            return
        item = self.add_node_item(node)
        self.update_edges(rebuild=True)
        self.clearSelection()
        item.setSelected(True)
        self.changed_graph.emit()

    def update_edges(self, rebuild=False):
        if self.laying_out_groups or self.moving_scope:
            return
        if rebuild:
            for item in self.edge_items:
                self.remove_edge_item(item)
            self.edge_items = []
            self.sync_view_bindings()
            for edge in self.graph.edges:
                self.add_edge_item(edge)
            self.update_loop_members()
        self.update_groups()
        self.sync_loop_frames()
        for item in self.edge_items:
            item.refresh()
        self.sync_network_overview(rebuild)
        self.update_connection_highlights()
        self.update()

    def remove_group_variables(self, item):
        # Endpoints are shared by all edges with the same source output.
        item.group_variables = ()

    def remove_edge_item(self, item):
        self.remove_group_variables(item)
        self.removeItem(item)

    def update_loop_members(self):
        members = set()
        scopes = {}
        if any(node.kind == "foreach" or (node.kind == "ai_validate"
               and (node.params["retry_attempts"] != 1 or node.params["continue_on_progress"]))
               for node in self.graph.nodes.values()):
            try:
                _, bodies, reviews = execution_with_validation_loops(self.graph)
                members.update(nid for body in bodies.values() for nid in body)
                members.update(reviews)
                members.update(nid for owner, review in reviews.items() for nid in review.owned(owner))
                scopes.update((owner, (owner, *body)) for owner, body in bodies.items() if body)
                scopes.update((owner, (owner, *review.owned(owner))) for owner, review in reviews.items() if review.owned(owner))
            except ValueError:
                # An incomplete loop is editable while the connection is being fixed.
                pass
        self.loop_scopes = scopes
        for nid, item in self.node_items.items():
            in_loop = nid in members
            if item.loop_member != in_loop:
                item.loop_member = in_loop
                item.update()
        self.sync_loop_frames()

    def sync_loop_frames(self):
        if self.graph is None:
            return
        owners = self.loop_scopes.keys() & self.graph.nodes.keys()
        for owner in self.loop_frames.keys() - owners:
            self.removeItem(self.loop_frames.pop(owner))
        for owner in owners:
            frame = self.loop_frames.get(owner)
            if frame is None:
                frame = self.loop_frames[owner] = ScopeFrame(loop=True)
                self.addItem(frame)
            members = [nid for nid in self.loop_scopes[owner] if nid in self.node_items and nid in self.graph.nodes]
            bound_views = [view for nid in members for view in self.node_items[nid].bound_views]
            node = self.graph.nodes[owner]
            label = "校验循环" if node.kind == "ai_validate" else "循环体"
            nested = any(nid != owner and nid in owners for nid in members)
            frame.sync(f"{label} · {node.name}", "#7889bd", members, self.node_items, bound_views,
                       header_space=36 if nested else 0)

    def update_groups(self):
        if self.graph is None:
            return
        self.laying_out_groups = True
        for key in list(self.group_items.keys() - self.graph.groups.keys()):
            self.removeItem(self.group_items.pop(key))
        memberships = {nid: key for key, group in self.graph.groups.items() for nid in group["members"]}
        for node in self.node_items.values():
            for port in node.ports.values():
                port.reference = None
        routes, edge_keys = {}, {}
        for item in self.edge_items:
            edge = item.edge
            source, target = memberships.get(edge.source), memberships.get(edge.target)
            if edge.is_execution or source is None or target is None or source == target:
                self.remove_group_variables(item)
                continue
            keys = (("out", edge.source, edge.output), ("in", target, edge.source, edge.output))
            edge_keys[item] = keys
            for output, key, group, owner in ((True, keys[0], source, edge.source), (False, keys[1], target, edge.target)):
                route = routes.setdefault(key, {"output": output, "group": group, "owner": owner, "edges": [],
                                                "datatype": item.source.datatype})
                route["edges"].append(edge)
        for key in list(self.group_variables.keys() - routes.keys()):
            self.removeItem(self.group_variables.pop(key))
        paired = {key: [] for key in self.graph.groups}
        stacks = {}
        for key, route in routes.items():
            endpoint = self.group_variables.get(key)
            edge = route["edges"][0]
            if endpoint is None:
                endpoint = self.group_variables[key] = GroupVariableItem(
                    key, route["datatype"], route["output"], PORT_NAMES.get(edge.output, edge.output),
                    self.group_variable_states.get(key, {}))
                self.addItem(endpoint)
            endpoint.edges = route["edges"]
            endpoint.datatype = route["datatype"]
            endpoint.color = QColor(PORT_COLORS[endpoint.datatype])
            endpoint.peers = []
            endpoint.owner = self.node_items[route["owner"]]
            endpoint.source_name = self.graph.nodes[edge.source].name
            destinations = [f"{self.graph.nodes[e.target].name}.{e.input}" for e in endpoint.edges]
            endpoint.setToolTip(f"{endpoint.title} · {endpoint.source_name}.{edge.output}\n" + "\n".join(destinations) +
                                "\n选中后中键展开／收起 · 拖动调整位置")
            owner, output = endpoint.owner, route["output"]
            bucket = (route["owner"], output)
            stacked = stacks.get(bucket, 0)
            port = endpoint.primary_port
            if not endpoint.expanded:
                position = port.scenePos() - QPointF(endpoint.W / 2, endpoint.H / 2)
            elif endpoint.offset is not None:
                position = owner.pos() + QPointF(*endpoint.offset)
            else:
                position = port.scenePos() + QPointF(42 if output else -42 - endpoint.W, -endpoint.H / 2 + stacked)
            endpoint.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, endpoint.expanded)
            endpoint.setPos(position)
            stacks[bucket] = stacked + endpoint.H + 12
            paired[route["group"]].append(endpoint)
        bridges = {}
        for item, keys in edge_keys.items():
            outgoing, incoming = (self.group_variables[key] for key in keys)
            item.group_variables = outgoing, incoming
            item.source.reference, item.target.reference = outgoing, incoming
            if incoming not in outgoing.peers:
                outgoing.peers.append(incoming)
                incoming.peers.append(outgoing)
            bridges[(*keys, item.edge.target, item.edge.input)] = item.target
        for node in self.node_items.values():
            for port in node.ports.values():
                if port.datatype != "exec":
                    folded = port.reference is not None and not port.reference.expanded
                    port.setRect(QRectF(-12, -7, 24, 14) if folded else QRectF(-5, -5, 10, 10))
                    port.update()
        for key in list(self.reference_links.keys() - bridges):
            self.removeItem(self.reference_links.pop(key))
        for key, target_port in bridges.items():
            if key not in self.reference_links:
                link = self.reference_links[key] = ReferenceLinkItem(self.group_variables[key[0]], self.group_variables[key[1]], target_port)
                self.addItem(link)
            self.reference_links[key].refresh()
        for key, group in self.graph.groups.items():
            item = self.group_items.get(key)
            if item is None:
                item = self.group_items[key] = GroupItem(key)
                self.addItem(item)
            item.sync(group["title"], group["color"], group["members"], self.node_items, paired[key])
        self.laying_out_groups = False

    def update_connection_highlights(self):
        if self.loading or self.laying_out_groups or self.graph is None or self.network_view_mode == "modules":
            return
        selected = self.selectedItems()
        selected_nodes = set()
        preview_nodes, cap_inputs = set(), {}
        for item in selected:
            if isinstance(item, NodeItem):
                nid = item.node.id
                if item.node.kind in VIEW_BINDINGS:
                    preview_nodes.add(nid)
                elif item.cap_focused:
                    cap_inputs[nid] = item.cap_input_y
                else:
                    selected_nodes.add(nid)
        direct_edges = {item.edge for item in selected if isinstance(item, EdgeItem)}
        output_ports = set()
        for item in selected:
            if isinstance(item, GroupVariableItem):
                if item.output:
                    output_ports.add((item.edge.source, item.edge.output))
                else:
                    direct_edges.add(item.selected_edge)
        colors = {nid: set() for nid in self.node_items}
        highlighted_references, highlighted_ports = set(), set()
        for item in self.edge_items:
            edge = item.edge
            item.link_highlight = (edge in direct_edges or edge.source in selected_nodes or edge.target in selected_nodes
                                   or edge.target in preview_nodes or edge.input in cap_inputs.get(edge.target, ())
                                   or (edge.source, edge.output) in output_ports)
            if item.link_highlight:
                color = PORT_COLORS[item.source.datatype]
                colors[edge.source].add(color)
                colors[edge.target].add(color)
                highlighted_references.update(item.group_variables)
                highlighted_ports.update((item.source, item.target))
            item.refresh()
        for endpoint in self.group_variables.values():
            endpoint.connection_highlight = endpoint in highlighted_references
            endpoint.update()
        for link in self.reference_links.values():
            link.setVisible(link.target_port in highlighted_ports)
        for nid, item in self.node_items.items():
            item.connection_colors = colors[nid]
            for port in item.ports.values():
                highlighted = port in highlighted_ports
                if port.connection_highlight != highlighted:
                    port.connection_highlight = highlighted
                    port.update()
            item.update()
        self.update()

    def select_group_members(self, key):
        self.clearSelection()
        for nid in self.graph.groups[key]["members"]:
            if nid in self.node_items:
                self.node_items[nid].setSelected(True)

    def sync_view_bindings(self):
        for item in self.node_items.values():
            item.bound_views.clear()
            item.view_owner = None
        for owner_id, viewer_id in self.graph.view_bindings():
            owner = self.node_items.get(owner_id)
            viewer = self.node_items.get(viewer_id)
            if owner is not None and viewer is not None:
                owner.bound_views.append(viewer)
                viewer.view_owner = owner
        for item in self.node_items.values():
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, item.view_owner is None)
            item.layout_bound_views()
        self.update_edges()

    def set_frozen_nodes(self, nodes, results=None):
        self.frozen_nodes = set(nodes)
        for nid, item in self.node_items.items():
            item.frozen = nid in self.frozen_nodes
            item.update()
        execution_cache = {}
        for edge in self.edge_items:
            try:
                edge.active = self.graph.active_edge(edge.edge, self.frozen_nodes, results, execution_cache)
            except ValueError:
                edge.active = False
            edge.refresh()
        for link in self.module_links:
            link.refresh()

    def port_at(self, pos):
        return next((i for i in self.items(QRectF(pos.x()-7, pos.y()-7, 14, 14)) if isinstance(i, Port)), None)

    def node_at(self, pos, exclude=None):
        for item in self.items(pos):
            while item is not None and not isinstance(item, NodeItem):
                item = item.parentItem()
            if item is not None and item is not exclude:
                return item
        return None

    def view_owner_at(self, kind, pos, exclude=None):
        if kind in VIEW_BINDINGS and (item := self.node_at(pos, exclude)) and view_output(item.node, kind):
            return item
        return None

    def cancel_connection(self):
        if self.temporary is not None:
            self.removeItem(self.temporary)
        self.pending, self.temporary, self.moving_edge = None, None, None

    def cut_segment(self, start, end):
        if start == end:
            return False
        trace = QPainterPath(start)
        trace.lineTo(end)
        hits = [item for item in self.items(QPainterPathStroker().createStroke(trace)) if isinstance(item, EdgeItem)]
        if not hits:
            return False
        edges = {item.edge for item in hits}
        for item in hits:
            self.remove_edge_item(item)
        self.graph.edges = [edge for edge in self.graph.edges if edge not in edges]
        self.edge_items = [item for item in self.edge_items if item.edge not in edges]
        self.sync_view_bindings()
        self.update_loop_members()
        return True

    def start_scope_drag(self, item, event):
        if isinstance(item, ScopeFrame):
            members = set(item.members)
        elif isinstance(item, NodeItem) and item.node.id in self.loop_scopes:
            header = QRectF(0, 0, item.W, 48)
            if not header.contains(item.mapFromScene(event.scenePos())):
                return False
            members = set(self.loop_scopes[item.node.id])
        else:
            return False

        if not item.isSelected():
            self.clearSelection()
            item.setSelected(True)
        for selected in self.selectedItems():
            if isinstance(selected, NodeItem):
                members.add(selected.node.id)
            elif isinstance(selected, ScopeFrame):
                members.update(selected.members)
        positions = {}
        for nid in members:
            node = self.node_items.get(nid)
            if node is not None:
                # A bound preview or manager is positioned by its owner.
                while node.view_owner is not None:
                    node = node.view_owner
                positions[node] = node.pos()
        self.scope_drag = ScopeDrag(event.scenePos(), event.screenPos(), positions)
        return True

    def move_scope(self, event):
        drag = self.scope_drag
        if not drag.started:
            distance = (event.screenPos() - drag.screen_origin).manhattanLength()
            if distance < QApplication.startDragDistance():
                return
            drag.started = True
        delta = event.scenePos() - drag.origin
        self.set_node_positions({node: origin + delta for node, origin in drag.positions.items()})

    def set_node_positions(self, positions):
        self.moving_scope = True
        try:
            for node, position in positions.items():
                node.setPos(position)
        finally:
            self.moving_scope = False
        self.update_edges()

    def finish_scope_drag(self):
        drag, self.scope_drag = self.scope_drag, None
        if drag is not None and drag.started:
            self.changed_graph.emit()

    def mousePressEvent(self, event):
        port = self.port_at(event.scenePos())
        if port and event.button() == Qt.MouseButton.LeftButton:
            if port.reference is not None:
                port.reference.select_port(port)
            elif not port.output and port.name in port.node.cap_input_y:
                if not port.node.isSelected():
                    self.clearSelection()
                    port.node.setSelected(True)
                port.node.focus_cap(True)
            elif port.node.isSelected():
                port.node.focus_cap(False)
            self.pending = port
            if not port.output:
                incoming = [edge for edge in self.edge_items if edge.target is port]
                if len(incoming) == 1:
                    self.moving_edge = incoming[0]
            self.temporary = QGraphicsPathItem()
            self.temporary.setPen(QPen(QColor(PORT_COLORS[port.datatype]), 3.5 if port.datatype == "exec" else 1.7, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
            self.temporary.setZValue(9)
            self.addItem(self.temporary)
            event.accept()
            return
        item = self.itemAt(event.scenePos(), QTransform())
        if isinstance(item, NodeItem) and event.button() == Qt.MouseButton.LeftButton:
            item.focus_cap(item.cap_rect is not None and item.cap_rect.contains(item.mapFromScene(event.scenePos())))
        if event.button() == Qt.MouseButton.LeftButton and not event.modifiers():
            if item is None:
                item = next((frame for frame in self.selectedItems()
                             if isinstance(frame, ScopeFrame) and frame.rect.contains(event.scenePos())), None)
            if self.start_scope_drag(item, event):
                event.accept()
                return
        if isinstance(item, QGraphicsProxyWidget) and isinstance(item.parentItem(), NodeItem):
            node = item.parentItem()
            if event.button() == Qt.MouseButton.LeftButton:
                node.focus_cap(False)
            if not node.isSelected():
                self.clearSelection()
                node.setSelected(True)
            if item.widget() is node.parameters and event.button() == Qt.MouseButton.LeftButton:
                point = item.mapFromScene(event.scenePos()).toPoint()
                for key, row in node.parameters.rows.items():
                    if row.isVisible() and row.geometry().contains(point):
                        self.parameter_selected.emit(node.node.id, key)
                        break
        elif isinstance(item, NodeItem) and item.node.kind in VIEW_BINDINGS and event.button() == Qt.MouseButton.LeftButton:
            self.dragged_view = (item, item.pos())
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.scope_drag is not None:
            self.move_scope(event)
            event.accept()
            return
        if self.pending:
            end = event.scenePos()
            other = self.port_at(end)
            if self.moving_edge and (other is None or not other.output):
                path = curve(self.moving_edge.source.scenePos(), end)
            else:
                start = self.pending.scenePos()
                path = curve(start, end) if self.pending.output else curve(end, start)
            self.temporary.setPath(path)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.scope_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self.move_scope(event)
            self.finish_scope_drag()
            event.accept()
            return
        if self.pending:
            other = self.port_at(event.scenePos())
            moved = None
            source, target = None, None
            if other and other.output != self.pending.output:
                source, target = (self.pending, other) if self.pending.output else (other, self.pending)
            elif self.moving_edge and other and other is not self.pending:
                source, target = self.moving_edge.source, other
                moved = self.moving_edge.edge
            self.cancel_connection()
            if source and target:
                try:
                    self.graph.connect(source.node.node.id, source.name, target.node.node.id, target.name,
                                       replace=True, move=moved)
                    self.update_edges(rebuild=True)
                    self.changed_graph.emit()
                    if target.node.node.kind in ("omniLibPreview", "mesh_preview") and not target.node.isSelected():
                        self.clearSelection()
                        target.node.setSelected(True)
                except ValueError as exc:
                    self.message.emit(str(exc))
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if self.dragged_view is not None and event.button() == Qt.MouseButton.LeftButton:
            viewer, original_pos = self.dragged_view
            self.dragged_view = None
            if viewer.pos() != original_pos:
                owner = self.view_owner_at(viewer.node.kind, event.scenePos(), exclude=viewer)
                if owner and owner is not viewer.view_owner:
                    try:
                        self.graph.attach_view(owner.node.id, viewer.node.id)
                        self.update_edges(rebuild=True)
                    except ValueError as exc:
                        self.message.emit(str(exc))
            if viewer.view_owner:
                viewer.view_owner.layout_bound_views()
            viewer.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, viewer.view_owner is None)
        self.changed_graph.emit()

    def content_rect(self):
        rect = QRectF()
        items = ((*self.module_cards.values(), *self.module_links) if self.network_view_mode == "modules"
                 else (*self.node_items.values(), *self.group_items.values(), *self.loop_frames.values()))
        for item in items:
            rect = rect.united(item.sceneBoundingRect())
        return rect.adjusted(-55, -55, 55, 55) if items else QRectF(-250, -200, 500, 400)


class MiniMap(QWidget):
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.progress = None
        self.setFixedSize(188, 116)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("点击定位画布\n蓝色执行中 · 绿色已完成 · 虚线标记当前 3D 预览")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)

    def set_progress(self, percent):
        self.progress = percent
        self.update()

    def map_rect(self):
        footer = 22 if self.progress is not None else 0
        return QRectF(self.rect()).adjusted(9, 9, -9, -9-footer)

    def map_transform(self, area):
        content = self.view.scene().content_rect()
        scale = min(area.width()/content.width(), area.height()/content.height())
        transform = QTransform()
        transform.translate(area.center().x(), area.center().y())
        transform.scale(scale, scale)
        transform.translate(-content.center().x(), -content.center().y())
        return transform

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor("#41464e"))
        p.setBrush(QColor(29, 32, 36, 235))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 4, 4)
        scene = self.view.scene()
        area = self.map_rect()
        transform = self.map_transform(area)
        p.save()
        p.setClipRect(area.adjusted(-6, -6, 6, 6))
        visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        p.setBrush(QColor(220, 178, 116, 16))
        p.setPen(QPen(QColor("#b18c5e"), 1))
        p.drawRect(transform.mapRect(visible))
        if scene.network_view_mode == "modules":
            for link in scene.module_links:
                p.setPen(QPen(QColor(link.color), .75))
                p.drawPath(transform.map(link.path()))
            for card in scene.module_cards.values():
                p.fillRect(transform.mapRect(card.sceneBoundingRect()), card.color)
        else:
            self.paint_network(p, scene, transform)
        p.restore()
        if self.progress is not None:
            track = QRectF(10, self.height()-17, self.width()-54, 5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#3d454f"))
            p.drawRoundedRect(track, 2, 2)
            track.setWidth(track.width() * self.progress / 100)
            p.setBrush(QColor("#87cfa1"))
            p.drawRoundedRect(track, 2, 2)
            p.setFont(QFont("Sans", 8))
            p.setPen(QColor("#dce4e9"))
            p.drawText(QRectF(self.width()-40, self.height()-23, 30, 17),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{self.progress}%")

    def paint_network(self, p, scene, transform):
        for edge in scene.edge_items:
            color = QColor(PORT_COLORS["exec"] if edge.edge.is_execution else PORT_COLORS[edge.source.datatype])
            color.setAlpha(120 if edge.active else 55)
            p.setPen(QPen(color, 1.1 if edge.edge.is_execution else .7))
            start, end = edge.source.scenePos(), edge.target.scenePos()
            segments = ((start, end),)
            if edge.group_variables:
                outgoing, incoming = edge.group_variables
                segments = ((start, outgoing.anchor()), (incoming.anchor(), end))
            for a, b in segments:
                p.drawLine(transform.map(a), transform.map(b))
        active = []
        for item in scene.node_items.values():
            rect = transform.mapRect(item.sceneBoundingRect())
            marker = QRectF(0, 0, max(4, rect.width()), max(4, rect.height()))
            marker.moveCenter(rect.center())
            if self.progress is None and item.state == "idle":
                color = QColor(item.spec.color)
            else:
                color = QColor(STATE_LABELS[item.state][0])
            if item.state == "running":
                active.append((marker, color, item.mesh_preview_color))
            else:
                p.fillRect(marker, color)
                if item.mesh_preview_color:
                    active.append((marker, None, item.mesh_preview_color))
        for marker, color, _ in active:
            if color is not None:
                halo = QColor(color)
                halo.setAlpha(120)
                p.fillRect(marker.adjusted(-2, -2, 2, 2), halo)
                p.fillRect(marker, color)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for marker, _, preview_color in active:
            if preview_color:
                frame = marker.adjusted(-3, -3, 3, 3)
                p.setPen(QPen(QColor("#14171c"), 3.4))
                p.drawRoundedRect(frame, 2.5, 2.5)
                dash = QPen(QColor(preview_color), 1.6, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap)
                dash.setDashPattern([2, 1.6])
                p.setPen(dash)
                p.drawRoundedRect(frame, 2.5, 2.5)

    def mousePressEvent(self, event):
        area = self.map_rect()
        if area.adjusted(-6, -6, 6, 6).contains(event.position()):
            inverse, _ = self.map_transform(area).inverted()
            self.view.preview_pan.stop()
            self.view.centerOn(inverse.map(event.position()))
        self.update()


class GraphView(QGraphicsView):
    add_requested = Signal(str, QPointF, str)
    mount_skill_requested = Signal(str, str)
    menu_requested = Signal(QPointF)
    save_template_requested = Signal()
    delete_requested = Signal()
    duplicate_requested = Signal()
    group_requested = Signal(str)
    cache_requested = Signal(str, str)
    cap_bypass_requested = Signal(str, bool)
    assistant_requested = Signal(str)
    mesh_reference_requested = Signal(str)

    def __init__(self, scene, *, assistant_enabled=True):
        super().__init__(scene)
        self.assistant_enabled = assistant_enabled
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setAcceptDrops(True)
        self.setBackgroundBrush(QColor("#1e2125"))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pan = None
        self.zoom_drag = None
        self.zoom_origin = None
        self.zoom_scene_anchor = None
        self.suppress_zoom_menu = False
        self.reference_toggle = False
        self.space = False
        self.cutting = False
        self.cut_position = None
        self.cut_changed = False
        self.skill_drop_target = None
        self.viewport().setMouseTracking(True)
        self.minimap = MiniMap(self)
        self.preview_pan = QVariantAnimation(self)
        self.preview_pan.setDuration(360)
        self.preview_pan.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.preview_pan.valueChanged.connect(self.center_on_preview)
        scene.changed.connect(lambda *_: self.minimap.update())

    def follow_mesh_preview(self, nodes, preferred=None):
        if self.scene().network_view_mode == "modules":
            return
        items = self.scene().node_items
        targets = [items[nid] for nid in nodes if nid in items]
        if not targets:
            self.preview_pan.stop()
            return
        area = targets[0].sceneBoundingRect()
        for item in targets[1:]:
            area = area.united(item.sceneBoundingRect())
        viewport = self.viewport().rect()
        projected = self.viewportTransform().mapRect(area)
        if projected.width() > viewport.width() - 64 or projected.height() > viewport.height() - 64:
            area = items.get(preferred, targets[0]).sceneBoundingRect()
        target = area.center()
        self.preview_pan.stop()
        if (self.mapFromScene(target) - viewport.center()).manhattanLength() <= 3:
            return
        # At Fit All zoom, allow enough scroll range to reach nodes near the ends of the graph.
        extent = self.mapToScene(viewport.adjusted(-4, -4, 4, 4)).boundingRect()
        extent.moveCenter(target)
        scene = self.scene()
        if not scene.sceneRect().contains(extent):
            scene.setSceneRect(scene.sceneRect().united(extent))
        with QSignalBlocker(self.preview_pan):
            self.preview_pan.setStartValue(self.mapToScene(viewport.center()))
            self.preview_pan.setEndValue(target)
        self.preview_pan.start()

    def center_on_preview(self, point):
        self.centerOn(point)
        self.minimap.update()

    def drawBackground(self, p, rect):
        p.fillRect(rect, QColor("#1e2125"))
        spacing = 25 if self.transform().m11() > .45 else 100
        left, top = math.floor(rect.left()/spacing)*spacing, math.floor(rect.top()/spacing)*spacing
        p.setPen(QPen(QColor("#353940"), 1 / self.transform().m11()))
        points = [QPointF(x, y) for x in range(int(left), int(rect.right())+spacing, spacing) for y in range(int(top), int(rect.bottom())+spacing, spacing)]
        if points:
            p.drawPoints(points)

    def connection_previews(self):
        if self.scene().network_view_mode == "modules":
            return []
        bounds = QRectF(self.viewport().rect())
        minimap = QRectF(self.minimap.geometry().translated(-self.viewport().pos()))
        endpoints = hidden_endpoints(self.scene(), self.viewportTransform(), bounds)
        return place_cards(endpoints, bounds, minimap if self.minimap.isVisible() else QRectF())

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        cards = self.connection_previews()
        bounds = QRectF(self.viewport().rect())
        labels = self.network_labels(bounds)
        indicators = [item for item in self.scene().node_items.values()
                      if item.isVisible() and item.network_presentation != "compact"
                      and (item.state == "running" or item.mesh_preview_color)]
        if cards or indicators or labels:
            painter.save()
            painter.resetTransform()
            if indicators:
                self.paint_node_indicators(painter, indicators)
            if labels:
                reserved = [card.bounds for card in cards]
                if self.minimap.isVisible():
                    reserved.append(QRectF(self.minimap.geometry().translated(-self.viewport().pos())))
                paint_labels(painter, labels, bounds, reserved)
            if cards:
                paint_previews(painter, self.scene(), cards)
            painter.restore()

    def network_labels(self, bounds):
        scene = self.scene()
        transform = self.viewportTransform()
        zoom = self.transform().m11()
        labels = []
        if scene.network_view_mode == "modules":
            if title_needs_label(zoom, MODULE_TITLE_SIZE):
                for card in scene.module_cards.values():
                    anchor = transform.map(card.scenePos() + QPointF(card.WIDTH / 2, 25))
                    if bounds.contains(anchor):
                        labels.append(NetworkLabel(anchor, ((card.title, MIN_TITLE_SIZE),),
                                                   card.color.lighter(160), 2))
            return labels

        for item in scene.node_items.values():
            if not item.isVisible() or item.is_null:
                continue
            scale = zoom * item.scale()
            small_title = title_needs_label(scale, NODE_TITLE_SIZE)
            selected = item.isSelected()
            if item.network_api_models:
                top = item.cap_rect.top() if item.cap_rect is not None else 0
                anchor = transform.map(item.mapToScene(QPointF(item.W / 2, top)))
                if bounds.contains(anchor):
                    size = max(18, min(32, round(21 * scale)))
                    rows = ((item.node.name, MIN_TITLE_SIZE),) if small_title else ()
                    rows += tuple((model, size) for model in item.network_api_models)
                    color = QColor("#ffd199") if selected else QColor(item.spec.color).lighter(148)
                    labels.append(NetworkLabel(anchor, rows, color, 0 if selected else 1, above=True))
                    continue
            if small_title:
                y = item.compact_height / 2 if item.network_presentation == "compact" else 18
                anchor = transform.map(item.mapToScene(QPointF(item.W / 2, y)))
                if bounds.contains(anchor):
                    priority = 2 if selected else 3 if item.network_presentation == "focus" else 5
                    color = item.spec.color if item.node.kind == "task_supervisor" else "#e4e8ed"
                    labels.append(NetworkLabel(anchor, ((item.node.name, MIN_TITLE_SIZE),),
                                               QColor("#ffd199" if selected else color), priority))

        if title_needs_label(zoom, SCOPE_TITLE_SIZE):
            for frame in (*scene.group_items.values(), *scene.loop_frames.values()):
                head = transform.mapRect(frame.rect)
                anchor = QPointF(head.left() + min(80, head.width() / 2), head.top() + 12)
                if frame.isVisible() and bounds.contains(anchor):
                    labels.append(NetworkLabel(anchor, ((frame.title, MIN_TITLE_SIZE),), frame.color.lighter(155), 4))
        return labels

    def paint_node_indicators(self, painter, items):
        bounds = QRectF(self.viewport().rect())
        transform = self.viewportTransform()
        scale = max(.9, min(1.5, min(bounds.width(), bounds.height()) / 620))
        pulse = (1 + math.sin(monotonic() * math.tau / 1.8)) / 2
        radius = (13 + 8 * pulse) * scale
        painter.setBrush(Qt.BrushStyle.NoBrush)
        frames = []
        for item in items:
            body = transform.mapRect(item.mapRectToScene(QRectF(0, 0, item.W, item.H)))
            outer = body.adjusted(-radius, -radius, radius, radius)
            if not bounds.intersects(outer):
                continue
            if item.state == "running":
                path = transform.map(item.mapToScene(item.status_outline()))
                self.paint_running_glow(painter, path, outer, radius, pulse)
            if item.mesh_preview_color:
                frames.append((body, item.mesh_preview_color))
        inset = 8 * scale
        for body, color in frames:
            frame = body.adjusted(-inset, -inset, inset, inset)
            painter.setPen(QPen(QColor(16, 18, 22, 205), 5 * scale))
            painter.drawRoundedRect(frame, inset, inset)
            dash = QPen(QColor(color), 2.4 * scale, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap)
            dash.setDashPattern([3, 2.1])
            painter.setPen(dash)
            painter.drawRoundedRect(frame, inset, inset)

    @staticmethod
    def paint_running_glow(painter, path, outer, radius, pulse):
        clip = QPainterPath()
        clip.addRect(outer)
        clip.addPath(path)
        color = QColor(STATE_LABELS["running"][0])
        painter.save()
        painter.setClipPath(clip, Qt.ClipOperation.IntersectClip)
        for ring in range(6, 0, -1):
            color.setAlpha(round((24 + (6 - ring) * 19) * (.8 + .2 * pulse)))
            painter.setPen(QPen(color, 2 * radius * ring / 6,
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(path)
        painter.restore()

    def fit_nodes(self):
        self.preview_pan.stop()
        self.fitInView(self.scene().content_rect(), Qt.AspectRatioMode.KeepAspectRatio)
        if self.transform().m11() > 1.1:
            self.resetTransform()
            self.scale(1.1, 1.1)
            self.centerOn(self.scene().content_rect().center())
        self.minimap.update()

    def wheelEvent(self, event):
        if not event.angleDelta().y():
            event.ignore()
            return
        factor = 1.12 if event.angleDelta().y() > 0 else 1/1.12
        self.zoom_at(self.transform().m11() * factor, event.position())
        event.accept()

    def zoom_at(self, zoom, position, scene_anchor=None):
        self.preview_pan.stop()
        zoom = max(.18, min(2.2, zoom))
        anchor = self.mapToScene(position.toPoint()) if scene_anchor is None else scene_anchor
        previous = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        factor = zoom / self.transform().m11()
        self.scale(factor, factor)
        offset = anchor - self.mapToScene(position.toPoint())
        self.centerOn(self.mapToScene(self.viewport().rect().center()) + offset)
        self.setTransformationAnchor(previous)
        self.minimap.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.minimap.move(self.width()-self.minimap.width()-14, self.height()-self.minimap.height()-14)

    def mousePressEvent(self, event):
        self.preview_pan.stop()
        if self.zoom_drag is not None:
            event.accept()
            return
        self.suppress_zoom_menu = False
        if self.cutting:
            event.accept()
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            hit = next((item for item in self.items(event.position().toPoint())
                        if isinstance(item, GroupVariableItem) or (isinstance(item, Port) and item.reference is not None)), None)
            reference = hit.reference if isinstance(hit, Port) else hit
            if reference is not None and (reference.isSelected() or reference.owner.isSelected()):
                if isinstance(hit, Port) or not reference.isSelected():
                    reference.select_port(hit if isinstance(hit, Port) else None)
                reference.toggle_expanded()
                self.reference_toggle = True
                event.accept()
                return
        if self.pan is None and event.button() == Qt.MouseButton.RightButton and event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self.scene().cancel_connection()
            self.zoom_drag = self.zoom_origin = event.position()
            self.zoom_scene_anchor = self.mapToScene(event.position().toPoint())
            self.suppress_zoom_menu = True
            self.viewport().setCursor(Qt.CursorShape.SizeHorCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.MiddleButton or (self.space and event.button() == Qt.MouseButton.LeftButton):
            self.pan = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and not event.modifiers():
            card = next((card for card in self.connection_previews() if card.bounds.contains(event.position())), None)
            if card:
                node = card.endpoint.node
                self.scene().clearSelection()
                node.setSelected(True)
                self.centerOn(node)
                self.minimap.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.reference_toggle:
            event.accept()
            return
        if self.zoom_drag is not None:
            dx = event.position().x() - self.zoom_drag.x()
            self.zoom_drag = event.position()
            if dx:
                factor = math.exp(max(-20, min(20, dx * .006)))
                self.zoom_at(self.transform().m11() * factor, self.zoom_origin, self.zoom_scene_anchor)
            event.accept()
            return
        if self.cutting:
            point = self.mapToScene(event.position().toPoint())
            if self.cut_position is not None:
                self.cut_changed |= self.scene().cut_segment(self.cut_position, point)
            self.cut_position = point
            event.accept()
            return
        if self.pan is not None:
            delta = event.position()-self.pan
            self.pan = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value()-int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value()-int(delta.y()))
            self.minimap.update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.reference_toggle and event.button() == Qt.MouseButton.MiddleButton:
            self.reference_toggle = False
            event.accept()
            return
        if self.zoom_drag is not None:
            if event.button() == Qt.MouseButton.RightButton:
                self.finish_zoom()
            event.accept()
            return
        if self.cutting:
            event.accept()
            return
        if self.pan is not None:
            self.pan = None
            self.unsetCursor()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if isinstance(self.scene().focusItem(), QGraphicsProxyWidget):
            super().keyPressEvent(event)
        elif (self.scene().network_view_mode != "modules" and event.key() == Qt.Key.Key_Y
              and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            if not self.cutting and self.pan is None and self.zoom_drag is None and not event.isAutoRepeat():
                self.scene().finish_scope_drag()
                self.scene().cancel_connection()
                self.cutting = True
                position = self.viewport().mapFromGlobal(QCursor.pos())
                if self.viewport().rect().contains(position):
                    self.cut_position = self.mapToScene(position)
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
        elif event.key() == Qt.Key.Key_Space:
            self.space = True
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_requested.emit()
        elif event.key() in (Qt.Key.Key_F, Qt.Key.Key_Home) and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.fit_nodes()
        elif event.key() == Qt.Key.Key_Tab:
            self.menu_requested.emit(self.mapToScene(self.viewport().rect().center()))
        elif event.key() == Qt.Key.Key_D and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.duplicate_requested.emit()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Y and self.cutting:
            if not event.isAutoRepeat():
                self.finish_cut()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Space:
            self.space = False
        super().keyReleaseEvent(event)

    def finish_cut(self):
        self.cutting = False
        self.cut_position = None
        self.viewport().unsetCursor()
        if self.cut_changed:
            self.cut_changed = False
            self.scene().changed_graph.emit()

    def finish_zoom(self):
        self.zoom_drag = self.zoom_origin = self.zoom_scene_anchor = None
        self.viewport().unsetCursor()

    def focusOutEvent(self, event):
        self.reference_toggle = False
        if self.zoom_drag is not None:
            self.finish_zoom()
        if self.cutting:
            self.finish_cut()
        if scene := self.scene():
            scene.finish_scope_drag()
        super().focusOutEvent(event)

    def leaveEvent(self, event):
        self.cut_position = None
        super().leaveEvent(event)

    def contextMenuEvent(self, event):
        if self.zoom_drag is not None or (self.suppress_zoom_menu and event.reason() == QContextMenuEvent.Reason.Mouse):
            event.accept()
            return
        if self.cutting:
            event.accept()
            return
        item = self.itemAt(event.pos())
        if self.scene().network_view_mode == "modules":
            menu = QMenu(self)
            if item is None:
                menu.addAction("将当前产线保存为模板…", self.save_template_requested.emit)
            menu.addAction("适应功能模块  F", self.fit_nodes)
            menu.exec(event.globalPos())
            return
        if isinstance(item, QGraphicsProxyWidget):
            super().contextMenuEvent(event)
            return
        menu = QMenu(self)
        menu.addAction("添加节点…  Tab", lambda: self.menu_requested.emit(self.mapToScene(event.pos())))
        group = item
        node = group
        while node is not None and not isinstance(node, NodeItem):
            node = node.parentItem()
        if node is not None:
            if self.assistant_enabled:
                menu.addAction("问个人助手", lambda: self.assistant_requested.emit(node.node.id))
            if node.node.ai_cap:
                bypass = menu.addAction("Bypass · 旁路 AI 输入分析")
                bypass.setCheckable(True)
                bypass.setChecked(not node.node.ai_cap["enabled"])
                bypass.triggered.connect(lambda checked: self.cap_bypass_requested.emit(node.node.id, checked))
            if node.node.kind == "mesh_preview":
                reference = menu.addAction("Reference", lambda: self.mesh_reference_requested.emit(node.node.id))
                reference.setCheckable(True)
                reference.setChecked(node.mesh_reference)
            cache = menu.addMenu("节点缓存")
            for label, direction in (("删除该节点缓存", "node"), ("删除全部上游缓存…", "upstream"),
                                     ("删除全部下游缓存…", "downstream")):
                cache.addAction(label, lambda checked=False, mode=direction: self.cache_requested.emit(node.node.id, mode))
        if isinstance(group, EdgeItem) and not group.edge.is_execution:
            edge, position = group.edge, self.mapToScene(event.pos())
            menu.addAction("插入 Null 转接点", lambda: self.scene().insert_null(edge, position))
        if group is None or (isinstance(group, ScopeFrame) and not isinstance(group, GroupItem)):
            position = self.mapToScene(event.pos())
            group = next((frame for frame in reversed(self.scene().group_items.values())
                          if frame.rect.contains(position)), None)
        if isinstance(group, GroupItem):
            menu.addAction("编辑节点组…", lambda: self.group_requested.emit(group.group_id))
            menu.addAction("选择组内节点", lambda: self.scene().select_group_members(group.group_id))
        if item is None and group is None:
            menu.addAction("将当前产线保存为模板…", self.save_template_requested.emit)
        if any(isinstance(item, NodeItem) for item in self.scene().selectedItems()):
            menu.addAction("将选择设为节点组…  Ctrl+G", lambda: self.group_requested.emit(""))
        if self.scene().selectedItems():
            menu.addSeparator()
            menu.addAction("复制节点  Ctrl+D", self.duplicate_requested.emit)
            menu.addAction("删除选中项  Delete", self.delete_requested.emit)
        menu.addSeparator()
        menu.addAction("适应所有节点  F", self.fit_nodes)
        menu.exec(event.globalPos())

    def dragEnterEvent(self, event):
        if self.scene().network_view_mode != "modules" and event.mimeData().hasFormat(NODE_MIME_TYPE):
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if self.scene().network_view_mode != "modules" and event.mimeData().hasFormat(NODE_MIME_TYPE):
            kind = bytes(event.mimeData().data(NODE_MIME_TYPE)).decode()
            pos = self.mapToScene(event.position().toPoint())
            self.highlight_skill_drop(self.skill_target_at(kind, pos))
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.highlight_skill_drop(None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self.highlight_skill_drop(None)
        if self.scene().network_view_mode == "modules":
            event.ignore()
            return
        kind = bytes(event.mimeData().data(NODE_MIME_TYPE)).decode()
        if kind in SPECS or kind.startswith(("variable:", SKILL_DRAG_PREFIX)):
            pos = self.mapToScene(event.position().toPoint())
            if target := self.skill_target_at(kind, pos):
                self.mount_skill_requested.emit(target.node.id, kind.removeprefix(SKILL_DRAG_PREFIX))
            else:
                owner = self.scene().view_owner_at(kind, pos)
                self.add_requested.emit(kind, pos, owner.node.id if owner else "")
            event.acceptProposedAction()

    def skill_target_at(self, kind, pos):
        if kind.startswith(SKILL_DRAG_PREFIX) and (item := self.scene().node_at(pos)) and item.node.kind in SKILL_NODES:
            return item
        return None

    def highlight_skill_drop(self, item):
        target_id = item.node.id if item else None
        if self.skill_drop_target == target_id:
            return
        if previous := self.scene().node_items.get(self.skill_drop_target):
            previous.skill_drop_highlight = False
            previous.update()
        self.skill_drop_target = target_id
        if item:
            item.skill_drop_highlight = True
            item.update()

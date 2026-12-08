"""Read-only projection of explicit groups and their boundary connections."""

from collections import defaultdict

from PySide6.QtCore import QPointF, QRectF, QSizeF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsObject, QGraphicsPathItem, QStyleOptionGraphicsItem

from .network_labels import MODULE_TITLE_SIZE, label_font, title_needs_label
from .network_layout import Block, COLUMN_SPACING, compose


class ModuleCard(QGraphicsObject):
    WIDTH = 272
    PORT_TOP = 58
    PORT_SPACING = 11

    def __init__(self, title, color, members, position, inputs, outputs):
        super().__init__()
        self.title, self.color, self.members = title, QColor(color), members
        self.port_colors = (inputs, outputs)
        self.height = self.measure(inputs, outputs)
        self.setPos(position)
        self.setZValue(2)
        self.setToolTip(title + ("\n双击查看模块内的节点" if len(members) > 1 else "\n双击查看节点"))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @classmethod
    def measure(cls, inputs, outputs):
        return max(83, cls.PORT_TOP + cls.PORT_SPACING * max(len(inputs), len(outputs)) + 10)

    def boundingRect(self):
        return QRectF(-5, -4, self.WIDTH + 10, self.height + 8)

    def anchor(self, output, index):
        return self.pos() + QPointF(self.WIDTH if output else 0, self.PORT_TOP + index * self.PORT_SPACING)

    def mousePressEvent(self, event):
        event.accept()

    def mouseDoubleClickEvent(self, event):
        event.accept()
        self.scene().module_opened.emit(self.members)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0, 0, self.WIDTH, self.height)
        painter.setBrush(QColor("#292e35"))
        border = QColor(self.color)
        border.setAlpha(185)
        painter.setPen(QPen(border, 1.5))
        painter.drawRoundedRect(rect, 8, 8)
        scale = QStyleOptionGraphicsItem.levelOfDetailFromTransform(painter.worldTransform())
        if not title_needs_label(scale, MODULE_TITLE_SIZE):
            painter.setPen(QColor("#eff0f2"))
            painter.setFont(label_font(MODULE_TITLE_SIZE))
            title = QFontMetricsF(painter.font()).elidedText(self.title, Qt.TextElideMode.ElideRight, self.WIDTH - 34)
            painter.drawText(QRectF(17, 9, self.WIDTH - 34, 31), Qt.AlignmentFlag.AlignVCenter, title)
        painter.setPen(QPen(QColor("#424a54"), 1))
        painter.drawLine(QPointF(16, 44), QPointF(self.WIDTH - 16, 44))
        for output, colors in enumerate(self.port_colors):
            for index, color in enumerate(colors):
                painter.setPen(QPen(QColor("#1e2125"), 1))
                painter.setBrush(QColor(color))
                center = self.anchor(output, index) - self.pos()
                painter.drawEllipse(center, 3.5, 3.5)


class ModuleLink(QGraphicsPathItem):
    def __init__(self, original, path, source, target, color):
        super().__init__(path)
        self.original = original
        self.color = color
        self.setZValue(1 if original.edge.is_execution else 0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        kind = "执行" if original.edge.is_execution else original.source.datatype
        self.setToolTip(f"{source.title} → {target.title} · {kind}")
        self.refresh()

    def refresh(self):
        color = QColor(self.color)
        execution = self.original.edge.is_execution
        color.setAlpha(220 if execution else 170)
        style = Qt.PenStyle.SolidLine if self.original.active else Qt.PenStyle.DashLine
        pen = QPen(color, 1.55 if execution else .85, style, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        pen.setCosmetic(True)
        self.setPen(pen)


def external_path(source, target, boxes, index):
    # All cards share a column width. The vertical segments stay in column
    # gaps, and the horizontal segment is placed in a lane clear of cards.
    inset = 9 + index % 7 * 2
    start_x, target_x = source.x() + inset, target.x() - inset
    assert 2 * inset < COLUMN_SPACING
    margin = 5 + index % 7 * 2
    left, right = sorted((start_x, target_x))
    obstacles = [box for box in boxes if box.left() < right and box.right() > left]
    middle = (source.y() + target.y()) / 2
    candidates = [middle, source.y(), target.y()]
    candidates.extend(y for box in obstacles for y in (box.top() - margin, box.bottom() + margin))
    y = min((value for value in candidates if not any(
        box.top() - 3 < value < box.bottom() + 3 for box in obstacles)),
        key=lambda value: abs(value - middle))
    path = QPainterPath(source)
    for point in (QPointF(start_x, source.y()), QPointF(start_x, y), QPointF(target_x, y),
                  QPointF(target_x, target.y()), target):
        path.lineTo(point)
    return path


def build_overview(scene, colors):
    grouped = {nid: ("group", key) for key, group in scene.graph.groups.items() for nid in group["members"]}
    owners = {nid: grouped.get(nid, ("node", nid)) for nid in scene.node_items}
    members = defaultdict(list)
    for nid, key in owners.items():
        members[key].append(nid)

    links = [(item, owners[item.edge.source], owners[item.edge.target]) for item in scene.edge_items
             if owners[item.edge.source] != owners[item.edge.target]]
    port_rows = defaultdict(list)
    anchors = {key: QPointF(min(scene.node_items[nid].x() for nid in nodes),
                            sum(scene.node_items[nid].y() for nid in nodes) / len(nodes) * .32)
               for key, nodes in members.items()}
    for item, source, target in links:
        port_rows[(source, True)].append((item, target))
        port_rows[(target, False)].append((item, source))
    slots = {}
    blocks = []
    for key, anchor in anchors.items():
        for output in (False, True):
            rows = port_rows[(key, output)]
            rows.sort(key=lambda pair: (not pair[0].edge.is_execution, anchors[pair[1]].y(), pair[0].source.datatype))
            slots.update({(item, output): index for index, (item, _) in enumerate(rows)})
        size = QSizeF(ModuleCard.WIDTH, ModuleCard.measure(port_rows[(key, False)], port_rows[(key, True)]))
        blocks.append(Block(anchor, size, {key: QPointF()}))
    if not blocks:
        return {}, []
    positions = compose(blocks, {(source, target) for _, source, target in links}).positions
    cards = {}
    for key, nodes in members.items():
        if key[0] == "group":
            group = scene.graph.groups[key[1]]
            title, color = group["title"], group["color"]
        else:
            node = scene.node_items[nodes[0]]
            title, color = node.node.name, node.spec.color
        inputs, outputs = ([colors[item.source.datatype] for item, _ in port_rows[(key, output)]]
                           for output in (False, True))
        cards[key] = ModuleCard(title, color, nodes, positions[key], inputs, outputs)
    boxes = [QRectF(card.pos(), QSizeF(card.WIDTH, card.height)) for card in cards.values()]
    connections = []
    for index, (item, source, target) in enumerate(links):
        a, b = cards[source], cards[target]
        path = external_path(a.anchor(True, slots[(item, True)]), b.anchor(False, slots[(item, False)]), boxes, index)
        connections.append(ModuleLink(item, path, a, b, colors[item.source.datatype]))
    return cards, connections

"""Screen-space labels for the node canvas."""

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPen


NODE_TITLE_SIZE = 15
MODULE_TITLE_SIZE = 21
SCOPE_TITLE_SIZE = 18
MIN_TITLE_SIZE = 14


def label_font(size):
    font = QFont("Noto Sans CJK SC")
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold)
    return font


def title_needs_label(scale, size):
    return scale * size < MIN_TITLE_SIZE


@dataclass
class NetworkLabel:
    anchor: QPointF
    rows: tuple[tuple[str, int], ...]
    color: QColor
    priority: int
    above: bool = False


def layout_labels(labels, bounds, reserved=()):
    area = bounds.adjusted(6, 6, -6, -6)
    if area.width() <= 18:
        return
    occupied = list(reserved)
    for label in sorted(labels, key=lambda item: item.priority):
        rows = []
        width = 0
        for text, size in label.rows:
            font = label_font(size)
            metrics = QFontMetricsF(font)
            text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, min(area.width() - 18, 360))
            width = max(width, metrics.horizontalAdvance(text))
            rows.append((text, font, metrics.height() + 2))
        width += 18
        height = sum(row[2] for row in rows) + 6
        x = max(area.left(), min(label.anchor.x() - width / 2, area.right() - width))
        y = label.anchor.y() - height - 5 if label.above else label.anchor.y() - height / 2
        positions = [(x, y)]
        if label.above:
            step = height + 4
            positions += [(x, y - step), (x, label.anchor.y() + 7), (x, y - 2 * step),
                          (x, label.anchor.y() + 7 + step), (x, y - 3 * step)]
            positions += [(x + offset, position) for offset in (-width / 2, width / 2)
                          for _, position in positions[:4]]
        for left, top in positions:
            rect = QRectF(max(area.left(), min(left, area.right() - width)),
                          max(area.top(), min(top, area.bottom() - height)), width, height)
            clearance = rect.adjusted(-3, -2, 3, 2)
            if area.contains(rect) and not any(clearance.intersects(other) for other in occupied):
                occupied.append(rect)
                yield label, rect, rows
                break


def paint_labels(painter, labels, bounds, reserved=()):
    painter.setRenderHint(painter.RenderHint.Antialiasing)
    for label, rect, rows in layout_labels(labels, bounds, reserved):
        border = QColor(label.color)
        border.setAlpha(155)
        painter.setPen(QPen(border, 1))
        if label.above:
            edge = rect.bottom() if rect.center().y() < label.anchor.y() else rect.top()
            x = max(rect.left() + 6, min(label.anchor.x(), rect.right() - 6))
            painter.drawLine(label.anchor, QPointF(x, edge))
        painter.setBrush(QColor("#252c35"))
        painter.drawRoundedRect(rect, 5, 5)
        y = rect.top() + 3
        for text, font, height in rows:
            painter.setFont(font)
            painter.setPen(label.color)
            painter.drawText(QRectF(rect.left() + 8, y, rect.width() - 16, height),
                             Qt.AlignmentFlag.AlignCenter, text)
            y += height

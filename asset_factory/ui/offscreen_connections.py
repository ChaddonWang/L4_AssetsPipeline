"""Viewport previews for connections whose endpoints are outside the canvas."""
from dataclasses import dataclass, field

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen


@dataclass
class EndpointPreview:
    node: object
    side: str
    exit: QPointF
    color: QColor
    ports: list = field(default_factory=list)
    scopes: list = field(default_factory=list)


@dataclass
class PreviewCard:
    endpoint: EndpointPreview
    bounds: QRectF
    image_height: int


def viewport_exit(polylines, bounds, source):
    """Find the first boundary crossing along the wire from its hidden end."""
    sides = {
        "left": QLineF(bounds.topLeft(), bounds.bottomLeft()),
        "right": QLineF(bounds.topRight(), bounds.bottomRight()),
        "top": QLineF(bounds.topLeft(), bounds.topRight()),
        "bottom": QLineF(bounds.bottomLeft(), bounds.bottomRight()),
    }
    for polyline in polylines if source else reversed(polylines):
        points = list(polyline) if source else list(reversed(polyline))
        for start, end in zip(points, points[1:]):
            if (bounds.contains(start) and bounds.contains(end)
                    or max(start.x(), end.x()) < bounds.left() or min(start.x(), end.x()) > bounds.right()
                    or max(start.y(), end.y()) < bounds.top() or min(start.y(), end.y()) > bounds.bottom()):
                continue
            segment = QLineF(start, end)
            hits = []
            for side, border in sides.items():
                intersection, point = segment.intersects(border)
                if intersection == QLineF.IntersectionType.BoundedIntersection:
                    hits.append((QLineF(start, point).length(), side, point))
            if hits:
                _, side, point = min(hits, key=lambda hit: hit[0])
                return side, point
    return None


def scope_labels(scene, node):
    members = {node.node.id}
    if node.view_owner is not None:
        members.add(node.view_owner.node.id)
    groups = [(f"组 · {frame.title}", frame.color) for frame in scene.group_items.values()
              if members.intersection(frame.members)]
    loops = [(frame.title, frame.color) for frame in sorted(scene.loop_frames.values(),
                                                            key=lambda frame: -len(frame.members))
             if members.intersection(frame.members)]
    return [*groups, *loops]


def hidden_endpoints(scene, transform, bounds):
    endpoints = {}
    for wire in scene.edge_items:
        if not wire.active or not wire.link_highlight:
            continue
        hidden = [(port, source) for port, source in ((wire.source, True), (wire.target, False))
                  if not bounds.contains(transform.map(port.scenePos()))]
        if not hidden:
            continue
        if wire.group_variables:
            outgoing, incoming = wire.group_variables
            link = scene.reference_links.get((outgoing.key, incoming.key, wire.edge.target, wire.edge.input))
            if link is None or not link.isVisible():
                continue
            polylines = link.path().toSubpathPolygons(transform)
            if incoming.expanded:
                polylines.extend(wire.path().toSubpathPolygons(transform)[-1:])
        else:
            polylines = wire.path().toSubpathPolygons(transform)
        for port, source in hidden:
            crossing = viewport_exit(polylines, bounds, source)
            if crossing is None:
                continue
            nid = port.node.node.id
            if nid not in endpoints:
                side, point = crossing
                endpoints[nid] = EndpointPreview(port.node, side, point, wire.pen().color(),
                                                 scopes=scope_labels(scene, port.node))
            if port not in endpoints[nid].ports:
                endpoints[nid].ports.append(port)
    return list(endpoints.values())


def place_cards(endpoints, bounds, minimap):
    occupied = [minimap.adjusted(-8, -8, 8, 8)] if not minimap.isEmpty() else []
    area = bounds.adjusted(13, 13, -13, -13)
    width = min(276, area.width())
    if width < 120:
        return []
    cards = []
    for endpoint in endpoints:
        side = endpoint.side
        vertical = side in ("left", "right")
        for inset, image_height in ((0, 164), (0, 116), (0, 82), (1, 82)):
            height = 38 + image_height + 17 * len(endpoint.scopes)
            if height > area.height():
                continue
            if vertical:
                start, end = area.top(), area.bottom() - height
                desired = endpoint.exit.y() - height / 2
                options = [y for rect in occupied for y in (rect.top() - height - 7, rect.bottom() + 7)]
                offset = inset * (width + 12)
                x = area.left() + offset if side == "left" else area.right() - width - offset
                positions = (QRectF(x, min(end, max(start, y)), width, height) for y in [desired, *options, start, end])
            else:
                start, end = area.left(), area.right() - width
                desired = endpoint.exit.x() - width / 2
                options = [x for rect in occupied for x in (rect.left() - width - 7, rect.right() + 7)]
                offset = inset * (height + 12)
                y = area.top() + offset if side == "top" else area.bottom() - height - offset
                positions = (QRectF(min(end, max(start, x)), y, width, height) for x in [desired, *options, start, end])
            candidates = [rect for rect in positions if area.contains(rect) and
                          not any(rect.intersects(other) for other in occupied)]
            if candidates:
                rect = min(candidates, key=lambda rect: abs((rect.top() if vertical else rect.left()) - desired))
                cards.append(PreviewCard(endpoint, rect, image_height))
                occupied.append(rect.adjusted(-4, -4, 4, 4))
                break
    return cards


def paint_previews(painter, scene, cards):
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for card in cards:
        rect, endpoint = card.bounds, card.endpoint
        point, color = endpoint.exit, endpoint.color
        if endpoint.side in ("left", "right"):
            x = rect.left() if endpoint.side == "left" else rect.right()
            anchor = QPointF(x, min(rect.bottom() - 8, max(rect.top() + 8, point.y())))
        else:
            y = rect.top() if endpoint.side == "top" else rect.bottom()
            anchor = QPointF(min(rect.right() - 8, max(rect.left() + 8, point.x())), y)
        painter.setPen(QPen(color, 1.5))
        painter.drawLine(point, anchor)
        painter.setBrush(color)
        painter.drawEllipse(point, 3, 3)
    for card in cards:
        paint_card(painter, scene, card)


def paint_card(painter, scene, card):
    rect, endpoint = card.bounds, card.endpoint
    painter.setPen(QPen(endpoint.color, 1.3))
    painter.setBrush(QColor("#22262d"))
    painter.drawRoundedRect(rect, 7, 7)
    painter.setFont(QFont("Noto Sans CJK SC", 9, QFont.Weight.DemiBold))
    painter.setPen(QColor("#e4e9ef"))
    draw_label(painter, rect.adjusted(10, 5, -10, 0), endpoint.node.node.name, 19)

    image = QRectF(rect.left() + 8, rect.top() + 28, rect.width() - 16, card.image_height)
    source = endpoint.node.sceneBoundingRect().adjusted(-4, -4, 4, 4)
    scale = min(image.width() / source.width(), image.height() / source.height())
    target = QRectF(0, 0, source.width() * scale, source.height() * scale)
    target.moveCenter(image.center())
    painter.fillRect(image, QColor("#191d23"))
    painter.save()
    painter.setClipRect(image)
    scene.render(painter, target, source)
    paint_port_labels(painter, endpoint.ports, image, target.topLeft(), source.topLeft(), scale)
    painter.restore()

    painter.setFont(QFont("Noto Sans CJK SC", 8))
    label = QRectF(rect.left() + 10, image.bottom() + 3, rect.width() - 20, 17)
    for name, color in endpoint.scopes:
        painter.setPen(color.lighter(145))
        draw_label(painter, label, name, 17)
        label.translate(0, 17)


def paint_port_labels(painter, ports, image, target_origin, source_origin, scale):
    painter.setFont(QFont("Noto Sans CJK SC", 9, QFont.Weight.DemiBold))
    metrics = painter.fontMetrics()
    height = metrics.height() + 2
    mixed = any(port.output for port in ports) and any(not port.output for port in ports)
    for output in (False, True):
        points = [(port, target_origin + (port.scenePos() - source_origin) * scale)
                  for port in ports if port.output == output]
        points.sort(key=lambda item: item[1].y())
        if not points:
            continue
        left, right = image.left() + 3, image.right() - 3
        if mixed:
            if output:
                left = image.center().x() + 2
            else:
                right = image.center().x() - 2
        step = min(height + 2, (image.height() - height - 4) / max(1, len(points) - 1))
        next_y = image.top() + 2
        for index, (port, point) in enumerate(points):
            width = min(right - left, metrics.horizontalAdvance(port.label) + 16)
            x = max(left, min(right - width, point.x() - width - 6 if output else point.x() + 6))
            latest_y = image.bottom() - height - 2 - step * (len(points) - index - 1)
            y = min(latest_y, max(next_y, point.y() - height / 2))
            next_y = y + step
            rect = QRectF(x, y, width, height)
            color = port.brush().color()
            painter.setPen(QPen(color, 1))
            painter.drawLine(point, QPointF(rect.right() if output else rect.left(), rect.center().y()))
            painter.setBrush(color)
            painter.drawEllipse(point, 3.2, 3.2)
            painter.setBrush(QColor("#242932"))
            painter.drawRoundedRect(rect, 4, 4)
            painter.setPen(color.lighter(150))
            draw_label(painter, rect.adjusted(6, 0, -6, 0), port.label, height)


def draw_label(painter, rect, text, height):
    row = QRectF(rect.x(), rect.y(), rect.width(), height)
    text = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(row.width()))
    painter.drawText(row, Qt.AlignmentFlag.AlignVCenter, text)

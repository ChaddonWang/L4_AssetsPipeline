"""Arrange pipeline dependencies left to right while retaining the existing rows."""
from dataclasses import dataclass

import networkx as nx
from PySide6.QtCore import QPointF, QRectF, QSizeF


COLUMN_SPACING = 60
ROW_SPACING = 52


@dataclass
class Block:
    anchor: QPointF
    size: QSizeF
    positions: dict


def compose(blocks, connections, padding=(0, 0, 0, 0)):
    left, top, right, bottom = padding
    anchor = QPointF(min(block.anchor.x() for block in blocks), min(block.anchor.y() for block in blocks))
    owners = {nid: i for i, block in enumerate(blocks) for nid in block.positions}
    flow = nx.DiGraph()
    flow.add_nodes_from(range(len(blocks)))
    for source, target in connections:
        a, b = owners.get(source), owners.get(target)
        if a is not None and b is not None and a != b:
            flow.add_edge(a, b)

    # A group can contain both an upstream and a downstream node. Its box stays
    # intact even when contracting groups produces a cycle in the block graph.
    ordered = nx.condensation(flow)
    columns, right_edges = {}, {}
    for cid in nx.topological_sort(ordered):
        x = max((right_edges[p] + COLUMN_SPACING for p in ordered.predecessors(cid)), default=0)
        members = sorted(ordered.nodes[cid]["members"], key=lambda i: (blocks[i].anchor.x(), i))
        for i in members:
            columns[i] = x
            x += blocks[i].size.width() + COLUMN_SPACING
        right_edges[cid] = x - COLUMN_SPACING

    rects = []
    positions = {}
    for i in sorted(range(len(blocks)), key=lambda i: (blocks[i].anchor.y(), blocks[i].anchor.x(), i)):
        block = blocks[i]
        x, width = columns[i], block.size.width()
        above = (rect.bottom() + ROW_SPACING for rect in rects if x + width > rect.left() and x < rect.right())
        y = max(block.anchor.y() - anchor.y(), max(above, default=0))
        rects.append(QRectF(x, y, width, block.size.height()))
        positions.update((nid, point + QPointF(x + left, y + top)) for nid, point in block.positions.items())
    size = QSizeF(max(rect.right() for rect in rects) + left + right,
                  max(rect.bottom() for rect in rects) + top + bottom)
    return Block(anchor - QPointF(left, top), size, positions)


def arrange_nodes(scene):
    if not scene.node_items:
        return {}
    graph = scene.graph
    items = scene.node_items
    roots = {}
    for nid, item in items.items():
        while item.view_owner is not None:
            item = item.view_owner
        roots[nid] = item.node.id
    footprints = {}
    for nid, item in items.items():
        owner = roots[nid]
        footprints[owner] = footprints.get(owner, QRectF()).united(item.sceneBoundingRect())
    for ref in scene.group_variables.values():
        if ref.expanded:
            owner = roots[ref.owner.node.id]
            footprints[owner] = footprints[owner].united(ref.sceneBoundingRect())
    leaves = {nid: Block(rect.topLeft(), rect.size(), {nid: items[nid].pos() - rect.topLeft()})
              for nid, rect in footprints.items()}

    connections = {(roots[edge.source], roots[edge.target]) for edge in graph.edges
                   if edge.source in roots and edge.target in roots and not graph.is_feedback_edge(edge)}
    for nid in graph.nodes.keys() & roots.keys():
        try:
            connections.update((roots[src], roots[nid]) for src in graph.dependencies(nid) if src in roots)
        except ValueError:
            pass  # An unfinished reference should not prevent layout.
    terminals = {node.kind: node.id for node in graph.nodes.values() if node.kind in ("begin", "end")}
    begin, end = terminals["begin"], terminals["end"]
    connections.update((begin, nid) for nid in leaves if nid != begin)
    connections.update((nid, end) for nid in leaves if nid != end)

    scopes = [frozenset(roots[nid] for nid in members if nid in roots) for members in scene.loop_scopes.values()]
    scopes = sorted(dict.fromkeys(scopes), key=lambda members: -len(members))

    def with_scopes(members, remaining_scopes):
        unplaced = set(members)
        blocks = []
        for index, scope in enumerate(remaining_scopes):
            if len(scope) < 2 or not scope <= unplaced:
                continue
            contents = with_scopes(scope, remaining_scopes[index + 1:])
            blocks.append(compose(contents, connections, (40, 120, 40, 40)))
            unplaced.difference_update(scope)
        blocks.extend(block for nid, block in leaves.items() if nid in unplaced)
        return blocks

    ungrouped = set(leaves)
    blocks = []
    for group in graph.groups.values():
        members = ungrouped.intersection(group["members"])
        if members:
            blocks.append(compose(with_scopes(members, scopes), connections, (30, 48, 30, 30)))
            ungrouped.difference_update(members)
    blocks.extend(with_scopes(ungrouped, scopes))
    layout = compose(blocks, connections)
    return {items[nid]: position + layout.anchor for nid, position in layout.positions.items()}

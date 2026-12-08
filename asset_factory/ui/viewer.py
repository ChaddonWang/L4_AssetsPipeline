from pathlib import Path
import math
from time import monotonic
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QSize, QTimer, Signal
from PySide6.QtGui import QPainter, QColor, QPen, QFont, QIcon, QPolygonF, QPixmap
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QFrame, QPushButton, QSizePolicy, QTabWidget, QSlider,
)

from .nucleus_preview import NucleusPreview
from .file_outline import FileOutline
from .mesh_playback import FADE_ANGLE, MeshPlayback
from .mesh_features import FEATURE_LABELS, build_features
from .theme import icon


MESH_COLORS = ("#e8b979", "#83bbeb")
GRID_SEGMENTS = np.array([
    ends for i in range(-8, 9) for ends in (
        [[i*.35, -.72, -2.8], [i*.35, -.72, 2.8]],
        [[-2.8, -.72, i*.35], [2.8, -.72, i*.35]],
    )
])


def viewport_toggle(label, symbol, tooltip):
    button = QPushButton(label)
    button.setCheckable(True)
    button.setToolTip(tooltip)
    button.setFixedHeight(27)
    size = QSize(15, 15)
    states = QIcon()
    for mode, state, color in (
        (QIcon.Mode.Normal, QIcon.State.Off, "#adb8c4"),
        (QIcon.Mode.Normal, QIcon.State.On, "#e9ba88"),
        (QIcon.Mode.Disabled, QIcon.State.Off, "#666d76"),
    ):
        states.addPixmap(icon(symbol, color, size.width()).pixmap(size), mode, state)
    button.setIconSize(size)
    button.setIcon(states)
    return button


class MeshViewport(QWidget):
    error = Signal(str)
    camera_changed = Signal()
    MIN_ZOOM = .3
    MAX_ZOOM = 4.
    # At maximum zoom the camera stays in front of the normalized mesh and floor grid.
    PERSPECTIVE_DISTANCE = 18.

    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 170)
        self.vertices = self.faces = None
        self.yaw, self.pitch, self.zoom = -.62, .40, 1.0
        self.pan_offset = QPointF()
        self.last_pos = None
        self.drag_button = Qt.MouseButton.NoButton
        self.perspective = False
        self.wireframe = False
        self.name, self.demo, self.counts = "", True, (0, 0)
        self.volume_points = self.tetrahedra = self.face_colors = None
        self.tet_count = 0
        self.bounds = None
        self.comparison_frame = None
        self.comparison_size = None
        self.caption = ""
        self.caption_color = "#abb1ba"
        self.caption_font = QFont("Sans", 8)
        self.previous_geometry = None
        self.features = None
        self.feature_label = ""
        self.fade = 1.
        self.setToolTip("左键拖动：旋转\nAlt + 左键：反向水平旋转\nAlt + 中键拖动：平移\nAlt + 右键：右拉推进，左拉远离\n"
                        "滚轮：缩放 · 左键双击：重置视角\n几何预览采用统一材质，完整贴图保存在原始 GLB 中")

    def clear(self):
        self.vertices = self.faces = None
        self.name, self.demo, self.counts = "", False, (0, 0)
        self.volume_points = self.tetrahedra = self.face_colors = None
        self.tet_count = 0
        self.bounds = None
        self.features = None
        self.feature_label = ""
        self.update()

    def load(self, path, demo=False, volume_path=None, convex_parts=None):
        import trimesh
        try:
            from ..garment_seam_mesh import preview_geometry
            mesh = preview_geometry(path) if Path(path).suffix.lower() == ".glb" else None
            if mesh is None:
                mesh = trimesh.load(path, force="mesh", process=False)
            if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
                raise ValueError("文件中没有可预览的三角网格")
            self.volume_points = self.tetrahedra = self.face_colors = None
            self.tet_count = 0
            colors = None
            if convex_parts:
                parts, colors = [], []
                for index, part_path in enumerate(convex_parts):
                    part = trimesh.load(part_path, force="mesh", process=False)
                    parts.append(part)
                    color = [(index * 67 + 90) % 156 + 80, (index * 43 + 55) % 156 + 80, (index * 97 + 20) % 156 + 80]
                    colors.extend([color] * len(part.faces))
                mesh = trimesh.util.concatenate(parts)
            if volume_path:
                import meshio
                volume = meshio.read(volume_path)
                self.volume_points = volume.points
                self.tetrahedra = volume.get_cells_type("tetra")
                self.tet_count = len(self.tetrahedra)
            v = np.asarray(mesh.vertices)
            self.bounds = v.min(axis=0), v.max(axis=0)
            self.center = (self.bounds[0] + self.bounds[1]) / 2
            self.extent = max(float(np.max(np.ptp(v, axis=0))), 1e-6)
            self.set_geometry(v, np.asarray(mesh.faces), colors)
            self.name, self.demo = Path(path).name, demo
            self.update()
        except Exception as exc:
            self.error.emit(f"无法预览模型: {exc}")

    def set_geometry(self, vertices, faces, colors=None):
        self.counts = (len(vertices), len(faces))
        step = max(1, math.ceil(len(faces)/7000))
        self.faces = faces[::step]
        if step > 1 or len(vertices) > 3 * len(self.faces):
            used_vertices, remapped = np.unique(self.faces, return_inverse=True)
            self.faces = remapped.reshape(-1, 3)
            vertices = vertices[used_vertices]
        self.vertices = (vertices-self.center)/self.extent*2.7
        self.face_colors = np.asarray(colors)[::step] if colors is not None else None
        self.update()

    def set_tet_slice(self, value):
        if self.tetrahedra is None:
            return
        from ..geometry import boundary_faces
        points = self.volume_points
        centers = points[self.tetrahedra].mean(axis=1)[:, 2]
        limit = centers.min() + np.ptp(centers) * value / 100
        selected = self.tetrahedra[centers <= limit]
        self.set_geometry(points, boundary_faces(selected))

    def projection(self, vertices):
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        rotation = np.array([[cy, 0, -sy], [-sy*sp, cp, -cy*sp], [sy*cp, sp, cy*cp]])
        rotated = vertices @ rotation.T
        width, height = self.comparison_size() if self.comparison_size else (self.width(), self.height())
        scale = min(width/4.5, height/2.8)*self.zoom
        if self.perspective:
            distance = self.PERSPECTIVE_DISTANCE / self.zoom
            scale *= distance / np.maximum(distance + rotated[:, 2], .1)
        xy = np.column_stack((rotated[:, 0]*scale+self.width()*.51+self.pan_offset.x(),
                              -rotated[:, 1]*scale+self.height()*.51+self.pan_offset.y()))
        return xy, rotated

    def geometry_frame(self):
        return (self.vertices, self.faces, self.face_colors, getattr(self, "center", None),
                getattr(self, "extent", None), self.features, self.feature_label)

    def set_fade(self, progress):
        self.fade = progress
        if progress >= 1:
            self.previous_geometry = None
        self.update()

    def draw_scene(self, p, geometry):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#23262a"))
        grid, _ = self.projection(GRID_SEGMENTS.reshape(-1, 3))
        for i, (start, end) in enumerate(grid.reshape(-1, 2, 2)):
            p.setPen(QPen(QColor("#3e4348" if i in (16, 17) else "#30353a"), 1))
            p.drawLine(QPointF(*start), QPointF(*end))
        vertices, faces, colors, center, extent, features, feature_label = geometry
        if vertices is not None:
            if self.comparison_frame is not None:
                origin, span = self.comparison_frame
                vertices = vertices * (extent / span) + (center - origin) * (2.7 / span)
            xy, v = self.projection(vertices)
            triangles = v[faces]
            normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-9)
            light = .49 + .46*np.abs(normal @ np.array([-.35, .83, -.44]))
            depths = triangles[:, :, 2].mean(axis=1)
            points = [QPointF(x, y) for x, y in xy]
            wire = self.wireframe or feature_label == FEATURE_LABELS["tetmesh"]
            if wire:
                p.setPen(QPen(QColor("#d6b397"), .45))
                p.setBrush(QColor("#3e3934"))
            else:
                p.setPen(Qt.PenStyle.NoPen)
            for idx in np.argsort(depths)[::-1]:
                if not wire:
                    color = colors[idx] if colors is not None else (201, 137, 96)
                    p.setBrush(QColor(*[int(c*light[idx]) for c in color]))
                a, b, c = faces[idx]
                p.drawPolygon(QPolygonF([points[a], points[b], points[c]]))
            if features is not None:
                self.draw_features(p, features, center, extent)

    def draw_features(self, painter, features, center, extent):
        origin, span = self.comparison_frame if self.comparison_frame is not None else (center, extent)

        def project(coords):
            xy, rotated = self.projection((coords.reshape(-1, 3) - origin) / span * 2.7)
            return xy.reshape((*coords.shape[:-1], 2)), rotated[:, 2]

        for polygons, fill in ((features.faces, "#6872d4ce"), (features.issues, "#a2f47d75")):
            if len(polygons):
                xy, depth = project(polygons)
                painter.setPen(Qt.PenStyle.NoPen)
                color = QColor(fill)
                painter.setBrush(color)
                for i in np.argsort(depth.reshape(-1, 3).mean(axis=1))[::-1]:
                    painter.drawPolygon(QPolygonF([QPointF(*point) for point in xy[i]]))
        if len(features.lines):
            xy, _ = project(features.lines)
            painter.setPen(QPen(QColor("#96a0efe4"), 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            for start, end in xy:
                painter.drawLine(QPointF(*start), QPointF(*end))
        if len(features.points):
            xy, _ = project(features.points)
            painter.setPen(QPen(QColor("#e4d4fff7"), 1))
            painter.setBrush(QColor("#a67adcca"))
            for point in xy:
                painter.drawEllipse(QPointF(*point), 2.4, 2.4)

    def paintEvent(self, event):
        p = QPainter(self)
        self.draw_scene(p, self.geometry_frame())
        if self.previous_geometry is not None:
            ratio = self.devicePixelRatioF()
            previous = QPixmap(math.ceil(self.width()*ratio), math.ceil(self.height()*ratio))
            previous.setDevicePixelRatio(ratio)
            with QPainter(previous) as layer:
                self.draw_scene(layer, self.previous_geometry)
            p.setOpacity(1 - self.fade)
            p.drawPixmap(0, 0, previous)
            p.setOpacity(1)
        p.setPen(QColor(self.caption_color if self.caption else "#abb1ba"))
        p.setFont(QFont("Sans", 8))
        if self.caption:
            p.setFont(self.caption_font)
            label = p.fontMetrics().elidedText(self.caption, Qt.TextElideMode.ElideRight, max(0, self.width()-32))
            p.drawText(16, 22, label)
        else:
            p.drawText(16, 23, "ORBIT  /  GEOMETRY")
        if self.feature_label:
            p.setPen(QColor("#8edbd3"))
            font = QFont("Sans")
            font.setPixelSize(10)
            p.setFont(font)
            label = p.fontMetrics().elidedText(self.feature_label, Qt.TextElideMode.ElideRight, max(0, self.width()-32))
            p.drawText(16, 36, label)
        p.setFont(QFont("Sans", 8))
        if self.vertices is not None:
            if not self.caption:
                p.setPen(QColor("#9b8062" if self.demo else "#7da58e"))
                p.drawText(self.width()-195, 23, "PROCEDURAL SAMPLE" if self.demo else "GENERATED ASSET")
            p.setPen(QColor("#717b87"))
            counts = f"{self.counts[0]:,} vertices   /   {self.counts[1]:,} triangles" + (f"   /   {self.tet_count:,} tets" if self.tet_count else "") + ("  ·  预览已采样" if self.counts[1] > 7000 else "")
            p.drawText(16, self.height()-13, p.fontMetrics().elidedText(counts, Qt.TextElideMode.ElideRight,
                                                                       max(0, self.width()-38)))
        p.save()
        p.translate(self.width()-13, self.height()-10)
        p.scale(.25, .25)
        for end, color, label in [(QPointF(22, 4), "#bd7671", "X"), (QPointF(0, -25), "#83ae8a", "Y"), (QPointF(-18, 12), "#78a0c3", "Z")]:
            p.setPen(QPen(QColor(color), 1.5))
            p.drawLine(QPointF(), end)
            p.drawText(end+QPointF(3, 3), label)
        p.restore()

    def mousePressEvent(self, event):
        button = event.button()
        alt = event.modifiers() & Qt.KeyboardModifier.AltModifier
        if self.last_pos is None and (button == Qt.MouseButton.LeftButton or
                                     (alt and button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton))):
            self.last_pos = event.position()
            self.drag_button = button
            self.setCursor(Qt.CursorShape.SizeHorCursor if button == Qt.MouseButton.RightButton else Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.last_pos is None or not event.buttons() & self.drag_button:
            super().mouseMoveEvent(event)
            return
        delta = event.position()-self.last_pos
        self.last_pos = event.position()
        if self.drag_button == Qt.MouseButton.RightButton:
            self.zoom_by(math.exp(max(-6., min(6., delta.x()*.01))))
        else:
            if self.drag_button == Qt.MouseButton.MiddleButton:
                self.pan_offset += delta
            else:
                horizontal = -delta.x() if event.modifiers() & Qt.KeyboardModifier.AltModifier else delta.x()
                self.yaw += horizontal*.008
                self.pitch = max(-1.4, min(1.4, self.pitch+delta.y()*.008))
            self.camera_changed.emit()
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == self.drag_button:
            self.last_pos = None
            self.drag_button = Qt.MouseButton.NoButton
            self.unsetCursor()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def zoom_by(self, factor):
        self.zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self.zoom * factor))
        self.camera_changed.emit()
        self.update()

    def wheelEvent(self, event):
        if delta := event.angleDelta().y():
            self.zoom_by(1.1 if delta > 0 else 1/1.1)
            event.accept()
        else:
            super().wheelEvent(event)

    def reset_camera(self):
        self.yaw, self.pitch, self.zoom = -.62, .40, 1.
        self.pan_offset = QPointF()
        self.camera_changed.emit()
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_camera()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)


class ImageViewport(QWidget):
    def __init__(self):
        super().__init__()
        self.pix = QPixmap()
        self.setMinimumHeight(150)

    def load(self, path):
        self.pix = QPixmap(path)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#212429"))
        if not self.pix.isNull():
            pix = self.pix.scaled(self.width()-24, self.height()-16, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap((self.width()-pix.width())//2, (self.height()-pix.height())//2, pix)
        else:
            p.setPen(QColor("#6d7581"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "执行图片生成节点后在此查看结果")


class PreviewPanel(QWidget):
    message = Signal(str)
    pin_mesh_requested = Signal(bool)
    mesh_presented = Signal(object)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.tabs = QTabWidget()
        mesh_page = QWidget()
        ml = QVBoxLayout(mesh_page)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(12, 5, 11, 5)
        row.setSpacing(10)
        self.filename = QLabel()
        self.filename.setObjectName("info")
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.filename, 1)
        toolbar = QFrame()
        toolbar.setObjectName("viewportToolbar")
        controls = QHBoxLayout(toolbar)
        controls.setContentsMargins(4, 3, 4, 3)
        controls.setSpacing(4)
        self.pin_mesh = viewport_toggle("固定", "pin", "固定当前 3D Preview 节点")
        self.pin_mesh.clicked.connect(self.pin_mesh_requested)
        self.wireframe_button = viewport_toggle("线框", "wireframe", "显示网格线框")
        self.perspective_button = viewport_toggle("透视", "perspective", "在透视投影和正交投影之间切换")
        for button in (self.pin_mesh, self.wireframe_button, self.perspective_button):
            controls.addWidget(button)
        row.addWidget(toolbar)
        self.slice_label = QLabel("四面体剖切")
        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.setRange(1, 100)
        self.slice_slider.setValue(100)
        self.slice_slider.setFixedWidth(95)
        self.slice_slider.setToolTip("沿 Z 轴剖切体网格，显示内部四面体边界")
        self.slice_label.hide()
        self.slice_slider.hide()
        row.addWidget(self.slice_label)
        row.addWidget(self.slice_slider)
        ml.addLayout(row)
        self.mesh = MeshViewport()
        self.reference = MeshViewport()
        self.branch = MeshViewport()
        self.reference_node_id = self.reference_model = None
        self.reference.caption_color = "#a3cbb6"
        self.mesh.caption_color, self.branch.caption_color = MESH_COLORS
        for result in (self.mesh, self.branch):
            result.caption_font.setPixelSize(10)
        self.playback = None
        self.comparison_bounds = None
        self.mesh_timer = QTimer(self)
        self.mesh_timer.setInterval(32)
        self.mesh_timer.timeout.connect(self.advance_mesh_playback)
        views = QHBoxLayout()
        views.setContentsMargins(0, 0, 0, 0)
        views.setSpacing(2)
        for view in (self.reference, self.mesh, self.branch):
            view.error.connect(self.message)
            view.camera_changed.connect(self.mesh_camera_changed)
            views.addWidget(view, 1)
        self.reference.hide()
        self.branch.hide()
        self.slice_slider.valueChanged.connect(self.mesh.set_tet_slice)
        self.wireframe_button.toggled.connect(self.set_wireframe)
        self.perspective_button.toggled.connect(self.set_perspective)
        ml.addLayout(views, 1)
        image_page = QWidget()
        il = QVBoxLayout(image_page)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(0)
        self.images = QComboBox()
        self.images.currentIndexChanged.connect(self.change_image)
        il.addWidget(self.images)
        self.image = ImageViewport()
        il.addWidget(self.image, 1)
        self.mesh_tab = self.tabs.addTab(mesh_page, "3D 视口")
        self.image_tab = self.tabs.addTab(image_page, "图像结果")
        self.tabs.setTabVisible(self.mesh_tab, False)
        self.mesh_node_id = self.mesh_model = None
        self.mesh_feature_request = None
        self.nucleus = NucleusPreview()
        self.nucleus_tab = self.tabs.addTab(self.nucleus, "OmniLibPreview")
        self.tabs.setTabVisible(self.nucleus_tab, False)
        self.file_outline = FileOutline()
        self.outline_tab = self.tabs.addTab(self.file_outline, "文件大纲")
        self.tabs.setTabVisible(self.outline_tab, False)
        layout.addWidget(self.tabs)

    @staticmethod
    def load_mesh(view, model, features=None):
        view.clear()
        if model:
            view.load(model["path"], model.get("demo", False), model.get("volume_path"), model.get("convex_parts"))
            if features and view.vertices is not None:
                view.feature_label, view.features = build_features(model["path"], features)

    def show_mesh(self, node_id, name, model, *, pinned=False, activate=True, transition=False,
                  features=None, pinnable=True):
        if (transition or node_id != self.mesh_node_id or model != self.mesh_model
                or features != self.mesh_feature_request):
            previous = self.mesh.geometry_frame() if transition else None
            self.mesh_node_id, self.mesh_model = node_id, model
            self.mesh_feature_request = features
            self.load_mesh(self.mesh, model, features)
            self.mesh.previous_geometry = previous
            self.mesh.set_fade(0 if transition else 1)
            self.slice_slider.blockSignals(True)
            self.slice_slider.setValue(100)
            self.slice_slider.blockSignals(False)
            has_volume = self.mesh.tetrahedra is not None
            self.slice_label.setVisible(has_volume)
            self.slice_slider.setVisible(has_volume)
        status = self.mesh.name if self.mesh.vertices is not None else (
            "无法预览此几何" if model else "等待上游生成几何"
        )
        title = f"{name} · {status}" if node_id else "未激活预览"
        self.mesh.caption = (name or "未激活预览") if self.reference_node_id else ""
        self.filename.setText(title)
        self.filename.setToolTip(title)
        self.pin_mesh.setChecked(pinned)
        self.pin_mesh.setToolTip("取消固定当前 3D Preview 节点" if pinned else "固定当前 3D Preview 节点")
        self.pin_mesh.setEnabled(pinnable and node_id is not None and self.playback is None)
        self.tabs.setTabVisible(self.mesh_tab, True)
        if self.playback is None:
            self.refresh_comparison_frame()
            self.mesh_presented.emit({node_id: MESH_COLORS[0]} if node_id else {})
        if activate:
            self.tabs.setCurrentIndex(self.mesh_tab)

    def hide_mesh(self):
        if self.reference_node_id:
            self.show_mesh(None, "", None, activate=False)
            return
        if self.mesh_node_id is not None:
            self.mesh_node_id = self.mesh_model = None
            self.mesh_feature_request = None
            self.mesh.clear()
            self.mesh.set_fade(1)
            self.pin_mesh.setChecked(False)
        self.mesh_presented.emit({})
        self.tabs.setTabVisible(self.mesh_tab, False)

    def set_mesh_reference(self, node_id, name="", model=None):
        if node_id != self.reference_node_id:
            self.stop_mesh_playback()
        if node_id != self.reference_node_id or model != self.reference_model:
            self.load_mesh(self.reference, model)
        self.reference_node_id, self.reference_model = node_id, model
        label = f"Reference · {name}" if node_id else ""
        self.reference.caption = label
        self.reference.setAccessibleName(label)
        self.reference.setVisible(node_id is not None)
        for view in (self.reference, self.mesh, self.branch):
            view.setMinimumWidth(115 if node_id else 250)
            view.comparison_size = self.comparison_size if node_id else None
        self.sync_mesh_camera(self.mesh)
        self.refresh_comparison_frame()

    def comparison_size(self):
        views = (self.reference, self.mesh) if self.branch.isHidden() else (self.reference, self.mesh, self.branch)
        return min(view.width() for view in views), min(view.height() for view in views)

    def mesh_camera_changed(self):
        self.sync_mesh_camera(self.sender())

    def sync_mesh_camera(self, source):
        if self.reference_node_id:
            for view in (self.reference, self.mesh, self.branch):
                if view is not source:
                    view.yaw, view.pitch, view.zoom = source.yaw, source.pitch, source.zoom
                    view.pan_offset = QPointF(source.pan_offset)
                    view.update()

    def refresh_comparison_frame(self):
        frame = None
        if self.reference_node_id:
            bounds = [view.bounds for view in (self.reference, self.mesh, self.branch) if view.bounds is not None]
            if self.playback and self.comparison_bounds is not None:
                bounds.append(self.comparison_bounds)
            if bounds:
                lower, upper = np.min([item[0] for item in bounds], axis=0), np.max([item[1] for item in bounds], axis=0)
                self.comparison_bounds = lower, upper
                frame = (lower + upper) / 2, max(float(np.linalg.norm(upper - lower)), 1e-6)
        for view in (self.reference, self.mesh, self.branch):
            view.comparison_frame = frame
            view.update()

    def start_mesh_playback(self, graph):
        self.stop_mesh_playback()
        self.playback = MeshPlayback(graph)
        self.mesh_workers_finished = False
        self.mesh_angle = 0.
        self.first_mesh_angle = 0. if self.reference.vertices is not None else None
        self.last_mesh_tick = monotonic()
        self.show_mesh(None, "", None)
        self.mesh_presented.emit({})
        self.mesh.reset_camera()
        self.refresh_comparison_frame()
        self.mesh_timer.start()

    def stop_mesh_playback(self):
        self.mesh_timer.stop()
        self.playback = None
        self.comparison_bounds = None
        self.mesh.set_fade(1)
        self.branch.set_fade(1)
        self.branch.clear()
        self.branch.hide()

    def enqueue_mesh(self, frame):
        self.playback.pending.append(frame)
        self.present_mesh_frames()

    def present_mesh_frames(self):
        changed = self.playback.advance(self.mesh_angle)
        if not changed:
            return
        for lane in sorted(changed):
            playing = self.playback.lanes[lane]
            if lane == 0:
                frame = playing.frame
                self.show_mesh(frame.node_id, frame.name, frame.model, activate=False, transition=True,
                               features=frame.features)
            elif playing is None:
                self.branch.clear()
                self.branch.set_fade(1)
                self.branch.hide()
            else:
                frame = playing.frame
                self.branch.previous_geometry = self.branch.geometry_frame()
                self.load_mesh(self.branch, frame.model, frame.features)
                self.branch.caption = frame.name
                self.branch.set_fade(0)
                self.branch.show()
        self.refresh_comparison_frame()
        self.mesh_presented.emit({
            playing.frame.node_id: color
            for playing, color in zip(self.playback.lanes, MESH_COLORS) if playing is not None
        })

    def advance_mesh_playback(self):
        now = monotonic()
        angle = 90 * min(now - self.last_mesh_tick, .05)
        self.last_mesh_tick = now
        if self.first_mesh_angle is None and any(
            view.vertices is not None for view in (self.reference, self.mesh, self.branch)
        ):
            self.first_mesh_angle = self.mesh_angle
        self.mesh_angle += angle
        self.mesh.yaw = (self.mesh.yaw + math.radians(angle)) % math.tau
        self.sync_mesh_camera(self.mesh)
        self.mesh.update()
        for view, playing in zip((self.mesh, self.branch), self.playback.lanes):
            if playing is not None and view.previous_geometry is not None:
                progress = min(1., (self.mesh_angle - playing.angle) / FADE_ANGLE)
                view.set_fade(progress * progress * (3 - 2 * progress))
        self.present_mesh_frames()
        full_turn = self.first_mesh_angle is None or self.mesh_angle - self.first_mesh_angle >= 360
        if self.mesh_workers_finished and full_turn and self.playback.drained(self.mesh_angle):
            self.mesh_timer.stop()

    def finish_mesh_playback(self):
        self.mesh_workers_finished = True

    def show_nucleus(self, node_id, uri=None, login=None, *, activate=True):
        self.tabs.setTabVisible(self.nucleus_tab, True)
        self.nucleus.show_source(node_id, uri, login)
        if activate:
            self.tabs.setCurrentIndex(self.nucleus_tab)

    def hide_nucleus(self):
        if self.tabs.isTabVisible(self.nucleus_tab):
            self.tabs.setTabVisible(self.nucleus_tab, False)

    def set_perspective(self, enabled):
        for view in (self.reference, self.mesh, self.branch):
            view.perspective = enabled
            view.update()

    def set_wireframe(self, value):
        for view in (self.mesh, self.reference, self.branch):
            view.wireframe = value
            view.update()

    def change_image(self, index):
        if index >= 0:
            self.image.load(self.images.itemData(index))

    def reset_result(self):
        self.set_mesh_reference(None)
        self.hide_mesh()
        self.hide_nucleus()
        self.nucleus.stop()
        self.tabs.setTabVisible(self.outline_tab, False)
        self.file_outline.outline = None
        self.file_outline.tree.clear()
        self.images.clear()
        self.image.pix = QPixmap()
        self.image.update()
        self.slice_label.hide()
        self.slice_slider.hide()
        self.tabs.setCurrentIndex(self.image_tab)

    def show_result(self, result, switch=True):
        if "asset_files" in result:
            bundle = result["asset_files"]
            self.show_file_outline(bundle.get("outline") or bundle, activate=switch)
        elif "images" in result:
            self.images.clear()
            for path in result["images"]:
                self.images.addItem(Path(path).name, path)
            if switch:
                self.tabs.setCurrentIndex(self.image_tab)

    def show_file_outline(self, outline, *, activate=True):
        self.file_outline.show_outline(outline)
        self.tabs.setTabVisible(self.outline_tab, True)
        if activate:
            self.tabs.setCurrentIndex(self.outline_tab)

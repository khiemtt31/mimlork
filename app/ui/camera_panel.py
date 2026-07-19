from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QSize, Qt, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QHBoxLayout, QToolButton, QWidget

from app.camera.viewport import (
    MAX_ZOOM,
    MIN_ZOOM,
    ZOOM_STEP,
    CameraViewport,
)
from app.ui.meme_panel import _paint_panel_background


class CameraPanel(QWidget):
    viewport_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("cameraPanel")
        self.setMinimumSize(QSize(320, 240))
        self._source_frame: QImage | None = None
        self._rendered_frame: QPixmap | None = None
        self._frame_rect = QRect()
        self._viewport = CameraViewport()
        self._drag_position: QPointF | None = None
        self._zoom_out_button = _build_control_button("−", "Zoom out")
        self._reset_button = _build_control_button("100%", "Reset camera view")
        self._zoom_in_button = _build_control_button("+", "Zoom in")
        self._reset_button.setFixedWidth(58)

        self._controls = QWidget(self)
        self._controls.setObjectName("cameraControls")
        controls_layout = QHBoxLayout(self._controls)
        controls_layout.setContentsMargins(6, 6, 6, 6)
        controls_layout.setSpacing(4)
        controls_layout.addWidget(self._zoom_out_button)
        controls_layout.addWidget(self._reset_button)
        controls_layout.addWidget(self._zoom_in_button)
        self._controls.setStyleSheet(
            """
            QWidget#cameraControls {
                background: rgba(9, 9, 11, 210);
                border: 1px solid #3f3f46;
                border-radius: 10px;
            }
            QToolButton {
                background: #24242b;
                border: 1px solid #3f3f46;
                border-radius: 6px;
                color: #f4f4f5;
                font-size: 15px;
                font-weight: 600;
            }
            QToolButton:hover {
                background: #33333b;
            }
            QToolButton:pressed {
                background: #18181d;
            }
            QToolButton:disabled {
                color: #71717a;
                background: #1b1b20;
            }
            """
        )
        self._zoom_out_button.clicked.connect(self.zoom_out)
        self._reset_button.clicked.connect(self.reset_view)
        self._zoom_in_button.clicked.connect(self.zoom_in)
        self._sync_controls()

    def set_placeholder(self) -> None:
        self._source_frame = None
        self._rendered_frame = None
        self._frame_rect = QRect()
        self._drag_position = None
        self._sync_cursor()
        self.update()

    def set_frame(self, image: QImage) -> None:
        self._source_frame = image.copy()
        self._render_scaled_frame()
        self.update()

    def resizeEvent(self, event) -> None:
        self._render_scaled_frame()
        self._position_controls()
        super().resizeEvent(event)

    @property
    def viewport(self) -> CameraViewport:
        return self._viewport

    @Slot()
    def zoom_in(self) -> None:
        self._set_viewport(self._viewport.with_zoom(self._viewport.zoom + ZOOM_STEP))

    @Slot()
    def zoom_out(self) -> None:
        self._set_viewport(self._viewport.with_zoom(self._viewport.zoom - ZOOM_STEP))

    @Slot()
    def reset_view(self) -> None:
        self._set_viewport(CameraViewport())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._viewport.zoom > MIN_ZOOM
            and self._frame_rect.contains(event.position().toPoint())
        ):
            self._drag_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_position is not None:
            position = event.position()
            delta = position - self._drag_position
            self._drag_position = position
            self._set_viewport(
                self._viewport.panned(
                    delta.x(),
                    delta.y(),
                    self._frame_rect.width(),
                    self._frame_rect.height(),
                )
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_position is not None:
            self._drag_position = None
            self._sync_cursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._frame_rect.contains(event.position().toPoint()):
            if event.angleDelta().y() > 0:
                self.zoom_in()
            elif event.angleDelta().y() < 0:
                self.zoom_out()
            event.accept()
            return
        super().wheelEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _paint_panel_background(painter, self.rect())

        if self._rendered_frame is None:
            _paint_camera_placeholder(painter, self.rect())
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self._frame_rect, self._rendered_frame)

        super().paintEvent(event)

    def _render_scaled_frame(self) -> None:
        if self._source_frame is None or self.width() <= 0 or self.height() <= 0:
            self._rendered_frame = None
            self._frame_rect = QRect()
            return

        left, top, crop_width, crop_height = self._viewport.crop_bounds(
            self._source_frame.width(), self._source_frame.height()
        )
        visible_frame = self._source_frame.copy(left, top, crop_width, crop_height)
        available = self.rect().adjusted(18, 18, -18, -18).size()
        pixmap = QPixmap.fromImage(visible_frame)
        scaled = pixmap.scaled(
            available,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        left = (self.width() - scaled.width()) // 2
        top = (self.height() - scaled.height()) // 2
        self._rendered_frame = scaled
        self._frame_rect = QRect(left, top, scaled.width(), scaled.height())

    def _set_viewport(self, viewport: CameraViewport) -> None:
        viewport = viewport.bounded()
        if viewport == self._viewport:
            return
        self._viewport = viewport
        self.viewport_changed.emit(viewport)
        self._render_scaled_frame()
        self._sync_controls()
        self.update()

    def _sync_controls(self) -> None:
        self._zoom_out_button.setEnabled(self._viewport.zoom > MIN_ZOOM)
        self._zoom_in_button.setEnabled(self._viewport.zoom < MAX_ZOOM)
        self._reset_button.setText(f"{round(self._viewport.zoom * 100)}%")
        self._sync_cursor()

    def _sync_cursor(self) -> None:
        if self._drag_position is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._viewport.zoom > MIN_ZOOM:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def _position_controls(self) -> None:
        self._controls.adjustSize()
        left = max(18, (self.width() - self._controls.width()) // 2)
        top = max(18, self.height() - self._controls.height() - 28)
        self._controls.move(left, top)
        self._controls.raise_()


def _paint_camera_placeholder(painter: QPainter, rect: QRect) -> None:
    inner = rect.adjusted(28, 28, -28, -28)
    gradient = QLinearGradient(inner.bottomLeft(), inner.topRight())
    gradient.setColorAt(0.0, QColor("#121218"))
    gradient.setColorAt(1.0, QColor("#1c1c22"))

    path = QPainterPath()
    path.addRoundedRect(inner, 18, 18)
    painter.fillPath(path, gradient)
    painter.setPen(QColor("#202027"))
    painter.drawPath(path)


def _build_control_button(text: str, tooltip: str) -> QToolButton:
    button = QToolButton()
    button.setText(text)
    button.setToolTip(tooltip)
    button.setAccessibleName(tooltip)
    button.setFixedSize(34, 30)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button

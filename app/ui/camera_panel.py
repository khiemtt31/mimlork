from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QWidget

from app.ui.meme_panel import _paint_panel_background


class CameraPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("cameraPanel")
        self.setMinimumSize(QSize(320, 240))
        self._source_frame: QImage | None = None
        self._rendered_frame: QPixmap | None = None
        self._frame_rect = QRect()

    def set_placeholder(self) -> None:
        self._source_frame = None
        self._rendered_frame = None
        self._frame_rect = QRect()
        self.update()

    def set_frame(self, image: QImage) -> None:
        self._source_frame = image.copy()
        self._render_scaled_frame()
        self.update()

    def resizeEvent(self, event) -> None:
        self._render_scaled_frame()
        super().resizeEvent(event)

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

        available = self.rect().adjusted(18, 18, -18, -18).size()
        pixmap = QPixmap.fromImage(self._source_frame)
        scaled = pixmap.scaled(
            available,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        left = (self.width() - scaled.width()) // 2
        top = (self.height() - scaled.height()) // 2
        self._rendered_frame = scaled
        self._frame_rect = QRect(left, top, scaled.width(), scaled.height())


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

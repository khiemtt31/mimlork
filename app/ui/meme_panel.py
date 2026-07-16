from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QWidget


class MemePanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("memePanel")
        self.setMinimumSize(QSize(320, 240))
        self._source_pixmap: QPixmap | None = None
        self._rendered_pixmap: QPixmap | None = None
        self._image_rect = QRect()

    def set_placeholder(self) -> None:
        self._source_pixmap = None
        self._rendered_pixmap = None
        self._image_rect = QRect()
        self.update()

    def set_image(self, image_path: Path) -> None:
        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            return
        self._source_pixmap = pixmap
        self._render_scaled_pixmap()
        self.update()

    def resizeEvent(self, event) -> None:
        self._render_scaled_pixmap()
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        _paint_panel_background(painter, self.rect())

        if self._rendered_pixmap is None:
            _paint_placeholder(painter, self.rect())
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self._image_rect, self._rendered_pixmap)

        super().paintEvent(event)

    def _render_scaled_pixmap(self) -> None:
        if self._source_pixmap is None or self.width() <= 0 or self.height() <= 0:
            self._rendered_pixmap = None
            self._image_rect = QRect()
            return

        available = self.rect().adjusted(18, 18, -18, -18).size()
        scaled = self._source_pixmap.scaled(
            available,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        left = (self.width() - scaled.width()) // 2
        top = (self.height() - scaled.height()) // 2
        self._rendered_pixmap = scaled
        self._image_rect = QRect(left, top, scaled.width(), scaled.height())


def _paint_panel_background(painter: QPainter, rect: QRect) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect.adjusted(1, 1, -1, -1), 24, 24)
    painter.fillPath(path, QColor("#141418"))
    painter.setPen(QColor("#24242b"))
    painter.drawPath(path)


def _paint_placeholder(painter: QPainter, rect: QRect) -> None:
    inner = rect.adjusted(28, 28, -28, -28)
    gradient = QLinearGradient(inner.topLeft(), inner.bottomRight())
    gradient.setColorAt(0.0, QColor("#1b1b21"))
    gradient.setColorAt(1.0, QColor("#101014"))

    path = QPainterPath()
    path.addRoundedRect(inner, 18, 18)
    painter.fillPath(path, gradient)
    painter.setPen(QColor("#202027"))
    painter.drawPath(path)

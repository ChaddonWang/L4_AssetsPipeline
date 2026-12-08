from functools import lru_cache
from pathlib import Path

from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QWidget


LOGO = Path(__file__).resolve().parents[1] / "resources" / "ozoopipe-alpha.png"


@lru_cache(maxsize=1)
def _brand_pixmap():
    return QPixmap(str(LOGO))


class BrandMark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(42, 42)

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self.rect(), _brand_pixmap())


def brand_icon():
    return QIcon(_brand_pixmap())

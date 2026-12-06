"""Fil d'Ariane des étapes du dévoilage (cliquable dans la maquette)."""

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from .. import theme


class Stepper(QWidget):
    stepClicked = pyqtSignal(int)

    def __init__(self, labels: list[str], parent=None):
        super().__init__(parent)
        self.labels = labels
        self.current = 0
        self.finished = False
        self._hits: list[QRectF] = []
        self.setFixedHeight(44)
        self.setMinimumWidth(640)
        self.setCursor(Qt.PointingHandCursor)

    def set_current(self, index: int, finished: bool = False) -> None:
        self.current, self.finished = index, finished
        self.update()

    def mousePressEvent(self, e):
        for i, r in enumerate(self._hits):
            if r.contains(QPointF(e.pos())):
                self.stepClicked.emit(i)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n = len(self.labels)
        w = self.width() / n
        cy = self.height() / 2
        self._hits = []
        f_label = theme.font(13, QFont.DemiBold)
        for i, label in enumerate(self.labels):
            x0 = i * w
            done = i < self.current or self.finished
            active = i == self.current and not self.finished
            c = QPointF(x0 + 16, cy)
            if i < n - 1:
                p.setFont(f_label)
                tw = p.fontMetrics().horizontalAdvance(label)
                x1, x2 = c.x() + 32 + tw, x0 + w - 8
                if x2 - x1 > 8:
                    p.setPen(QPen(QColor(theme.ACCENT if done else theme.SURFACE_3), 2))
                    p.drawLine(QPointF(x1, cy), QPointF(x2, cy))
            if active:
                glow = theme.qc(theme.ACCENT, 45)
                p.setPen(Qt.NoPen)
                p.setBrush(glow)
                p.drawEllipse(c, 17, 17)
            p.setPen(QPen(QColor(theme.ACCENT if (done or active) else theme.SURFACE_3), 2))
            p.setBrush(QColor(theme.ACCENT) if done else QColor(theme.SURFACE))
            p.drawEllipse(c, 12, 12)
            p.setFont(theme.num_font(12))
            p.setPen(QColor(theme.BG) if done else QColor(theme.ACCENT if active else theme.TEXT_FAINT))
            p.drawText(QRectF(c.x() - 12, c.y() - 12, 24, 24), Qt.AlignCenter,
                       "✓" if done else str(i + 1))
            p.setFont(f_label)
            p.setPen(QColor(theme.TEXT if active else (theme.TEXT_DIM if done else theme.TEXT_FAINT)))
            tw = p.fontMetrics().horizontalAdvance(label)
            p.drawText(QRectF(c.x() + 20, 0, tw + 4, self.height()), Qt.AlignVCenter, label)
            self._hits.append(QRectF(x0, 0, w, self.height()))

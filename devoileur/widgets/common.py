"""Briques d'interface communes : carte, pastille d'état, anneau de progression, logo."""

import math

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .. import theme


class Card(QFrame):
    """Panneau arrondi avec un titre en petites capitales et un en-tête extensible."""

    def __init__(self, title: str = "", parent=None, margins=(16, 14, 16, 16)):
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(*margins)
        lay.setSpacing(10)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        self.title = QLabel(title.upper())
        self.title.setFont(theme.font(11, QFont.DemiBold, spacing=1.4))
        self.title.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.header.addWidget(self.title)
        self.header.addStretch(1)
        if title:
            lay.addLayout(self.header)
        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        lay.addLayout(self.body, 1)


class StatusPill(QWidget):
    """Pastille « ● Capteurs · COM3 · 50 Hz »."""

    def __init__(self, label: str, parent=None):
        super().__init__(parent)
        self.label = label
        self.detail = ""
        self.color = QColor(theme.TEXT_FAINT)
        self._font = theme.font(12, QFont.DemiBold)
        self._font_dim = theme.font(12)
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_state(self, detail: str, color: str) -> None:
        if detail != self.detail or QColor(color) != self.color:
            self.detail, self.color = detail, QColor(color)
            self.updateGeometry()
            self.update()

    def sizeHint(self) -> QSize:
        w = QFontMetrics(self._font).horizontalAdvance(self.label)
        w += QFontMetrics(self._font_dim).horizontalAdvance("  " + self.detail)
        return QSize(w + 42, 32)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.setBrush(QColor(theme.SURFACE))
        p.drawRoundedRect(r, 16, 16)
        glow = QColor(self.color)
        glow.setAlpha(60)
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(QPointF(17, r.center().y()), 7, 7)
        p.setBrush(self.color)
        p.drawEllipse(QPointF(17, r.center().y()), 3.5, 3.5)
        p.setPen(QColor(theme.TEXT))
        p.setFont(self._font)
        x = 30
        p.drawText(QRectF(x, 0, 400, r.height()), Qt.AlignVCenter, self.label)
        x += QFontMetrics(self._font).horizontalAdvance(self.label)
        p.setPen(QColor(theme.TEXT_DIM))
        p.setFont(self._font_dim)
        p.drawText(QRectF(x, 0, 400, r.height()), Qt.AlignVCenter, "  " + self.detail)


class ProgressRing(QWidget):
    """Anneau de progression avec pourcentage au centre."""

    def __init__(self, size: int = 56, parent=None):
        super().__init__(parent)
        self.value = 0.0
        self.color = QColor(theme.ACCENT)
        self.setFixedSize(size, size)

    def set_value(self, value: float, color: str = theme.ACCENT) -> None:
        self.value = max(0.0, min(1.0, value))
        self.color = QColor(color)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(5, 5, -5, -5)
        p.setPen(QPen(QColor(theme.SURFACE_3), 5))
        p.drawEllipse(r)
        pen = QPen(self.color, 5)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(r, 90 * 16, int(-self.value * 360 * 16))
        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.num_font(13))
        p.drawText(self.rect(), Qt.AlignCenter, f"{int(round(self.value * 100))}%")


class Logo(QWidget):
    """Pictogramme de roue + nom de l'application."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(220, 40)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QPointF(20, 20)
        p.setPen(QPen(QColor(theme.ACCENT), 2.4))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, 15, 15)
        p.setPen(QPen(QColor(theme.ACCENT), 1.1))
        for i in range(8):
            a = math.radians(i * 45 + 10)
            p.drawLine(c, QPointF(c.x() + 14 * math.cos(a), c.y() + 14 * math.sin(a)))
        p.setBrush(QColor(theme.ACCENT))
        p.drawEllipse(c, 3, 3)
        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.font(19, QFont.Bold, spacing=0.3))
        p.drawText(QRectF(46, 0, 200, 26), Qt.AlignLeft | Qt.AlignBottom, "Dévoileur")
        p.setPen(QColor(theme.TEXT_FAINT))
        p.setFont(theme.font(10, QFont.DemiBold, spacing=1.6))
        p.drawText(QRectF(47, 25, 200, 14), Qt.AlignLeft | Qt.AlignTop, "ATELIER ROUES")


def small_caps(text: str, color: str = theme.TEXT_DIM, size: int = 10) -> QLabel:
    """Étiquette en petites capitales espacées."""
    lbl = QLabel(text.upper())
    lbl.setFont(theme.font(size, QFont.DemiBold, spacing=1.3))
    lbl.setStyleSheet(f"color: {color};")
    return lbl


def hbox(*widgets, spacing=8, margins=(0, 0, 0, 0)) -> QHBoxLayout:
    lay = QHBoxLayout()
    lay.setSpacing(spacing)
    lay.setContentsMargins(*margins)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, QWidget):
            lay.addWidget(w)
        else:
            lay.addLayout(w)
    return lay


class MetricTile(QWidget):
    """Indicateur : intitulé, grande valeur, unité, sous-texte coloré."""

    def __init__(self, label: str, unit: str = "", parent=None):
        super().__init__(parent)
        self.label, self.unit = label, unit
        self.value, self.sub, self.color = "—", "", theme.TEXT_DIM
        self.setMinimumSize(96, 78)

    def set_value(self, value: str, sub: str = "", color: str = theme.TEXT_DIM) -> None:
        self.value, self.sub, self.color = value, sub, color
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.setBrush(QColor(theme.SURFACE_2))
        p.drawRoundedRect(r, 12, 12)
        p.setPen(QColor(theme.TEXT_DIM))
        p.setFont(theme.font(10, QFont.DemiBold, spacing=1.2))
        p.drawText(QRectF(12, 9, r.width() - 20, 14), Qt.AlignLeft | Qt.AlignVCenter,
                   self.label.upper())
        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.num_font(24))
        p.drawText(QRectF(12, 24, r.width() - 20, 30), Qt.AlignLeft | Qt.AlignVCenter, self.value)
        tw = p.fontMetrics().horizontalAdvance(self.value)
        p.setFont(theme.font(11))
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(16 + tw, 31, 60, 22), Qt.AlignLeft | Qt.AlignVCenter, self.unit)
        p.setPen(QColor(self.color))
        p.setFont(theme.font(11, QFont.DemiBold))
        p.drawText(QRectF(12, 54, r.width() - 20, 16), Qt.AlignLeft | Qt.AlignVCenter, self.sub)

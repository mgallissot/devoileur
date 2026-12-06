"""Image webcam avec surimpressions : détection ArUco, centre, angle vers les capteurs."""

import math

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import QSizePolicy, QWidget

from .. import theme
from ..model import wrap180
from ..vision import CameraCalibration, MARKER_ID


class CameraView(QWidget):
    clicked = pyqtSignal(float, float)   # coordonnées dans l'image affichée

    def __init__(self, parent=None):
        super().__init__(parent)
        self._xf = None   # (ox, oy, k) : image → widget
        self.image: QImage | None = None
        self.detections: list[tuple[int, np.ndarray]] = []
        self.calib: CameraCalibration | None = None
        self.sensor_angle = 90.0
        self.marker_angle: float | None = None
        self.source = "SIMULATION"
        self.fps = 0.0
        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)
        self.setMinimumSize(320, 240)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return int(w * 3 / 4)

    def set_frame(self, image, detections, calib, sensor_angle, marker_angle, fps, source):
        self.image, self.detections, self.calib = image, detections, calib
        self.sensor_angle, self.marker_angle = sensor_angle, marker_angle
        self.fps, self.source = fps, source
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        outer = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(outer, 12, 12)
        p.setClipPath(clip)
        p.fillRect(outer, QColor("#07080b"))
        if self.image is None:
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(outer, Qt.AlignCenter, "En attente de la caméra…")
            return

        iw, ih = self.image.width(), self.image.height()
        k = max(outer.width() / iw, outer.height() / ih)  # remplit (recadre au besoin)
        ox = (outer.width() - iw * k) / 2
        oy = (outer.height() - ih * k) / 2
        p.drawImage(QRectF(ox, oy, iw * k, ih * k), self.image)
        tr = lambda x, y: QPointF(ox + x * k, oy + y * k)  # noqa: E731
        self._xf = (ox, oy, k)

        c = self.calib
        if c is not None:
            center = tr(c.cx, c.cy)
            # réticule du moyeu
            p.setPen(QPen(theme.qc("#ffffff", 150), 1))
            p.drawLine(center + QPointF(-12, 0), center + QPointF(12, 0))
            p.drawLine(center + QPointF(0, -12), center + QPointF(0, 12))
            # direction des capteurs
            sx, sy = c.point_at(self.sensor_angle, c.rim_radius_px + 8)
            sp = tr(sx, sy)
            p.setPen(QPen(theme.qc("#ffffff", 170), 1.4, Qt.DashLine))
            p.drawLine(center, sp)
            self._chip(p, sp + QPointF(0, -22), "CAPTEURS", QColor(theme.TEXT), centered=True)

            if self.marker_angle is not None:
                mx, my = c.point_at(self.marker_angle, c.rim_radius_px * 0.58)
                mp = tr(mx, my)
                pen = QPen(QColor(theme.ACCENT), 2)
                p.setPen(pen)
                p.drawLine(center, mp)
                # arc entre marqueur et capteurs
                delta = float(wrap180(self.sensor_angle - self.marker_angle))
                r = 0.34 * c.rim_radius_px * k
                p.setPen(QPen(QColor(theme.ACCENT), 2.5))
                p.drawArc(QRectF(center.x() - r, center.y() - r * c.squash, 2 * r,
                                 2 * r * c.squash), int(self.marker_angle * 16), int(delta * 16))
                self._chip(p, QPointF(outer.width() / 2, outer.height() - 26),
                           "repère → capteurs  " + theme.fr(delta, 1, signed=True) + "°",
                           QColor(theme.ACCENT), centered=True, big=True)

        # marqueurs détectés
        for mid_, corners in self.detections:
            pts = [tr(float(x), float(y)) for x, y in corners]
            col = QColor(theme.TIGHTEN if mid_ == MARKER_ID else theme.WARN)
            fill = QColor(col)
            fill.setAlpha(40)
            p.setPen(QPen(col, 2))
            p.setBrush(fill)
            p.drawPolygon(QPolygonF(pts))
            p.setBrush(col)
            p.setPen(Qt.NoPen)
            for q in pts:
                p.drawEllipse(q, 3, 3)
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawLine(pts[0], pts[1])  # bord « haut » du marqueur
            low = max(pts, key=lambda q: q.y())
            self._chip(p, QPointF(sum(q.x() for q in pts) / 4, low.y() + 18), f"ArUco #{mid_}",
                       col, centered=True)

        # bandeau d'état
        live = QColor(theme.LOOSEN)
        self._chip(p, QPointF(12, 12), f"●  {self.source}", live)
        txt = f"{self.fps:.0f} ips · {iw}×{ih}"
        p.setFont(theme.font(11, QFont.DemiBold))
        tw = p.fontMetrics().horizontalAdvance(txt) + 20
        self._chip(p, QPointF(outer.width() - tw - 12, 12), txt, QColor(theme.TEXT_DIM))
        if not self.detections:
            self._chip(p, QPointF(12, 44), "Repère masqué · suivi par rayons", QColor(theme.WARN))

    def mousePressEvent(self, e):
        if self._xf is not None:
            ox, oy, k = self._xf
            self.clicked.emit((e.x() - ox) / k, (e.y() - oy) / k)

    def _chip(self, p, pos: QPointF, text, color: QColor, centered=False, big=False):
        p.setFont(theme.num_font(14) if big else theme.font(11, QFont.DemiBold))
        tw = p.fontMetrics().horizontalAdvance(text) + 20
        h = 28 if big else 24
        x = pos.x() - tw / 2 if centered else pos.x()
        y = pos.y() - h / 2 if centered else pos.y()
        r = QRectF(x, y, tw, h)
        p.setPen(QPen(theme.qc(color.name(), 110), 1))
        p.setBrush(theme.qc("#0b0e14", 205))
        p.drawRoundedRect(r, h / 2, h / 2)
        p.setPen(color)
        p.drawText(r, Qt.AlignCenter, text)

"""Cadran repère ArUco ↔ capteurs et jauge de vitesse de rotation."""

import math

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF, QRadialGradient
from PyQt5.QtWidgets import QWidget

from .. import theme
from ..config import Settings
from ..model import WheelGeometry, wrap180


class AngleDial(QWidget):
    """Vue de face schématique : capteurs fixes, marqueur ArUco qui tourne.

    L'arc relie le marqueur aux capteurs ; la valeur affichée est l'écart
    signé (0° = marqueur face aux capteurs, position d'initialisation).
    """

    def __init__(self, geom: WheelGeometry, settings: Settings, parent=None):
        super().__init__(parent)
        self.geom, self.settings = geom, settings
        self.marker_angle = 0.0
        self.tracked = True
        self.markers: dict[int, tuple[float, bool]] = {0: (0.0, True)}
        self.setMinimumSize(200, 200)

    def set_state(self, marker_angle_deg: float, tracked: bool,
                  markers: dict[int, tuple[float, bool]] | None = None) -> None:
        """``markers`` : {ID : (angle repère roue, visible)} des marqueurs de roue connus."""
        self.marker_angle = marker_angle_deg
        self.tracked = tracked
        if markers:
            self.markers = markers
        self.update()

    @property
    def phi(self) -> float:
        """Angle roue sous les capteurs (0–360)."""
        return (self.geom.sensor_angle_deg - self.marker_angle) % 360.0

    def _pt(self, c, r, a_deg):
        a = math.radians(a_deg)
        return QPointF(c.x() + r * math.cos(a), c.y() - r * math.sin(a))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        side = min(self.width(), self.height())
        c = QPointF(self.width() / 2, self.height() / 2 + 6)
        R = side / 2 - 40
        g = self.geom
        delta = float(wrap180(self.phi))
        aligned = abs(delta) <= self.settings.align_tolerance_deg
        arc_color = QColor(theme.TIGHTEN if aligned else theme.ACCENT)

        # disque de fond
        bg = QRadialGradient(c, R + 10)
        bg.setColorAt(0, QColor("#1a2030"))
        bg.setColorAt(1, QColor(theme.SURFACE_2))
        p.setPen(Qt.NoPen)
        p.setBrush(bg)
        p.drawEllipse(c, R + 8, R + 8)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(theme.SURFACE_3), 8))
        p.drawEllipse(c, R, R)

        # rayons (graduations) qui tournent avec la roue
        for i, a in enumerate(g.spoke_angles_deg()):
            col = theme.qc(theme.LEFT if g.side_of(i) < 0 else theme.RIGHT, 150)
            p.setPen(QPen(col, 2 if i else 3))
            ang = a + self.marker_angle
            p.drawLine(self._pt(c, R - 18, ang), self._pt(c, R - 10, ang))

        # arc marqueur → capteurs (court chemin signé)
        pen = QPen(arc_color, 8)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        rect = QRectF(c.x() - R, c.y() - R, 2 * R, 2 * R)
        p.drawArc(rect, int(self.marker_angle * 16), int(delta * 16))

        # capteurs (fixes)
        s_ang = g.sensor_angle_deg
        tip = self._pt(c, R + 6, s_ang)
        base_l = self._pt(c, R + 20, s_ang + 5)
        base_r = self._pt(c, R + 20, s_ang - 5)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.TEXT))
        p.drawPolygon(QPolygonF([tip, base_l, base_r]))
        p.setFont(theme.font(9, QFont.Bold, spacing=1.2))
        lp = self._pt(c, R + 30, s_ang)
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRectF(lp.x() - 40, lp.y() - 14, 80, 12), Qt.AlignCenter, "CAPTEURS")

        # marqueurs ArUco : les autres d'abord (plus petits), l'origine ID 0 par-dessus
        p.setFont(theme.font(8, QFont.Bold))
        for mid, (off, seen) in sorted(self.markers.items(), reverse=True):
            ang = self.marker_angle + off
            origin = mid == 0
            s = 8 if origin else 6
            mp = self._pt(c, R, ang)
            p.save()
            p.translate(mp)
            p.rotate(-ang)
            border = arc_color if origin else QColor(theme.ACCENT if seen else theme.TEXT_FAINT)
            p.setPen(QPen(border, 2 if origin else 1.4))
            p.setBrush(QColor("#f4f4ef") if seen or origin else QColor("#8b8f98"))
            p.drawRect(QRectF(-s, -s, 2 * s, 2 * s))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#111"))
            q = s / 2.7
            for dx, dy in ((-1.1, -1.1), (0.5, -1.1), (-0.3, 0.2), (0.5, 0.5)):
                p.drawRect(QRectF(dx * s, dy * s, q, q))
            p.restore()
            if not origin:            # numéro d'ID à l'intérieur du cercle
                tp = self._pt(c, R - 22, ang)
                p.setPen(QColor(theme.ACCENT if seen else theme.TEXT_FAINT))
                p.drawText(QRectF(tp.x() - 10, tp.y() - 7, 20, 14), Qt.AlignCenter, str(mid))

        # textes centraux
        p.setPen(QColor(theme.TEXT_FAINT))
        p.setFont(theme.font(9, QFont.DemiBold, spacing=1.2))
        p.drawText(QRectF(c.x() - 50, c.y() - 40, 100, 14), Qt.AlignCenter, "ÉCART")
        p.setPen(arc_color if aligned else QColor(theme.TEXT))
        p.setFont(theme.num_font(R * 0.34))
        p.drawText(QRectF(c.x() - 60, c.y() - 28, 120, R * 0.42), Qt.AlignCenter,
                   theme.fr(delta, 1, signed=True) + "°")
        spoke = g.spoke_at(self.phi)
        side = "gauche" if g.side_of(spoke) < 0 else "droite"
        p.setFont(theme.font(11))
        p.setPen(QColor(theme.TEXT_DIM))
        txt = f"rayon {g.label(spoke)} · {side}" if g.count_known or spoke == 0             else "rayons : comptage…"
        p.drawText(QRectF(c.x() - 70, c.y() + 14, 140, 16), Qt.AlignCenter, txt)
        chip = "ALIGNÉ" if aligned else ("ARUCO" if self.tracked else "ESTIMÉ")
        chip_col = QColor(theme.TIGHTEN if aligned else (theme.ACCENT if self.tracked else theme.WARN))
        r = QRectF(c.x() - 30, c.y() + 33, 60, 17)
        fill = QColor(chip_col)
        fill.setAlpha(36)
        p.setPen(Qt.NoPen)
        p.setBrush(fill)
        p.drawRoundedRect(r, 8, 8)
        p.setPen(chip_col)
        p.setFont(theme.font(9, QFont.Bold, spacing=1.0))
        p.drawText(r, Qt.AlignCenter, chip)


class SpeedGauge(QWidget):
    """Barre de vitesse et message de coaching.

    La bonne vitesse est celle où les repères restent détectés : le message
    dépend du suivi (``tracking``), pas d'une plage de vitesse fixe.
    """

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.s = settings
        self.speed = 0.0
        self.coaching = True
        self.tracking = "marker"     # "marker" (repère vu), "odo" (rayons), "lost"
        self.setMinimumHeight(86)

    def set_speed(self, deg_per_s: float, coaching: bool = True, tracking: str = "marker") -> None:
        self.speed = abs(deg_per_s)
        self.coaching = coaching
        self.tracking = tracking
        self.update()

    def verdict(self) -> tuple[str, str]:
        """(message, couleur) adapté au suivi de la roue."""
        v = self.speed
        if not self.coaching:
            return ("Positionnement d'un rayon" if v >= 3 else "Roue immobile"), theme.TEXT_DIM
        if self.tracking == "lost":
            return "Repères perdus — ralentissez", theme.LOOSEN
        if v < 3:
            return "Roue immobile", theme.TEXT_DIM
        if self.tracking == "odo":
            return "Repères masqués — suivi par les rayons", theme.WARN
        return "Repères suivis — vitesse correcte", theme.TIGHTEN

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        msg, color = self.verdict()
        col = QColor(color)

        p.setPen(QColor(theme.TEXT_DIM))
        p.setFont(theme.font(10, QFont.DemiBold, spacing=1.3))
        p.drawText(QRectF(0, 0, w, 14), Qt.AlignLeft, "VITESSE DE ROTATION")
        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.num_font(26))
        txt = f"{self.speed:.0f}"
        p.drawText(QRectF(0, 14, w, 34), Qt.AlignLeft | Qt.AlignVCenter, txt)
        tw = p.fontMetrics().horizontalAdvance(txt)
        p.setFont(theme.font(12))
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRectF(tw + 6, 22, 120, 24), Qt.AlignLeft | Qt.AlignVCenter,
                   f"°/s  ·  {self.speed / 6:.1f} tr/min")

        track = QRectF(0, 54, w, 8)
        vmax = self.s.speed_gauge_max
        x = lambda v: track.left() + track.width() * min(v, vmax) / vmax  # noqa: E731
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.SURFACE_3))
        p.drawRoundedRect(track, 4, 4)
        fill = QRectF(track.left(), track.top(), x(self.speed) - track.left(), track.height())
        p.setBrush(col)
        p.drawRoundedRect(fill, 4, 4)
        p.setBrush(QColor(theme.TEXT))
        p.drawEllipse(QPointF(x(self.speed), track.center().y()), 6, 6)
        p.setBrush(col)
        p.drawEllipse(QPointF(x(self.speed), track.center().y()), 3, 3)

        p.setPen(col)
        p.setFont(theme.font(12, QFont.DemiBold))
        p.drawText(QRectF(0, 66, w, 18), Qt.AlignLeft | Qt.AlignVCenter, "●  " + msg)

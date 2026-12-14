"""Graphiques : profil déroulé voile / saut, tuiles capteurs avec mini-courbe."""

from collections import deque

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath,
                         QPen, QPolygonF)
from PyQt5.QtWidgets import QWidget

from .. import theme
from ..config import Settings
from ..model import WheelGeometry


class ProfileChart(QWidget):
    """Profil déroulé sur 360° (repère roue) : voile en haut, saut en bas.

    Hachures = zones pas encore mesurées ; bande verte = tolérance ;
    pointillés = profil prévu après corrections ; triangles = actions.
    Courbe pleine = profil filtré par le modèle mécanique ; trait fin pâle =
    mesure brute (l'écart entre les deux : bruit, soudure, chocs).
    Chaque rayon a son trait vertical (numéro en bas) et chaque marqueur
    ArUco sa ligne verticale (étiquette en haut).
    """

    def __init__(self, geom: WheelGeometry, settings: Settings, parent=None):
        super().__init__(parent)
        self.geom, self.s = geom, settings
        n = geom.n_bins
        self.lat = np.full(n, np.nan)
        self.rad = np.full(n, np.nan)
        self.pred_lat = self.pred_rad = None
        self.cursor: float | None = None
        self.actions: dict[int, float] = {}
        self.markers: dict[int, tuple[float, bool]] = {0: (0.0, True)}
        self.raw = None
        self.tension = None          # écarts relatifs de tension par rayon (NaN = non mesuré)
        self.tension_pred = None     # écarts prévus après corrections
        self.setMinimumHeight(200)

    def set_data(self, lat, rad, pred_lat=None, pred_rad=None, cursor=None, actions=None,
                 markers=None, raw=None, tension=None, tension_pred=None):
        """``markers`` : {ID : (angle repère roue, visible)} des marqueurs de roue connus ;
        ``raw`` : (voile, saut) bruts quand ``lat``/``rad`` sont filtrés."""
        if markers:
            self.markers = markers
        self.raw = raw
        n = self.geom.n_spokes
        ok = lambda a: a is not None and len(a) == n and np.isfinite(a).any()  # noqa: E731
        self.tension = tension if ok(tension) else None
        self.tension_pred = tension_pred if ok(tension_pred) else None
        self.lat, self.rad = lat, rad
        self.pred_lat, self.pred_rad = pred_lat, pred_rad
        self.cursor = cursor
        self.actions = actions or {}
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        left, right, top, bottom = 46, 10, 34, 24
        w = self.width() - left - right
        gap = 12
        avail = self.height() - top - bottom
        has_t = self.tension is not None
        if has_t:                             # troisième couloir : tensions des rayons
            lane_h = (avail - 2 * gap) * 0.34
            t_h = avail - 2 * gap - 2 * lane_h
        else:
            lane_h = (avail - gap) / 2
        lanes = [
            (QRectF(left, top, w, lane_h), "VOILE", self.lat, self.pred_lat,
             self.s.lat_tolerance_mm, theme.ACCENT),
            (QRectF(left, top + lane_h + gap, w, lane_h), "SAUT", self.rad, self.pred_rad,
             self.s.rad_tolerance_mm, "#c79bff"),
        ]
        xs = lambda phi: left + w * (phi / 360.0)  # noqa: E731
        # sens des écarts (conventions de model.py) : écrits dans chaque couloir
        ways = (("▲ vers la DROITE", "▼ vers la GAUCHE"),
                ("▲ bosse, vers l'EXTÉRIEUR", "▼ creux, vers le MOYEU"))
        for k, (rect, name, data, pred, tol, color) in enumerate(lanes):
            raw = None if self.raw is None else self.raw[k]
            self._lane(p, rect, name, data, pred, tol, QColor(color), xs, raw, ways[k])
        if has_t:
            t_rect = QRectF(left, top + 2 * (lane_h + gap), w, t_h)
            self._tension_lane(p, t_rect, xs)
            lanes.append((t_rect,))

        # rayons : trait vertical sur les deux couloirs + numéro dessous
        p.setFont(theme.num_font(10, QFont.Normal))
        base = self.height() - bottom
        every = 1 if w / self.geom.n_spokes >= 22 else 2
        for i, a in enumerate(self.geom.spoke_angles_deg()):
            x = xs(a)
            side_col = theme.LEFT if self.geom.side_of(i) < 0 else theme.RIGHT
            p.setPen(QPen(theme.qc(side_col, 34), 1))
            for rect, *_ in lanes:
                p.drawLine(QPointF(x, rect.top() + 2), QPointF(x, rect.bottom() - 2))
            p.setPen(QPen(theme.qc(side_col, 200), 1))
            p.drawLine(QPointF(x, base + 2), QPointF(x, base + 6))
            if i % every == 0:
                p.drawText(QRectF(x - 12, base + 6, 24, 14), Qt.AlignCenter, self.geom.label(i))

        # marqueurs ArUco : ligne verticale pointillée + étiquette en haut
        p.setFont(theme.font(9, QFont.Bold))
        for mid, (off, seen) in sorted(self.markers.items()):
            x = xs(off % 360)
            col = QColor(theme.ACCENT if seen else theme.TEXT_FAINT)
            line = QColor(col)
            line.setAlpha(120)
            p.setPen(QPen(line, 1.2, Qt.DashLine))
            p.drawLine(QPointF(x, top - 4), QPointF(x, base))
            tag = QRectF(min(max(x - 17, 2), self.width() - 36), 1, 34, 15)
            fill = QColor(col)
            fill.setAlpha(40)
            p.setPen(QPen(col, 1))
            p.setBrush(fill)
            p.drawRoundedRect(tag, 5, 5)
            p.setPen(col)
            p.drawText(tag, Qt.AlignCenter, f"ID {mid}")

        # actions sur la ligne voile
        lane = lanes[0][0]
        for i, t in self.actions.items():
            x = xs(self.geom.spoke_angles_deg()[i])
            col = QColor(theme.TIGHTEN if t > 0 else theme.LOOSEN)
            y = 24
            tri = [QPointF(x - 5, y + 4), QPointF(x + 5, y + 4), QPointF(x, y - 4)] if t > 0 else \
                  [QPointF(x - 5, y - 4), QPointF(x + 5, y - 4), QPointF(x, y + 4)]
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawPolygon(QPolygonF(tri))

        # curseur = angle sous les capteurs
        if self.cursor is not None:
            x = xs(self.cursor)
            p.setPen(QPen(theme.qc("#ffffff", 200), 1.2))
            p.drawLine(QPointF(x, top), QPointF(x, self.height() - bottom))
            p.setBrush(QColor("#ffffff"))
            p.setPen(Qt.NoPen)
            p.drawPolygon(QPolygonF([QPointF(x - 5, top), QPointF(x + 5, top), QPointF(x, top + 6)]))

    def _lane(self, p, rect, name, data, pred, tol, color, xs, raw=None, ways=None):
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.SURFACE_2))
        p.drawRoundedRect(rect, 8, 8)
        both = data if raw is None else np.concatenate([data, raw])
        finite = np.abs(both[np.isfinite(both)])
        vmax = max(tol * 1.6, float(finite.max()) * 1.15 if finite.size else 0)
        ys = lambda v: rect.center().y() - (v / vmax) * rect.height() / 2 * 0.92  # noqa: E731

        # zones non mesurées
        missing = ~np.isfinite(data)
        if missing.any():
            hatch = QBrush(theme.qc("#ffffff", 14), Qt.BDiagPattern)
            bw = self.geom.bin_width_deg
            for b in np.flatnonzero(missing):
                p.fillRect(QRectF(xs(b * bw), rect.top(), xs(bw) - xs(0) + 0.6, rect.height()), hatch)

        # tolérance et zéro
        band = QRectF(rect.left(), ys(tol / 2), rect.width(), ys(-tol / 2) - ys(tol / 2))
        p.fillRect(band, theme.qc(theme.TIGHTEN, 22))
        p.setPen(QPen(theme.qc("#ffffff", 30), 1, Qt.DashLine))
        p.drawLine(QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y()))

        # axe Y
        p.setFont(theme.num_font(10, QFont.Normal))
        p.setPen(QColor(theme.TEXT_FAINT))
        for v in (vmax * 0.85, 0.0, -vmax * 0.85):
            p.drawText(QRectF(0, ys(v) - 7, rect.left() - 8, 14), Qt.AlignRight | Qt.AlignVCenter,
                       theme.fr(v, 1, signed=v != 0))
        p.setPen(color)
        p.setFont(theme.font(10, QFont.Bold, spacing=1.3))
        p.drawText(QRectF(rect.left() + 10, rect.top() + 6, 300, 14), Qt.AlignLeft,
                   name + "  ·  mm" + ("  ·  filtré (mesure brute en pâle)" if raw is not None else ""))

        if ways:                                  # sens : en haut / en bas, à droite du couloir
            p.setFont(theme.font(10, QFont.Bold))
            p.setPen(theme.qc("#ffffff", 150))
            p.drawText(QRectF(rect.right() - 260, rect.top() + 5, 250, 14),
                       Qt.AlignRight | Qt.AlignVCenter, ways[0])
            p.drawText(QRectF(rect.right() - 260, rect.bottom() - 19, 250, 14),
                       Qt.AlignRight | Qt.AlignVCenter, ways[1])

        phi = self.geom.bin_centers_deg()
        if raw is not None:                       # mesure brute, pâle
            faint = QColor(color)
            faint.setAlpha(80)
            p.setPen(QPen(faint, 1))
            p.setBrush(Qt.NoBrush)
            for seg in self._runs(np.isfinite(raw)):
                path = QPainterPath(QPointF(xs(phi[seg[0]]), ys(raw[seg[0]])))
                for b in seg[1:]:
                    path.lineTo(xs(phi[b]), ys(raw[b]))
                p.drawPath(path)

        # courbe (filtrée) en segments continus + remplissage
        for seg in self._runs(np.isfinite(data)):
            pts = [QPointF(xs(phi[b]), ys(data[b])) for b in seg]
            path = QPainterPath(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            area = QPainterPath(path)
            area.lineTo(pts[-1].x(), rect.center().y())
            area.lineTo(pts[0].x(), rect.center().y())
            area.closeSubpath()
            grad = QLinearGradient(0, rect.top(), 0, rect.bottom())
            c1 = QColor(color)
            c1.setAlpha(70)
            c2 = QColor(color)
            c2.setAlpha(8)
            grad.setColorAt(0, c1)
            grad.setColorAt(0.5, c2)
            grad.setColorAt(1, c1)
            p.setPen(Qt.NoPen)
            p.setBrush(grad)
            p.drawPath(area)
            p.setPen(QPen(color, 2))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

        if pred is not None:
            p.setPen(QPen(theme.qc("#ffffff", 170), 1.4, Qt.DashLine))
            for seg in self._runs(np.isfinite(pred)):
                path = QPainterPath(QPointF(xs(phi[seg[0]]), ys(pred[seg[0]])))
                for b in seg[1:]:
                    path.lineTo(xs(phi[b]), ys(pred[b]))
                p.drawPath(path)

    def _tension_lane(self, p, rect, xs):
        """Écart de tension de chaque rayon (barre à sa position), prévu après en pointillés."""
        tol = self.s.tension_tolerance
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(theme.SURFACE_2))
        p.drawRoundedRect(rect, 8, 8)
        vals = [a for a in (self.tension, self.tension_pred) if a is not None]
        finite = np.abs(np.concatenate(vals)[np.isfinite(np.concatenate(vals))])
        vmax = max(tol * 1.6, float(finite.max()) * 1.15 if finite.size else 0)
        ys = lambda v: rect.center().y() - (v / vmax) * rect.height() / 2 * 0.9  # noqa: E731
        band = QRectF(rect.left(), ys(tol), rect.width(), ys(-tol) - ys(tol))
        p.fillRect(band, theme.qc(theme.TIGHTEN, 22))
        p.setPen(QPen(theme.qc("#ffffff", 30), 1, Qt.DashLine))
        p.drawLine(QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y()))
        p.setFont(theme.num_font(10, QFont.Normal))
        p.setPen(QColor(theme.TEXT_FAINT))
        for v in (tol, -tol):
            p.drawText(QRectF(0, ys(v) - 7, rect.left() - 8, 14), Qt.AlignRight | Qt.AlignVCenter,
                       f"{v * 100:+.0f}%")
        title = "TENSION  ·  % / moyenne du côté" +             ("  ·  prévu après en pointillés" if self.tension_pred is not None else "")
        bw = max(3.0, rect.width() / self.geom.n_spokes * 0.45)
        y0 = rect.center().y()
        for i, a in enumerate(self.geom.spoke_angles_deg()):
            x = xs(a)
            d = self.tension[i]
            if np.isfinite(d):
                y = ys(d)
                p.setPen(Qt.NoPen)
                p.setBrush(theme.tension_color(d, tol, 235))
                p.drawRect(QRectF(x - bw / 2, min(y, y0), bw, abs(y - y0)))
            if self.tension_pred is not None and np.isfinite(self.tension_pred[i]):
                yp = ys(self.tension_pred[i])
                p.setPen(QPen(theme.qc("#ffffff", 200), 1.6, Qt.DashLine))
                p.drawLine(QPointF(x - bw * 0.9, yp), QPointF(x + bw * 0.9, yp))
        # titre par-dessus les barres, sur un fond pour rester lisible
        p.setFont(theme.font(10, QFont.Bold, spacing=1.3))
        tw = p.fontMetrics().horizontalAdvance(title)
        tag = QRectF(rect.left() + 6, rect.top() + 3, tw + 10, 16)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.qc(theme.SURFACE_2, 225))
        p.drawRoundedRect(tag, 4, 4)
        p.setPen(QColor(theme.TAUT))
        p.drawText(tag, Qt.AlignCenter, title)

    @staticmethod
    def _runs(mask: np.ndarray):
        """Indices des suites consécutives de True."""
        runs, cur = [], []
        for i, m in enumerate(mask):
            if m:
                cur.append(i)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        return [r for r in runs if len(r) > 1]


class SensorTile(QWidget):
    """Valeur brute d'un capteur + mini-courbe des dernières secondes."""

    def __init__(self, name: str, color: str, parent=None):
        super().__init__(parent)
        self.name, self.color = name, QColor(color)
        self.history = deque(maxlen=150)
        self.setMinimumSize(96, 92)

    def push(self, value: float) -> None:
        self.history.append(value)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(theme.BORDER), 1))
        p.setBrush(QColor(theme.SURFACE_2))
        p.drawRoundedRect(r, 12, 12)
        p.setPen(Qt.NoPen)
        p.setBrush(self.color)
        p.drawRoundedRect(QRectF(12, 14, 3, 12), 1.5, 1.5)
        p.setPen(QColor(theme.TEXT_DIM))
        p.setFont(theme.font(10, QFont.DemiBold, spacing=1.2))
        p.drawText(QRectF(20, 12, r.width() - 24, 16), Qt.AlignLeft | Qt.AlignVCenter,
                   self.name.upper())
        v = self.history[-1] if self.history else float("nan")
        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.num_font(22))
        txt = theme.fr(v, 2) if self.history else "—"
        p.drawText(QRectF(12, 30, r.width() - 16, 28), Qt.AlignLeft | Qt.AlignVCenter, txt)
        tw = p.fontMetrics().horizontalAdvance(txt)
        p.setFont(theme.font(11))
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(16 + tw, 36, 40, 20), Qt.AlignLeft | Qt.AlignVCenter, "mm")

        if len(self.history) > 2:
            h = np.array(self.history)
            lo, hi = h.min(), h.max()
            span = max(hi - lo, 0.3)
            mid = (hi + lo) / 2
            box = QRectF(10, 62, r.width() - 20, r.height() - 70)
            pts = [QPointF(box.left() + box.width() * i / (len(h) - 1),
                           box.center().y() - (val - mid) / span * box.height())
                   for i, val in enumerate(h)]
            path = QPainterPath(pts[0])
            for q in pts[1:]:
                path.lineTo(q)
            c = QColor(self.color)
            c.setAlpha(210)
            p.setPen(QPen(c, 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

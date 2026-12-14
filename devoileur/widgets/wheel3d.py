"""Vue 3D temps réel du voile et du saut.

Rendu « fil de fer » perspective fait à la main avec QPainter (aucune
dépendance OpenGL, fonctionne partout, capture d'écran triviale) :

* la jante déformée est dessinée avec les écarts **exagérés** (×20 à ×100),
  colorée bleu ↔ ambre selon le voile, et reliée au cercle idéal par un
  ruban translucide qui matérialise l'écart ;
* les rayons partent des deux brides du moyeu ; ceux à corriger sont
  surlignés (vert = serrer, rose = desserrer) ;
* les trois capteurs restent fixes, la roue tourne avec l'angle mesuré ;
* les marqueurs ArUco sont représentés : ID 0 sur le rayon 01, les autres à
  leur angle appris (grisés quand ils ne sont pas vus).

Les primitives sont triées par profondeur (algorithme du peintre).
Souris : glisser = orbite, molette = zoom, double-clic = vue par défaut.
"""

import math

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF,
                         QRadialGradient)
from PyQt5.QtWidgets import QWidget

from .. import theme
from ..model import WheelGeometry

DEFAULT_YAW, DEFAULT_PITCH = 52.0, 16.0


class Wheel3DView(QWidget):
    def __init__(self, geom: WheelGeometry, parent=None):
        super().__init__(parent)
        self.geom = geom
        self.yaw, self.pitch, self.zoom = DEFAULT_YAW, DEFAULT_PITCH, 1.0
        self.exaggeration = 50.0
        self.rot_deg = 0.0
        self.lat = np.full(geom.n_bins, np.nan)
        self.rad = np.full(geom.n_bins, np.nan)
        self.actions: dict[int, float] = {}
        self.done: set[int] = set()
        self.current: int | None = None
        self.markers: dict[int, tuple[float, bool]] = {0: (0.0, True)}
        self.color_scale_mm = 1.0
        self.tension: np.ndarray | None = None    # écarts relatifs de tension (NaN = non mesuré)
        self.tension_tol = 0.15
        self._drag = None
        self.setMinimumSize(420, 300)
        self.setCursor(Qt.OpenHandCursor)

    # --- API ------------------------------------------------------------------
    def set_state(self, rot_deg, lat, rad, actions=None, done=None, current=None, markers=None,
                  tension=None, tension_tol=0.15):
        """``markers`` : {ID : (angle repère roue, visible)} des marqueurs de roue connus ;
        ``tension`` : écart relatif de tension de chaque rayon (NaN = non mesuré), ou None."""
        self.tension, self.tension_tol = tension, tension_tol
        if markers:
            self.markers = markers
        self.rot_deg = rot_deg
        self.lat, self.rad = lat, rad
        self.actions = actions or {}
        self.done = done or set()
        self.current = current
        finite = np.abs(lat[np.isfinite(lat)])
        self.color_scale_mm = max(0.6, float(finite.max()) if finite.size else 0.6)
        self.update()

    def set_exaggeration(self, value: float) -> None:
        self.exaggeration = value
        self.update()

    # --- Souris -----------------------------------------------------------------
    def mousePressEvent(self, e):
        self._drag = e.pos()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, _):
        self._drag = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            d = e.pos() - self._drag
            self._drag = e.pos()
            self.yaw += d.x() * 0.4
            self.pitch = max(-80.0, min(80.0, self.pitch + d.y() * 0.4))
            self.update()

    def wheelEvent(self, e):
        self.zoom = max(0.5, min(3.0, self.zoom * 1.0015 ** e.angleDelta().y()))
        self.update()

    def mouseDoubleClickEvent(self, _):
        self.yaw, self.pitch, self.zoom = DEFAULT_YAW, DEFAULT_PITCH, 1.0
        self.update()

    # --- Projection ---------------------------------------------------------------
    def _setup_camera(self):
        R = self.geom.rim_radius_mm
        self._dist = R * 4.2
        self._f = 0.34 * min(self.width(), self.height()) * self._dist / R * self.zoom
        self._cx, self._cy = self.width() / 2, self.height() / 2 + 4
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        self._cyaw, self._syaw, self._cp, self._sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)

    def _project(self, pts: np.ndarray):
        """(N,3) monde → (N,2) écran, profondeur (grand = proche), échelle."""
        x = pts[:, 0] * self._cyaw + pts[:, 2] * self._syaw
        z = -pts[:, 0] * self._syaw + pts[:, 2] * self._cyaw
        y = pts[:, 1] * self._cp - z * self._sp
        z2 = pts[:, 1] * self._sp + z * self._cp
        s = self._f / (self._dist - z2)
        return np.c_[self._cx + x * s, self._cy - y * s], z2, s

    # --- Rendu --------------------------------------------------------------------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bg = QRadialGradient(w / 2, h * 0.45, max(w, h) * 0.7)
        bg.setColorAt(0, QColor("#161b26"))
        bg.setColorAt(1, QColor(theme.SURFACE))
        p.fillRect(self.rect(), bg)
        self._setup_camera()

        g = self.geom
        R, ex = g.rim_radius_mm, self.exaggeration
        self._draw_floor(p, R)

        prims = []  # (profondeur, type, données)
        phi = g.bin_centers_deg()
        a = np.radians(phi + self.rot_deg)
        covered = np.isfinite(self.lat) & np.isfinite(self.rad)
        lat = np.nan_to_num(self.lat)
        rad = np.nan_to_num(self.rad)
        deformed = np.c_[(R + rad * ex) * np.cos(a), (R + rad * ex) * np.sin(a), lat * ex]
        ideal = np.c_[R * np.cos(a), R * np.sin(a), np.zeros_like(a)]
        pd, dd, sd = self._project(deformed)
        pi, di, _ = self._project(ideal)
        # cercle idéal (fantôme) : un seul tracé, derrière tout le reste
        p.setPen(QPen(theme.qc("#ffffff", 26), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawPolygon(QPolygonF([self._pt(v) for v in pi]))
        # jante déformée, échantillonnée 1 case sur 2 (90 segments) pour la fluidité
        idx = np.arange(0, g.n_bins, 2)
        m = len(idx)
        smean = sd.mean()
        for j in range(m):
            b, c = idx[j], idx[(j + 1) % m]
            depth = (dd[b] + dd[c]) / 2
            if covered[b] and covered[c]:
                col = theme.diverging((lat[b] + lat[c]) / 2, self.color_scale_mm)
                ribbon = QColor(col)
                ribbon.setAlpha(55)
                prims.append((depth - 0.5, "poly", ([pi[b], pi[c], pd[c], pd[b]], ribbon)))
                prims.append((depth, "line", (pd[b], pd[c], col, 3.4 * sd[b] / smean)))
            else:
                prims.append((depth, "line", (pi[b], pi[c], theme.qc(theme.TEXT_FAINT, 120), 2.0)))

        # rayons et moyeu
        sides = g.spoke_sides()
        sa = g.spoke_angles_deg()
        for i in range(g.n_spokes):
            ang = math.radians(sa[i] + self.rot_deg)
            b = g.bin_index(sa[i])
            zf = g.flange_left_mm if sides[i] < 0 else g.flange_right_mm
            hub = (g.flange_radius_mm * math.cos(ang), g.flange_radius_mm * math.sin(ang), zf)
            rr = R + rad[b] * ex
            rim = (rr * math.cos(ang), rr * math.sin(ang), lat[b] * ex)
            (ph, pr), dep, _ = self._project(np.array([hub, rim]))
            depth = dep.mean()
            if i in self.actions and i not in self.done:
                col = QColor(theme.TIGHTEN if self.actions[i] > 0 else theme.LOOSEN)
                width = 3.0 if i == self.current else 2.2
                if i == self.current:
                    glow = QColor(col)
                    glow.setAlpha(70)
                    prims.append((depth - 0.1, "line", (ph, pr, glow, 9.0)))
            elif self._has_tension(i):
                d = float(self.tension[i])
                col = theme.tension_color(d, self.tension_tol)
                width = 1.3 + 1.7 * min(abs(d) / (2 * self.tension_tol), 1.0)
            else:
                col = theme.qc("#8590a6", 150 if sides[i] < 0 else 110)
                width = 1.2
            prims.append((depth, "line", (ph, pr, col, width)))
        for zf in (g.flange_left_mm, g.flange_right_mm):
            ring = np.linspace(0, 2 * math.pi, 25)
            pts = np.c_[g.flange_radius_mm * np.cos(ring), g.flange_radius_mm * np.sin(ring),
                        np.full_like(ring, zf)]
            pp, dp, _ = self._project(pts)
            for k in range(24):
                prims.append(((dp[k] + dp[k + 1]) / 2, "line",
                              (pp[k], pp[k + 1], theme.qc("#aab3c5", 200), 2.2)))
        (pa, pb), dep, _ = self._project(np.array([[0, 0, -70.0], [0, 0, 55.0]]))
        prims.append((dep.mean(), "line", (pa, pb, theme.qc("#c0c7d4", 220), 4.0)))

        # marqueurs ArUco, posés SUR leur rayon (à 60 % du rayon de jante) : même angle et
        # même profondeur que le rayon, qui part de la bride de son côté (gauche ou droite)
        for mid, (off, seen) in self.markers.items():
            ang = math.radians(self.rot_deg + off)
            b = g.bin_index(off)
            spoke = g.spoke_at(off)
            zf = g.flange_left_mm if g.side_of(spoke) < 0 else g.flange_right_mm
            t = (0.6 * R - g.flange_radius_mm) / (R + rad[b] * ex - g.flange_radius_mm)
            mk = np.array([[0.6 * R * math.cos(ang), 0.6 * R * math.sin(ang),
                            zf * (1 - t) + lat[b] * ex * t]])
            pm, dm, sm = self._project(mk)
            prims.append((dm[0] + 1, "marker", (pm[0], sm[0], mid, seen, g.side_of(spoke))))

        # capteurs fixes + faisceaux vers la jante
        s_ang = math.radians(g.sensor_angle_deg)
        b_s = g.bin_index((g.sensor_angle_deg - self.rot_deg) % 360)
        rim_s = np.array([(R + rad[b_s] * ex) * math.cos(s_ang),
                          (R + rad[b_s] * ex) * math.sin(s_ang), lat[b_s] * ex])
        u = np.array([math.cos(s_ang), math.sin(s_ang), 0.0])
        sensors = {
            "G": (R * u + np.array([0, 0, -85.0]), theme.LEFT),
            "D": (R * u + np.array([0, 0, 85.0]), theme.RIGHT),
            "S": ((R + 80) * u, theme.ACCENT),
        }
        bracket = np.array([R * u + [0, 0, -85.0], (R + 80) * u + [0, 0, -85.0],
                            (R + 80) * u + [0, 0, 85.0], R * u + [0, 0, 85.0]])
        pbk, dbk, _ = self._project(bracket)
        for k in range(3):
            prims.append(((dbk[k] + dbk[k + 1]) / 2, "line",
                          (pbk[k], pbk[k + 1], theme.qc("#3a4358", 255), 3.0)))
        for name, (pos, color) in sensors.items():
            target = rim_s.copy()
            if name != "S":
                target[2] += -6 if name == "G" else 6
            (ps, pt), dep, sc = self._project(np.array([pos, target]))
            prims.append((dep.mean(), "beam", (ps, pt, QColor(color))))
            prims.append((dep[0] + 2, "sensor", (ps, QColor(color), name, sc[0])))

        prims.sort(key=lambda t: t[0])
        for _, kind, data in prims:
            getattr(self, "_draw_" + kind)(p, *data)

        self._draw_labels(p, R, rad, lat, ex)
        self._draw_hud(p)

    # --- primitives ---------------------------------------------------------------
    @staticmethod
    def _pt(v) -> QPointF:
        return QPointF(float(v[0]), float(v[1]))

    def _draw_line(self, p, a, b, color, width):
        pen = QPen(color, width)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawLine(self._pt(a), self._pt(b))

    def _draw_poly(self, p, pts, color):
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawPolygon(QPolygonF([self._pt(v) for v in pts]))

    def _draw_beam(self, p, a, b, color):
        color = QColor(color)
        color.setAlpha(150)
        pen = QPen(color, 1.4, Qt.DashLine)
        p.setPen(pen)
        p.drawLine(self._pt(a), self._pt(b))
        p.setPen(Qt.NoPen)
        color.setAlpha(200)
        p.setBrush(color)
        p.drawEllipse(self._pt(b), 3.2, 3.2)

    def _draw_sensor(self, p, pos, color, name, scale):
        s = 11 * scale / (self._f / self._dist)
        c = self._pt(pos)
        glow = QRadialGradient(c, s * 2.2)
        glow.setColorAt(0, QColor(color.red(), color.green(), color.blue(), 90))
        glow.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(c, s * 2.2, s * 2.2)
        p.setBrush(QColor("#0f141d"))
        p.setPen(QPen(color, 1.6))
        p.drawRoundedRect(QRectF(c.x() - s, c.y() - s, 2 * s, 2 * s), 4, 4)
        p.setPen(color)
        p.setFont(theme.font(max(9, s * 0.95), QFont.Bold))
        p.drawText(QRectF(c.x() - s, c.y() - s, 2 * s, 2 * s), Qt.AlignCenter, name)

    def _draw_marker(self, p, pos, scale, mid=0, seen=True, side=-1):
        s = (9 if mid == 0 else 7) * scale / (self._f / self._dist)
        c = self._pt(pos)
        p.setPen(QPen(QColor(theme.ACCENT if seen else theme.TEXT_FAINT), 1.5))
        p.setBrush(QColor("#f4f4ef") if seen else QColor("#8b8f98"))
        p.drawRect(QRectF(c.x() - s, c.y() - s, 2 * s, 2 * s))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#111"))
        q = s * 0.5
        for dx, dy in ((-1, -1), (1, 0), (0, 1), (-1, 1)):
            p.drawRect(QRectF(c.x() + dx * q - q / 2, c.y() + dy * q - q / 2, q, q))
        col = QColor(theme.LEFT if side < 0 else theme.RIGHT)
        if not seen:
            col.setAlpha(120)
        p.setPen(col)
        p.setFont(theme.font(9, QFont.Bold))
        p.drawText(QRectF(c.x() + s + 2, c.y() - s - 12, 60, 14), Qt.AlignLeft,
                   f"ID {mid} · {'G' if side < 0 else 'D'}")

    def _draw_floor(self, p, R):
        y0 = -R * 1.22
        lines = []
        for x in np.linspace(-1.6 * R, 1.6 * R, 17):
            lines.append(([x, y0, -1.0 * R], [x, y0, 1.0 * R]))
        for z in np.linspace(-1.0 * R, 1.0 * R, 11):
            lines.append(([-1.6 * R, y0, z], [1.6 * R, y0, z]))
        for a, b in lines:
            (pa, pb), _, _ = self._project(np.array([a, b]))
            p.setPen(QPen(theme.qc("#5c6b88", 26), 1))
            p.drawLine(self._pt(pa), self._pt(pb))

    def _draw_labels(self, p, R, rad, lat, ex):
        """Étiquettes des rayons à corriger + rayon 01 (repère)."""
        g = self.geom
        p.setFont(theme.num_font(11))
        for i in sorted(set(self.actions) | {0}):
            ang = math.radians(g.spoke_angles_deg()[i] + self.rot_deg)
            b = g.bin_index(g.spoke_angles_deg()[i])
            rr = R * 1.13 + rad[b] * ex
            (pt,), _, _ = self._project(np.array([[rr * math.cos(ang), rr * math.sin(ang),
                                                   lat[b] * ex]]))
            if i in self.actions:
                col = QColor(theme.TIGHTEN if self.actions[i] > 0 else theme.LOOSEN)
                if i in self.done:
                    col = QColor(theme.TEXT_FAINT)
            else:
                col = QColor(theme.ACCENT)
            r = QRectF(pt[0] - 15, pt[1] - 10, 30, 20)
            fill = QColor(col)
            fill.setAlpha(40 if i != self.current else 110)
            p.setPen(QPen(col, 1.2))
            p.setBrush(fill)
            p.drawRoundedRect(r, 7, 7)
            p.setPen(QColor(theme.TEXT) if i == self.current else col)
            p.drawText(r, Qt.AlignCenter, g.label(i))

    def _has_tension(self, i: int) -> bool:
        t = self.tension
        return t is not None and len(t) == self.geom.n_spokes and bool(np.isfinite(t[i]))

    def _draw_hud(self, p):
        w, h = self.width(), self.height()
        if self.tension is not None and np.isfinite(self.tension).any():
            # légende des tensions (couleur des rayons)
            tb = QRectF(18, h - 78, 170, 7)
            g2 = QLinearGradient(tb.topLeft(), tb.topRight())
            for x, v in ((0, -2), (0.5, 0), (1, 2)):
                g2.setColorAt(x, theme.tension_color(v * self.tension_tol, self.tension_tol, 255))
            p.setPen(Qt.NoPen)
            p.setBrush(g2)
            p.drawRoundedRect(tb, 3.5, 3.5)
            p.setFont(theme.font(10, QFont.DemiBold, spacing=0.8))
            p.setPen(QColor(theme.TEXT_DIM))
            tl = f"{self.tension_tol * 200:.0f} %"
            p.drawText(QRectF(18, h - 98, 170, 16), Qt.AlignLeft, f"◂ MOU  {tl}")
            p.drawText(QRectF(18, h - 98, 170, 16), Qt.AlignRight, f"{tl}  TENDU ▸")
        # légende de couleur
        bar = QRectF(18, h - 30, 170, 7)
        grad = QLinearGradient(bar.topLeft(), bar.topRight())
        grad.setColorAt(0, QColor(theme.LEFT))
        grad.setColorAt(0.5, QColor(theme.NEUTRAL_RIM))
        grad.setColorAt(1, QColor(theme.RIGHT))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(bar, 3.5, 3.5)
        p.setFont(theme.font(10, QFont.DemiBold, spacing=0.8))
        p.setPen(QColor(theme.TEXT_DIM))
        m = theme.fr(self.color_scale_mm, 1)
        p.drawText(QRectF(18, h - 50, 170, 16), Qt.AlignLeft, f"◂ GAUCHE  {m}")
        p.drawText(QRectF(18, h - 50, 170, 16), Qt.AlignRight, f"{m}  DROITE ▸")
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(w - 330, h - 34, 312, 16), Qt.AlignRight,
                   "glisser : orbite  ·  molette : zoom  ·  double-clic : vue initiale")

"""Vue des capteurs : coupe de la jante dans le U des capteurs, **à l'échelle**.

On regarde la jante dans l'axe du pneu, là où elle passe dans le support des
capteurs (en bas de la roue) : capteur gauche à gauche, capteur droit à
droite, capteur de saut en dessous — les trois forment un U.

* **Le U des capteurs est fixe** à l'écran, comme sur le banc (78 mm entre
  les faces G et D par défaut) ; c'est la jante qui se place dedans d'après
  les distances mesurées : flanc gauche à g de G, flanc droit à d de D, face
  extérieure à s de S. Tout est en millimètres réels.
* **Largeur** : écart G-D − g − d. Elle peut varier le long de la jante
  (jonction, notamment) : on affiche la largeur courante et son étendue sur
  le dernier tour. Un écart constant à la largeur nominale trahit plutôt un
  décalage de mesure des capteurs latéraux.
* Signal **filtré** : médiane glissante (élimine les mesures aberrantes des
  VL6180X) puis moyenne exponentielle. Fonctionne roue arrêtée.
* Bande du bas : voile et saut des dernières secondes, avec le **numéro des
  rayons** au moment où ils passent sous les capteurs.
"""

import time
from collections import deque

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QWidget

from .. import theme

HISTORY = 600          # échantillons gardés (~12 s à 50 Hz)
MEDIAN = 9             # médiane glissante (échantillons)
ALPHA = 0.08           # puis moyenne exponentielle (≈ 0,25 s à 50 Hz)
SLOW = 0.03            # lissage supplémentaire des chiffres affichés
REPAINT_S = 0.08       # ≈ 12 images/s : assez pour suivre, sans scintiller
NICE = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
HOP_COLOR = "#c79bff"


class SensorPlanView(QWidget):
    """Coupe de la jante sous les capteurs, mise à jour à chaque mesure."""

    def __init__(self, gap_mm: float = 78.0, rim_width_mm: float = 36.0, parent=None):
        super().__init__(parent)
        self.gap_mm, self.rim_width_mm = gap_mm, rim_width_mm
        self.setMinimumSize(420, 300)
        self._raw = deque(maxlen=MEDIAN)          # (g, d, s) bruts pour la médiane
        self._ema = None
        self.g = deque(maxlen=HISTORY)            # valeurs filtrées
        self.d = deque(maxlen=HISTORY)
        self.s = deque(maxlen=HISTORY)
        self._turning = deque(maxlen=HISTORY)     # (centrage, saut, g + d) mesurés roue en rotation
        self.n_total = 0                          # échantillons reçus depuis le début
        self.passages: deque = deque(maxlen=64)   # (n_total, n° affiché, côté)
        self._last_spoke = None
        self.raw_ok = True
        self.spoke_label: str | None = None
        self.spoke_side: int | None = None        # −1 gauche, +1 droite
        self.action: str | None = None
        self.effect: str | None = None
        self.action_color = QColor(theme.ACCENT)
        self.tol_lat = 0.5
        self.tol_rad = 0.6
        self._scales: dict[str, float] = {}       # échelles : ne font que grandir, par paliers
        self._shown = None                        # chiffres affichés (lissés)
        self._painted = 0.0

    # ------------------------------------------------------------------
    def push(self, left: float, right: float, hop: float, spoke=None, turning: bool = True) -> None:
        """Une mesure brute (distances en mm) ; ``spoke`` = (n° affiché, côté) du
        rayon face aux capteurs, ou None entre deux rayons ; ``turning`` : la roue
        tourne (la position moyenne de référence n'est apprise qu'en rotation)."""
        if min(left, right) <= 0:
            return
        self._raw.append((left, right, hop))
        med = np.median(np.asarray(self._raw), axis=0)
        self._ema = med if self._ema is None else self._ema + ALPHA * (med - self._ema)
        g, d, s = self._ema
        self.g.append(g)
        self.d.append(d)
        self.s.append(s)
        if turning:
            self._turning.append(((g - d) / 2, s, g + d))
        self.n_total += 1
        if spoke is not None and spoke[0] != self._last_spoke:
            self.passages.append((self.n_total, spoke[0], spoke[1]))
        self._last_spoke = spoke[0] if spoke is not None else self._last_spoke

    def set_context(self, raw_ok: bool, spoke_label=None, spoke_side=None, action=None,
                    effect=None, action_color=None, tol_lat=None, tol_rad=None) -> None:
        self.raw_ok = raw_ok
        self.spoke_label, self.spoke_side = spoke_label, spoke_side
        self.action, self.effect = action, effect
        if action_color is not None:
            self.action_color = QColor(action_color)
        if tol_lat is not None:
            self.tol_lat, self.tol_rad = tol_lat, tol_rad
        now = time.monotonic()
        if now - self._painted >= REPAINT_S:
            self._painted = now
            self.update()

    def _scale(self, name: str, need: float, floor: float) -> float:
        """Échelle stable : palier « rond », ne grandit que si le signal déborde
        franchement (jamais de rétrécissement pendant la session)."""
        cur = self._scales.get(name, 0.0)
        if need > cur * 1.05 or cur == 0.0:
            cur = next((v for v in NICE if v >= max(need, floor)), NICE[-1])
            self._scales[name] = cur
        return cur

    # ------------------------------------------------------------------
    def _values(self):
        g, d, s = (np.asarray(x, float) for x in (self.g, self.d, self.s))
        center = (g - d) / 2                       # + = vers la droite
        # référence = position moyenne sur ~un tour de roue en rotation ; figée à l'arrêt
        # pour qu'on voie la jante bouger quand on tourne un écrou
        if len(self._turning) >= 50:
            ref_c, ref_s, ref_w = np.mean(np.asarray(self._turning), axis=0)
        else:
            ref_c, ref_s, ref_w = center.mean(), s.mean(), (g + d).mean()
        lat = center - ref_c                       # voile / position moyenne
        hop = -(s - ref_s)                         # + = bosse vers l'extérieur
        wid = -((g + d) - ref_w)                   # + = jante plus large qu'en moyenne
        return float(ref_c), lat, hop, wid

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        if not self.raw_ok:
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(self.rect(), Qt.AlignCenter,
                       "Vue capteurs indisponible :\nle firmware n'envoie pas les distances brutes g / d / s.")
            return
        if len(self.g) < 3:
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(self.rect(), Qt.AlignCenter, "En attente des capteurs…")
            return
        c_mean, lat, hop, wid = self._values()
        now = np.array([c_mean, lat[-1], hop[-1], wid[-1]])
        self._shown = now if self._shown is None else self._shown + SLOW * 3 * (now - self._shown)
        c_mean, l_now, h_now, self._w_now = (float(v) for v in self._shown)

        info_w = min(280, W * 0.32)
        strip_h = max(110, H * 0.32)
        area = QRectF(12, 8, W - info_w - 24, H - strip_h - 16)
        strip = QRectF(12, H - strip_h, W - 24, strip_h - 4)
        self._draw_section(p, area, lat, hop, l_now, h_now)
        self._draw_values(p, QRectF(W - info_w - 6, 8, info_w, area.height()), c_mean, l_now, h_now)
        self._draw_strip(p, strip, lat, hop)

    # --- coupe ------------------------------------------------------------
    def _draw_section(self, p, area, lat, hop, l_now, h_now):
        g, d, sv = float(self.g[-1]), float(self.d[-1]), float(self.s[-1])
        gap, rw = self.gap_mm, self.rim_width_mm
        rh = 0.55 * rw                                  # hauteur de la coupe de jante (dessin)
        s_ref = float(np.mean(self.s))
        # repère en mm lié au banc : milieu des faces G-D en x = 0, face du capteur de
        # saut en y = 0, moyeu vers le haut. Le U est fixe, la jante bouge dedans.
        y_gd = s_ref + rh / 2                           # hauteur des capteurs G/D (fixe)
        x_l, x_r = -gap / 2 + g, gap / 2 - d            # flancs de la jante mesurés
        depth = 10 * np.ceil((s_ref + rh + 14) / 10)    # cadrage stable (par 10 mm)
        x_lo, x_hi = -gap / 2 - 22, gap / 2 + 22
        y_lo, y_hi = -14, depth
        top = area.top() + 42                           # place pour le rayon / la consigne
        k = min(area.width() / (x_hi - x_lo), (area.bottom() - 26 - top) / (y_hi - y_lo))
        ox = area.center().x()
        oy = top + y_hi * k

        def pt(x, y):
            return QPointF(ox + x * k, oy - y * k)

        def rect(x0, y0, x1, y1):
            return QRectF(pt(min(x0, x1), max(y0, y1)), pt(max(x0, x1), min(y0, y1)))

        # U des capteurs (support fixe)
        th = 5.0
        arm = y_gd + 9
        p.setPen(QPen(theme.qc("#ffffff", 70), 1.2))
        p.setBrush(theme.qc("#ffffff", 14))
        path = QPainterPath(pt(-gap / 2 - th - 4, arm))
        for x, y in ((-gap / 2 - th - 4, -th - 4), (gap / 2 + th + 4, -th - 4),
                     (gap / 2 + th + 4, arm), (gap / 2 + th, arm),
                     (gap / 2 + th, -th), (-gap / 2 - th, -th), (-gap / 2 - th, arm)):
            path.lineTo(pt(x, y))
        path.closeSubpath()
        p.drawPath(path)

        def sensor(r, color, label, where):
            p.setPen(QPen(QColor(color), 1.5))
            p.setBrush(theme.qc(color, 70))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor(color))
            p.setFont(theme.font(11, QFont.Bold))
            box = {"left": QRectF(r.left() - 34, r.center().y() - 8, 22, 16),
                   "right": QRectF(r.right() + 12, r.center().y() - 8, 22, 16)}[where]
            p.drawText(box, Qt.AlignCenter, label)

        sensor(rect(-gap / 2 - th, y_gd - 6, -gap / 2, y_gd + 6), theme.LEFT, "G", "left")
        sensor(rect(gap / 2, y_gd - 6, gap / 2 + th, y_gd + 6), theme.RIGHT, "D", "right")
        sensor(rect(-6, -th, 6, 0), HOP_COLOR, "S", "right")

        # axe du banc (milieu G-D) : repère du centrage
        p.setPen(QPen(theme.qc("#ffffff", 35), 1, Qt.DotLine))
        p.drawLine(pt(0, 0), pt(0, y_hi - 2))

        # jante : coupe en U ouvert vers le capteur de saut, à sa place mesurée
        ok = abs(l_now) <= self.tol_lat / 2
        col = theme.NEUTRAL_RIM if ok else theme.LOOSEN
        wall = 2.5
        y0, y1 = sv, sv + rh
        path = QPainterPath(pt(x_l, y0))
        for x, y in ((x_l, y1), (x_r, y1), (x_r, y0), (x_r - wall, y0),
                     (x_r - wall, y1 - wall), (x_l + wall, y1 - wall), (x_l + wall, y0)):
            path.lineTo(pt(x, y))
        path.closeSubpath()
        p.setPen(QPen(QColor(col), 1.4))
        p.setBrush(theme.qc(col, 70))
        p.drawPath(path)
        xm = (x_l + x_r) / 2
        p.setPen(QPen(theme.qc("#ffffff", 60), 1.2))
        p.drawLine(pt(xm, y1), pt(xm, y_hi - 2))       # départ du rayon
        p.setFont(theme.font(9))
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(pt(xm + 2, y_hi).x(), pt(0, y_hi).y(), 80, 14), Qt.AlignLeft | Qt.AlignVCenter,
                   "▲ moyeu")

        # distances mesurées : face du capteur → jante
        p.setFont(theme.num_font(11))
        for a_, b_, val, color in ((pt(-gap / 2, y_gd), pt(x_l, y_gd), g, theme.LEFT),
                                   (pt(gap / 2, y_gd), pt(x_r, y_gd), d, theme.RIGHT),
                                   (pt(0, 0), pt(0, y0), sv, HOP_COLOR)):
            p.setPen(QPen(theme.qc(color, 150), 1.2, Qt.DashLine))
            p.drawLine(a_, b_)
            p.setPen(QColor(color))
            if a_.y() == b_.y():
                p.drawText(QRectF(min(a_.x(), b_.x()) - 10, a_.y() - 18, abs(a_.x() - b_.x()) + 20, 14),
                           Qt.AlignCenter, theme.fr(val, 1))
            else:
                p.drawText(QRectF(a_.x() + 6, (a_.y() + b_.y()) / 2 - 7, 60, 14),
                           Qt.AlignLeft | Qt.AlignVCenter, theme.fr(val, 1))

        # cote : écart des capteurs
        yc = -th - 4
        p.setPen(QPen(theme.qc("#ffffff", 50), 1))
        p.drawLine(pt(-gap / 2, yc - 3), pt(gap / 2, yc - 3))
        p.setFont(theme.font(9))
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(pt(-gap / 2, 0).x(), pt(0, yc - 3).y() + 1, gap * k, 13), Qt.AlignCenter,
                   f"{theme.fr(gap, 0)} mm entre G et D")

        # largeur : courante, étendue sur le dernier tour, écart à la nominale
        width = gap - g - d
        txt = f"largeur {theme.fr(width, 1)} mm"
        if len(self._turning) >= 50:
            w = gap - np.asarray(self._turning)[:, 2]
            txt += f" (sur le tour {theme.fr(float(w.min()), 1)} à {theme.fr(float(w.max()), 1)})"
            mean_w = float(w.mean())
        else:
            mean_w = width
        off = mean_w - rw
        p.setFont(theme.font(10, QFont.DemiBold))
        if abs(off) > 2.0:
            p.setPen(QColor(theme.WARN))
            txt += f" · nominale {theme.fr(rw, 0)} : écart {theme.fr(off, 1, signed=True)} mm"
        else:
            p.setPen(QColor(theme.TEXT_DIM))
            txt += f" · nominale {theme.fr(rw, 0)}"
        p.drawText(QRectF(area.left(), area.bottom() - 16, area.width(), 14), Qt.AlignCenter, txt)

        # rayon face aux capteurs et consigne
        if self.spoke_label:
            side = self.spoke_side or 0
            p.setPen(self.action_color if self.action else QColor(theme.LEFT if side < 0 else theme.RIGHT))
            p.setFont(theme.font(13, QFont.Bold))
            p.drawText(QRectF(area.left(), area.top(), area.width(), 18), Qt.AlignLeft,
                       f"Rayon {self.spoke_label} ({'gauche' if side < 0 else 'droite'})")
        if self.action:
            p.setPen(self.action_color)
            p.setFont(theme.font(11, QFont.DemiBold))
            p.drawText(QRectF(area.left(), area.top() + 20, area.width(), 16), Qt.AlignLeft,
                       self.action + ("  ·  " + self.effect if self.effect else ""))

    # --- valeurs -----------------------------------------------------------
    def _draw_values(self, p, box, c_mean, l_now, h_now):
        y = box.top() + 4
        way = lambda v, pos, neg: "au milieu" if abs(v) < 0.05 else (pos if v > 0 else neg)  # noqa: E731

        def big(title, value, sub, color):
            nonlocal y
            p.setFont(theme.font(10, QFont.DemiBold, spacing=1.2))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(box.left(), y, box.width(), 14), Qt.AlignLeft, title.upper())
            p.setFont(theme.num_font(26))
            p.setPen(QColor(color))
            p.drawText(QRectF(box.left(), y + 12, box.width(), 34), Qt.AlignLeft | Qt.AlignVCenter, value)
            tw = p.fontMetrics().horizontalAdvance(value)
            p.setFont(theme.font(11))
            p.setPen(QColor(theme.TEXT_FAINT))
            p.drawText(QRectF(box.left() + tw + 6, y + 22, 40, 20), Qt.AlignLeft | Qt.AlignVCenter, "mm")
            p.setFont(theme.font(11, QFont.DemiBold))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(box.left(), y + 46, box.width(), 16), Qt.AlignLeft, sub)
            y += max(70, (box.height() - 8) / 3)

        big("Centrage (milieu des capteurs)", theme.fr(abs(c_mean), 2),
            way(c_mean, "→ jante décalée vers la DROITE", "← jante décalée vers la GAUCHE"),
            theme.TIGHTEN if abs(c_mean) < 0.5 else theme.WARN)
        big("Voile ici", theme.fr(l_now, 2, signed=True),
            way(l_now, "→ vers la droite", "← vers la gauche"),
            theme.TIGHTEN if abs(l_now) <= self.tol_lat / 2 else theme.LOOSEN)
        big("Saut ici", theme.fr(h_now, 2, signed=True),
            way(h_now, "▲ bosse, vers l'extérieur", "▼ creux, vers le moyeu"),
            theme.TIGHTEN if abs(h_now) <= self.tol_rad / 2 else theme.LOOSEN)

    # --- bande des dernières secondes ----------------------------------------
    def _draw_strip(self, p, strip, lat, hop):
        n = len(lat)
        left = strip.left() + 40
        w = strip.width() - 50
        top = strip.top() + 14
        gap = 8
        lane_h = (strip.bottom() - 16 - top - gap) / 2
        xs = lambda i: left + w * (HISTORY - n + i) / (HISTORY - 1)  # noqa: E731

        # passages de rayons : trait vertical + numéro (couleur du côté)
        first = self.n_total - n
        p.setFont(theme.num_font(10))
        for at, label, side in self.passages:
            i = at - 1 - first
            if i < 0:
                continue
            x = xs(i)
            col = QColor(theme.LEFT if side < 0 else theme.RIGHT)
            line = QColor(col)
            line.setAlpha(70)
            p.setPen(QPen(line, 1))
            p.drawLine(QPointF(x, top), QPointF(x, strip.bottom() - 14))
            p.setPen(col)
            p.drawText(QRectF(x - 14, strip.bottom() - 14, 28, 12), Qt.AlignCenter, label)
        p.setFont(theme.font(9))
        p.setPen(QColor(theme.TEXT_FAINT))
        p.drawText(QRectF(strip.left(), strip.top() - 2, strip.width(), 14), Qt.AlignLeft,
                   "Dernières secondes (filtré) · rayons au passage sous les capteurs : "
                   "bleu = gauche, orange = droite")

        for k, (data, tol, name, color, up, down) in enumerate((
                (lat, self.tol_lat, "VOILE", theme.ACCENT, "▲ droite", "▼ gauche"),
                (hop, self.tol_rad, "SAUT", HOP_COLOR, "▲ bosse", "▼ creux"))):
            r = QRectF(left, top + k * (lane_h + gap), w, lane_h)
            p.setPen(Qt.NoPen)
            p.setBrush(theme.qc("#ffffff", 8))
            p.drawRoundedRect(r, 6, 6)
            vmax = self._scale("strip" + name, float(np.percentile(np.abs(data), 99)) * 1.1, tol)
            ys = lambda v: r.center().y() - v / vmax * r.height() / 2 * 0.9  # noqa: E731
            p.fillRect(QRectF(r.left(), ys(tol / 2), r.width(), ys(-tol / 2) - ys(tol / 2)),
                       theme.qc(theme.TIGHTEN, 22))
            p.setPen(QPen(theme.qc("#ffffff", 35), 1, Qt.DashLine))
            p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
            p.setFont(theme.num_font(9, QFont.Normal))
            p.setPen(QColor(theme.TEXT_FAINT))
            for v in (vmax * 0.8, -vmax * 0.8):
                p.drawText(QRectF(strip.left(), ys(v) - 6, 36, 12), Qt.AlignRight | Qt.AlignVCenter,
                           theme.fr(v, 1, signed=True))
            p.setFont(theme.font(9, QFont.Bold, spacing=1.2))
            p.setPen(QColor(color))
            p.drawText(QRectF(r.left() + 6, r.top() + 2, 80, 12), Qt.AlignLeft, name)
            p.setFont(theme.font(9, QFont.Bold))
            p.setPen(theme.qc("#ffffff", 120))
            p.drawText(QRectF(r.right() - 90, r.top() + 2, 84, 12), Qt.AlignRight, up)
            p.drawText(QRectF(r.right() - 90, r.bottom() - 14, 84, 12), Qt.AlignRight, down)
            path = QPainterPath(QPointF(xs(0), ys(data[0])))
            for i in range(1, n):
                path.lineTo(xs(i), ys(data[i]))
            p.setPen(QPen(QColor(color), 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)

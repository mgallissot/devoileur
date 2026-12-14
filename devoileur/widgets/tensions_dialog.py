"""Fenêtre « Tensions » : mesure au son, guidée rayon par rayon.

La fenêtre désigne le rayon à pincer (01, puis 02, 03…). Chaque note
entendue lui est attribuée, avec un retour immédiat : fréquence, netteté du
son, accord avec les notes précédentes du même rayon, et confiance sur sa
tension. Dès que le rayon est validé (au moins deux notes concordantes), on
passe tout seul au suivant. Les barres montrent l'écart de tension de chaque
rayon à la moyenne de son côté ; un clic sur une barre choisit ce rayon.
"""

from __future__ import annotations

import time

import numpy as np
from PyQt5.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QPainter, QPen
from PyQt5.QtWidgets import (QCheckBox, QDialog, QFrame, QLabel, QProgressBar, QPushButton,
                             QVBoxLayout, QWidget)

from .. import theme
from .common import hbox

SNR_MIN = 12.0          # signal/bruit en dessous duquel la note n'est pas gardée
SNR_GOOD = 100.0        # au-dessus : son net
ADVANCE_S = 1.5         # délai avant de passer au rayon suivant


class TensionBars(QWidget):
    """Écart de tension par rayon (n° 01, 02… de gauche à droite), couleur = côté."""

    clicked = pyqtSignal(int)          # index interne du rayon cliqué

    def __init__(self, geom, tol: float):
        super().__init__()
        self.geom, self.tol = geom, tol
        self.dev = np.full(geom.n_spokes, np.nan)
        self.valid = np.zeros(geom.n_spokes, bool)
        self.target: int | None = None
        self.setMinimumHeight(220)
        self.setCursor(Qt.PointingHandCursor)

    LEFT_M, BOTTOM_M, TOP_M = 44, 26, 10

    def set_state(self, dev: np.ndarray, valid: np.ndarray, target: int | None) -> None:
        self.dev, self.valid, self.target = dev, valid, target
        self.update()

    def mousePressEvent(self, e):
        n = self.geom.n_spokes
        bw = (self.width() - self.LEFT_M) / n
        k = int((e.x() - self.LEFT_M) // bw)
        if 0 <= k < n:
            self.clicked.emit(self.geom.index_of_label(k + 1))

    def paintEvent(self, _):
        g = self.geom
        n = g.n_spokes
        if len(self.dev) != n:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        left, bottom, top = self.LEFT_M, self.BOTTOM_M, self.TOP_M
        plot_h = h - bottom - top
        fin = np.isfinite(self.dev)
        vmax = max(2 * self.tol, float(np.max(np.abs(self.dev[fin]))) * 1.1 if fin.any() else 0)
        y0 = top + plot_h / 2
        scale = plot_h / 2 / vmax
        p.fillRect(QRectF(left, y0 - self.tol * scale, w - left, 2 * self.tol * scale),
                   theme.qc(theme.TIGHTEN, 28))
        p.setPen(QPen(theme.qc(theme.TEXT_FAINT), 1))
        p.drawLine(left, int(y0), w, int(y0))
        p.setFont(theme.font(9))
        for v in (self.tol, -self.tol):
            p.drawText(QRectF(0, y0 - v * scale - 8, left - 6, 16), Qt.AlignRight | Qt.AlignVCenter,
                       f"{v * 100:+.0f} %")
        bw = (w - left) / n
        for k in range(n):
            i = g.index_of_label(k + 1)
            x = left + k * bw
            col = theme.LEFT if g.side_of(i) < 0 else theme.RIGHT
            if i == self.target:
                p.fillRect(QRectF(x, top, bw, plot_h), theme.qc(theme.ACCENT, 45))
            d = self.dev[i]
            if np.isfinite(d):
                y = y0 - d * scale
                # rayon pas encore validé : barre pâle
                p.fillRect(QRectF(x + bw * 0.18, min(y, y0), bw * 0.64, abs(y - y0)),
                           theme.qc(col, 235 if self.valid[i] else 90))
                if abs(d) > self.tol:
                    p.setPen(QPen(theme.qc(theme.WARN), 2))
                    p.drawLine(int(x + bw * 0.1), int(y), int(x + bw * 0.9), int(y))
            else:
                p.setPen(QPen(theme.qc(theme.TEXT_FAINT, 120), 1))
                p.drawLine(int(x + bw * 0.3), int(y0), int(x + bw * 0.7), int(y0))
            if n <= 40 or k % 2 == 0:
                p.setPen(theme.qc(theme.ACCENT if i == self.target else
                                  (theme.TEXT_DIM if self.valid[i] else theme.TEXT_FAINT)))
                p.drawText(QRectF(x - 4, h - bottom + 4, bw + 8, 16), Qt.AlignCenter, g.label(i))


def _panel() -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setStyleSheet(f"QFrame {{ background: {theme.SURFACE_2}; border: 1px solid {theme.BORDER};"
                    f" border-radius: 10px; }} QLabel {{ border: none; }}")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 10, 14, 10)
    lay.setSpacing(4)
    return f, lay


class TensionsDialog(QDialog):
    REFRESH_MS = 100

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        st = window.settings
        self.target = 0                  # index interne du rayon à pincer (01 au départ)
        self.feedback = ("", theme.TEXT_DIM)
        self._advance_at: float | None = None
        self.setWindowTitle("Tensions des rayons (au son)")
        self.setStyleSheet(f"QDialog {{ background: {theme.SURFACE}; }}"
                           f"QProgressBar {{ background: {theme.SURFACE_3}; border: none; border-radius: 4px; }}"
                           f"QProgressBar::chunk {{ background: {theme.ACCENT}; border-radius: 4px; }}")
        self.setMinimumSize(860, 720)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        intro = QLabel(
            "Pincez le rayon indiqué (ongle ou tournevis) entre la jante et le premier croisement, "
            "toujours au même endroit, <b>10 fois</b> (un clic par note entendue). La note la plus "
            "plausible — celle sur laquelle le plus de notes s'accordent — est retenue, puis on passe "
            "au suivant. Numéros dans le <b>sens horaire vu depuis "
            "la caméra</b>, 01 = rayon de l'ID 0. Un clic sur une barre choisit un autre rayon.")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {theme.TEXT_DIM};")
        lay.addWidget(intro)

        self.mic_label = QLabel()
        self.level = QProgressBar()
        self.level.setRange(0, 40)
        self.level.setTextVisible(False)
        self.level.setFixedHeight(8)
        self.level.setFixedWidth(160)
        self.chk_sound = QCheckBox("Bips")
        self.chk_voice = QCheckBox("Voix (annonce le rayon suivant)")
        for c in (self.chk_sound, self.chk_voice):
            c.setChecked(True)
            c.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.chk_sound.toggled.connect(self._sound_options)
        self.chk_voice.toggled.connect(self._sound_options)
        lay.addLayout(hbox(self.mic_label, None, self.chk_sound, self.chk_voice,
                           QLabel("niveau"), self.level, spacing=10))

        # --- rayon à pincer + retour de la dernière note + confiance
        tgt, tl = _panel()
        cap = QLabel("RAYON À PINCER")
        cap.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 11px;")
        self.target_label = QLabel()
        self.target_label.setFont(theme.num_font(34))
        self.target_side = QLabel()
        self.target_where = QLabel()
        self.target_where.setStyleSheet(f"color: {theme.TEXT_DIM};")
        for w_ in (cap, self.target_label, self.target_side, self.target_where):
            tl.addWidget(w_)
        tl.addStretch(1)
        tgt.setFixedWidth(210)

        fb, fl = _panel()
        cap2 = QLabel("DERNIÈRE NOTE ENTENDUE")
        cap2.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 11px;")
        self.fb_label = QLabel()
        self.fb_label.setFont(theme.font(15, QFont.DemiBold))
        self.fb_label.setWordWrap(True)
        cap3 = QLabel("CONFIANCE SUR CE RAYON")
        cap3.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 11px; padding-top: 8px;")
        self.conf_label = QLabel()
        self.conf_label.setFont(theme.font(14, QFont.DemiBold))
        self.conf_label.setWordWrap(True)
        self.notes_label = QLabel()
        self.notes_label.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.notes_label.setWordWrap(True)
        for w_ in (cap2, self.fb_label, cap3, self.conf_label, self.notes_label):
            fl.addWidget(w_)
        fl.addStretch(1)
        lay.addLayout(hbox(tgt, fb, spacing=12))

        self.bars = TensionBars(window.geom, st.tension_tolerance)
        self.bars.clicked.connect(self.select)
        lay.addWidget(self.bars, 1)
        self.summary = QLabel()
        lay.addWidget(self.summary)

        prev = QPushButton("◀ Précédent")
        nxt = QPushButton("Suivant ▶")
        again = QPushButton("Effacer ce rayon")
        clear = QPushButton("Tout effacer")
        self.btn_plan = QPushButton("Recalculer les corrections")
        self.btn_plan.setToolTip("Refait le plan de corrections avec ces tensions\n"
                                 "(d'après la dernière cartographie).")
        for b in (prev, nxt, again, clear, self.btn_plan):
            b.setObjectName("Ghost")
        prev.clicked.connect(lambda: self.select(self._step(-1)))
        nxt.clicked.connect(lambda: self.select(self._step(+1)))
        again.clicked.connect(self._clear_target)
        clear.clicked.connect(self._clear_all)
        self.btn_plan.clicked.connect(self.win.recompute_plan)
        close = QPushButton("Fermer")
        close.setObjectName("Primary")
        close.setMinimumHeight(36)
        close.clicked.connect(self.close)
        lay.addLayout(hbox(prev, nxt, again, clear, None, self.btn_plan, close, spacing=10))

        self.select(self._first_unvalidated(0), announce=False)
        self._announce_target()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(self.REFRESH_MS)
        self.refresh()

    # --- navigation ------------------------------------------------------------------
    def _label_no(self, i: int) -> int:
        return (-i) % self.win.geom.n_spokes + 1

    def _step(self, k: int) -> int:
        g = self.win.geom
        return g.index_of_label((self._label_no(self.target) - 1 + k) % g.n_spokes + 1)

    def _first_unvalidated(self, start: int) -> int:
        """Premier rayon non validé à partir de ``start`` (ordre des numéros affichés)."""
        g, t = self.win.geom, self.win.tensions
        i = start
        for _ in range(g.n_spokes):
            s = t.stats(i)
            if s is None or not s.validated:
                return i
            i = g.index_of_label(self._label_no(i) % g.n_spokes + 1)
        return start

    def select(self, spoke: int, announce: bool = True) -> None:
        changed = spoke % self.win.geom.n_spokes != self.target
        self.target = spoke % self.win.geom.n_spokes
        self._advance_at = None
        self._dispersed_said = False
        self.feedback = ("Pincez le rayon.", theme.TEXT_DIM)
        if announce and changed:
            self._announce_target()
        self.refresh()

    # --- sons ------------------------------------------------------------------------
    @property
    def _sound(self):
        return self.win.announcer

    def _sound_options(self) -> None:
        if self._sound is not None:
            self._sound.enabled = self.chk_sound.isChecked() or self.chk_voice.isChecked()
            self._sound.voice_enabled = self.chk_voice.isChecked()

    def _beep(self, name: str) -> None:
        if self._sound is not None and self.chk_sound.isChecked():
            self._sound.beep(name)

    def _say(self, text: str) -> None:
        if self._sound is not None:
            self._sound.say(text)

    def _announce_target(self) -> None:
        if self.win.geom.count_known:
            self._say(f"Rayon {self._label_no(self.target)}")

    def _clear_target(self) -> None:
        self.win.tensions.clear_spoke(self.target)
        self.select(self.target)

    def _clear_all(self) -> None:
        self.win.tensions.reset()
        self.win.log("Tensions effacées", theme.TEXT_DIM)
        self.select(0)

    # --- une note entendue -------------------------------------------------------------
    def on_pluck(self, pl) -> None:
        w, g = self.win, self.win.geom
        if not g.count_known:
            self.feedback = ("Nombre de rayons pas encore compté : faites d'abord tourner la roue.",
                             theme.WARN)
            self._beep("low")
            return
        if self._advance_at is not None:
            return                    # rayon déjà validé, on est en train de passer au suivant
        if pl.snr < SNR_MIN:
            self.feedback = (f"{pl.freq:.0f} Hz ? son trop faible (signal/bruit {pl.snr:.0f}) : "
                             f"pincez plus franchement", theme.WARN)
            self._beep("low")
            return
        t = w.tensions
        f = t.add(self.target, pl.freq, pl.snr)
        s = t.stats(self.target)
        quality = "son net" if pl.snr >= SNR_GOOD else "son correct"
        txt = (f"Note {s.n} / {t.TARGET_PLUCKS} : {f:.1f} Hz · {quality} (signal/bruit {pl.snr:.0f})"
               f" · {pl.partials} harmoniques")
        col = theme.TIGHTEN if abs(f / s.freq - 1) <= t.AGREE else theme.TEXT_DIM
        if s.n >= 2 and col != theme.TIGHTEN:
            txt += " · isolée (ne compte pas)"
        self.feedback = (txt, col)
        if s.validated:
            self._advance_at = time.perf_counter() + ADVANCE_S
            self._beep("ok")
        else:
            self._beep("tick")
            if s.n >= t.TARGET_PLUCKS and not self._dispersed_said:
                self._dispersed_said = True        # 10 notes mais aucune ne domine
                self._say("Pas de note nette, pincez encore")

    # ----------------------------------------------------------------------------------
    def _confidence(self, s, dev: float) -> tuple[str, str]:
        tol = self.win.settings.tension_tolerance
        if s is None:
            return "Aucune note pour l'instant.", theme.TEXT_FAINT
        t = self.win.tensions
        pct = s.confidence * 100
        if s.validated:
            txt = (f"✓ Retenu : {s.freq:.1f} Hz · {s.agree} notes sur {s.n} concordent "
                   f"({pct:.0f} % de confiance)")
            col = theme.TIGHTEN
        elif s.n < t.TARGET_PLUCKS:
            txt = (f"{s.n} / {t.TARGET_PLUCKS} notes · la plus plausible pour l'instant : "
                   f"{s.freq:.1f} Hz ({s.agree} concordent)")
            col = theme.TEXT
        else:
            txt = (f"Pas de note dominante ({s.agree} sur {s.n} concordent au mieux) : "
                   f"pincez encore, les plus anciennes sont remplacées")
            col = theme.WARN
        if np.isfinite(dev):
            txt += (f"<br><span style='color:{theme.TEXT_DIM}; font-weight:normal'>"
                    f"Par rapport à son côté : {dev * 100:+.0f} % "
                    f"({'dans' if abs(dev) <= tol else 'hors'} tolérance ±{tol * 100:.0f} %)</span>")
        return txt, col

    def refresh(self) -> None:
        w, g, t = self.win, self.win.geom, self.win.tensions
        if self._advance_at is not None and time.perf_counter() >= self._advance_at:
            self._advance_at = None
            nxt = self._first_unvalidated(self._step(+1))
            if t.stats(nxt) is not None and t.stats(nxt).validated:      # plus rien à mesurer
                self._beep("done")
                self._say("Tous les rayons sont mesurés")
            else:
                self.select(nxt)
        mic = w.mic
        if mic is None or mic.error:
            self.mic_label.setText(f"<span style='color:{theme.LOOSEN}'>Micro : "
                                   f"{mic.error if mic else 'non démarré'}</span>")
        else:
            self.mic_label.setText(f"<span style='color:{theme.TEXT_DIM}'>Micro : {mic.name}</span>")
            self.level.setValue(int(np.clip(mic.level, 0, 40)))

        if self.target >= g.n_spokes:
            self.target = 0
        side_left = g.side_of(self.target) < 0
        self.target_label.setText(g.label(self.target) if g.count_known else "—")
        self.target_label.setStyleSheet(f"color: {theme.LEFT if side_left else theme.RIGHT};")
        self.target_side.setText(f"côté {'gauche' if side_left else 'droit'}")
        self.target_side.setStyleSheet(f"color: {theme.LEFT if side_left else theme.RIGHT};")
        cur = w.spoke_under_sensors()
        if cur is None:
            self.target_where.setText("")
        elif cur == self.target:
            self.target_where.setText("✓ face aux capteurs")
        else:
            self.target_where.setText(f"face aux capteurs : rayon {g.label(cur)}")

        self.fb_label.setText(self.feedback[0])
        self.fb_label.setStyleSheet(f"color: {self.feedback[1]};")
        dev = t.deviation(w.tension_rel())
        s = t.stats(self.target)
        txt, col = self._confidence(s, dev[self.target] if len(dev) == g.n_spokes else np.nan)
        self.conf_label.setText(txt)
        self.conf_label.setStyleSheet(f"color: {col};")
        if s is not None:
            ref = s.freq
            self.notes_label.setText("Notes : " + " · ".join(
                (f"<b>{f:.0f}</b>" if abs(f / ref - 1) <= t.AGREE else
                 f"<span style='color:{theme.TEXT_FAINT}'>{f:.0f}</span>")
                for f, _ in t.plucks[self.target]) + " Hz")
        else:
            self.notes_label.setText("")

        valid = np.array([(x := t.stats(i)) is not None and x.validated for i in range(g.n_spokes)])
        self.bars.geom = g
        self.bars.set_state(dev, valid, self.target)
        tol = w.settings.tension_tolerance
        out = int(np.sum(np.abs(dev[np.isfinite(dev)]) > tol))
        summary = f"{int(valid.sum())} / {g.n_spokes} rayons validés · {t.measured} mesurés"
        if t.measured >= 4:
            c = theme.TIGHTEN if out == 0 else theme.WARN
            summary += (f" · écart max <span style='color:{c}'>±{t.spread(dev) * 100:.0f} %</span>"
                        f" · {out} hors tolérance")
        if valid.all():
            summary += f" · <span style='color:{theme.TIGHTEN}'>tous les rayons sont mesurés ✓</span>"
        self.summary.setText(summary)
        self.btn_plan.setEnabled(w.plan is not None)

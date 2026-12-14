"""Fenêtre « Repères » : sur quel rayon est collé chaque marqueur ArUco.

L'opérateur indique le numéro du rayon de chaque marqueur (ID 2, 3, 4) ;
l'ID 0 définit le rayon 01. Pour chaque marqueur on affiche :

* ce que voit la caméra (rayon le plus proche de la mesure) ;
* le côté (bride) qui en découle, d'après le côté du rayon 01 et
  l'alternance gauche / droite — à comparer avec la roue ;
* une alerte si le numéro indiqué ne correspond pas à la mesure.

Fenêtre non modale, rafraîchie en continu : on peut faire tourner la roue
pendant qu'elle est ouverte.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QDialog, QGridLayout, QLabel, QPushButton, QSpinBox,
                             QVBoxLayout)

from .. import theme
from ..model import LEFT_SIDE


class MarkersDialog(QDialog):
    REFRESH_MS = 250

    def __init__(self, window):
        """``window`` : la fenêtre principale (accès à ``bench``, ``geom`` et au côté du rayon 01)."""
        super().__init__(window)
        self.win = window
        self.setWindowTitle("Repères sur les rayons")
        self.setStyleSheet(f"QDialog {{ background: {theme.SURFACE}; }}"
                           f"QSpinBox {{ background: {theme.SURFACE_3}; color: {theme.TEXT};"
                           f" border: 1px solid {theme.BORDER}; border-radius: 6px; padding: 4px 6px; }}")
        self.setMinimumWidth(640)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)
        intro = QLabel(
            "Indiquez le rayon sur lequel est collé chaque marqueur. Les numéros se comptent "
            "<b>dans le sens horaire vu depuis la caméra</b>, à partir du rayon 01 (celui de l'ID 0)."
            "<br>Gauche / droite = côté du capteur <span style='color:%s'>Gauche</span> / "
            "<span style='color:%s'>Droite</span>. Vérifiez sur la roue que chaque marqueur part "
            "bien vers la bride indiquée : sinon le côté du rayon 01 ou un numéro est faux."
            % (theme.LEFT, theme.RIGHT))
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {theme.TEXT_DIM};")
        lay.addWidget(intro)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
        for col, title in enumerate(("Marqueur", "Caméra", "Rayon", "Côté", "État")):
            h = QLabel(title)
            h.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 12px;")
            grid.addWidget(h, 0, col)
        self.rows: dict[int, dict] = {}
        for r, mid in enumerate(sorted(self.win.bench.marker_report()), start=1):
            name = QLabel(f"ID {mid}")
            name.setFont(theme.num_font(15))
            cam = QLabel()
            side = QLabel()
            state = QLabel()
            state.setWordWrap(True)
            row = dict(cam=cam, side=side, state=state)
            if mid == 0:
                grid.addWidget(QLabel("01"), r, 2)
                side = QPushButton()            # le côté du rayon 01 se règle ici
                side.setObjectName("Ghost")
                side.setToolTip("Côté (bride) du rayon 01 : cliquer pour l'inverser.\n"
                                "Inverse toutes les consignes gauche / droite.")
                side.clicked.connect(self._toggle_side)
                row["side"] = side
            else:
                spoke = QSpinBox()
                spoke.setSpecialValueText("auto")
                spoke.setPrefix("")
                spoke.setToolTip("« auto » : rayon le plus proche de la position mesurée")
                spoke.valueChanged.connect(lambda v, m=mid: self._set(m, v))
                row["spin"] = spoke
                grid.addWidget(spoke, r, 2)
            grid.addWidget(name, r, 0)
            grid.addWidget(cam, r, 1)
            grid.addWidget(side, r, 3)
            grid.addWidget(state, r, 4)
            self.rows[mid] = row
        grid.setColumnStretch(4, 1)
        lay.addLayout(grid)

        close = QPushButton("Fermer")
        close.setObjectName("Primary")
        close.setMinimumHeight(36)
        close.clicked.connect(self.close)
        lay.addWidget(close, 0, Qt.AlignRight)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(self.REFRESH_MS)
        self.refresh()

    # ------------------------------------------------------------------
    def _set(self, mid: int, value: int) -> None:
        number = value or None
        self.win.bench.set_marker_spoke(mid, number)
        self.win.log(f"ID {mid} : rayon {number:02d}" if number else f"ID {mid} : rayon automatique",
                     theme.ACCENT)
        self.refresh()

    def _toggle_side(self) -> None:
        self.win._toggle_side()
        self.refresh()

    def _side_text(self, spoke: int | None) -> str:
        if spoke is None or not self.win.geom.count_known and spoke != 0:
            return f"<span style='color:{theme.TEXT_FAINT}'>—</span>"
        left = self.win.geom.side_of(spoke) == LEFT_SIDE
        return (f"<span style='color:{theme.LEFT if left else theme.RIGHT}'>"
                f"{'gauche' if left else 'droite'}</span>")

    def refresh(self) -> None:
        g = self.win.geom
        report = self.win.bench.marker_report()
        for mid, row in self.rows.items():
            m = report.get(mid)
            if m is None:
                continue
            spin = row.get("spin")
            if spin is not None:
                spin.blockSignals(True)
                spin.setMaximum(g.n_spokes)
                if not spin.hasFocus():
                    spin.setValue(m["declared"] or 0)
                spin.blockSignals(False)
            # ce que voit la caméra
            if m["rel"] is None:
                cam = f"<span style='color:{theme.TEXT_FAINT}'>pas encore repéré</span>"
            elif mid == 0:
                cam = "origine"
            elif m["auto"] is None:
                cam = f"{m['rel']:.0f}° (rayons non comptés)"
            else:
                cam = f"rayon {g.label(m['auto'])}"
            row["cam"].setText(cam)
            if mid == 0:
                left = g.first_spoke_left
                row["side"].setText(f"{'gauche' if left else 'droite'}  ⇄")
                row["side"].setStyleSheet(f"color: {theme.LEFT if left else theme.RIGHT};")
            else:
                row["side"].setText(self._side_text(m["spoke"]))
            # état
            vis = "vu" if m["seen"] else "masqué"
            if m["rel"] is None:
                txt, col = "faites tourner la roue avec l'ID 0 visible", theme.TEXT_FAINT
            elif m["declared"] is not None and m["gap"] is not None and abs(m["gap"]) > 0.5:
                n = round(m["gap"])
                txt = (f"⚠ la caméra le voit {abs(n)} rayon{'s' if abs(n) > 1 else ''} plus loin "
                       f"({'sens horaire' if n < 0 else 'sens trigo'}) : numéro ou nombre de rayons faux ?")
                col = theme.WARN
            elif m["declared"] is not None:
                txt, col = f"✓ concorde · {vis}", theme.TIGHTEN
            else:
                txt, col = vis, theme.TEXT_DIM
            row["state"].setText(txt)
            row["state"].setStyleSheet(f"color: {col};")

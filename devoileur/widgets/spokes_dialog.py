"""Fenêtre « Nombre de rayons » : imposer le nombre de rayons à la main.

Par défaut, sur le banc réel, la caméra compte les rayons pendant la
rotation. Quand le comptage hésite (rayons croisés, éclairage, roue peu
contrastée), l'opérateur peut fixer le nombre : il est alors mémorisé dans
le fichier du banc et repris aux lancements suivants, jusqu'au retour en
mode automatique.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout

from .. import theme

PRESETS = (20, 24, 28, 32, 36)


class SpokesDialog(QDialog):
    """Après ``exec_()`` : ``choice`` = nombre imposé, ``None`` = automatique (caméra)."""

    def __init__(self, parent, current: int, manual: bool, camera_estimate: int | None,
                 can_auto: bool):
        super().__init__(parent)
        self.choice: int | None = current
        self.setWindowTitle("Nombre de rayons")
        self.setModal(True)
        self.setMinimumWidth(440)
        self.setStyleSheet(f"QDialog {{ background: {theme.SURFACE}; }}"
                           f"QSpinBox {{ background: {theme.SURFACE_3}; color: {theme.TEXT};"
                           f" border: 1px solid {theme.BORDER}; border-radius: 6px;"
                           f" padding: 6px 8px; font-size: 18px; }}")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(14)

        if manual:
            state = f"Actuellement : <b>{current} rayons</b>, imposé à la main."
        elif camera_estimate is not None:
            state = f"Actuellement : comptage par la caméra (<b>{camera_estimate}</b> rayons vus)."
        else:
            state = "Actuellement : comptage par la caméra (pas encore de résultat)."
        intro = QLabel(state + "<br>Le nombre imposé est mémorisé pour les prochains lancements.")
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.RichText)
        intro.setStyleSheet(f"color: {theme.TEXT_DIM};")
        lay.addWidget(intro)

        self.spin = QSpinBox()
        self.spin.setRange(12, 48)
        self.spin.setSingleStep(2)            # toujours pair : moitié à gauche, moitié à droite
        self.spin.setSuffix(" rayons")
        self.spin.setValue(current)
        lay.addWidget(self.spin)

        presets = QHBoxLayout()
        presets.setSpacing(6)
        for n in PRESETS:
            b = QPushButton(str(n))
            b.setObjectName("Seg")
            b.clicked.connect(lambda _, n=n: self.spin.setValue(n))
            presets.addWidget(b)
        presets.addStretch(1)
        lay.addLayout(presets)

        btns = QHBoxLayout()
        if can_auto:
            auto = QPushButton("Compter avec la caméra")
            auto.setObjectName("Ghost")
            auto.setToolTip("Revenir au comptage automatique pendant la rotation")
            auto.clicked.connect(self._auto)
            btns.addWidget(auto)
        btns.addStretch(1)
        cancel = QPushButton("Annuler")
        cancel.setObjectName("Ghost")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Imposer")
        ok.setObjectName("Primary")
        ok.setDefault(True)
        ok.clicked.connect(self._ok)
        btns.addWidget(cancel)
        btns.addWidget(ok)
        lay.addLayout(btns)

    def _ok(self) -> None:
        n = self.spin.value()
        self.choice = n + (n % 2)            # saisie clavier impaire : arrondi au pair
        self.accept()

    def _auto(self) -> None:
        self.choice = None
        self.accept()

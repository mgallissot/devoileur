"""Fenêtre « Côtés inversés ? » : la jante a bougé latéralement à l'inverse du prévu.

Après une vérification, :meth:`RimModel.diagnose` compare le mouvement mesuré
de la jante au mouvement prévu par les tours appliqués. Un gain de voile
négatif peut venir de côtés gauche / droite inversés (rayon 01 mal réglé)…
ou simplement d'une mesure non concluante : effet prévu trop faible, roue
bougée dans le banc, capteur heurté, tours appliqués différents des consignes.

La fenêtre montre les chiffres, dit si le diagnostic est fiable et propose
un choix explicite (deux boutons nommés, pas un simple Oui / Non).
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .. import theme

# en deçà, l'effet latéral prévu se confond avec le bruit et les défauts propres de la jante
MIN_PRED_LAT_MM = 0.3
MIN_EXPLAINED = 0.5          # part du mouvement mesuré expliquée par les corrections
GAIN_RANGE = (0.3, 3.0)      # |gain| plausible : la jante a bougé à peu près autant que prévu


def reliability(report: dict) -> tuple[bool, list[str]]:
    """(fiable ?, raisons du doute) pour un rapport de :meth:`RimModel.diagnose`."""
    nom = report["nominal"]
    why = []
    if report["pred_lat_pp"] < MIN_PRED_LAT_MM:
        why.append(f"les corrections ne devaient presque pas bouger la jante latéralement "
                   f"({theme.fr(report['pred_lat_pp'], 2)} mm prévus) : le sens mesuré n'est "
                   f"pas significatif")
    if nom["explained"] < MIN_EXPLAINED:
        why.append(f"seuls {nom['explained'] * 100:.0f} % du mouvement mesuré s'expliquent par "
                   f"les tours appliqués")
    g = abs(nom["gain_lat"])
    if not GAIN_RANGE[0] <= g <= GAIN_RANGE[1]:
        why.append(f"la jante a bougé {theme.fr(g, 1)} fois {'plus' if g > 1 else 'moins'} "
                   f"que prévu")
    gr = abs(nom["gain_rad"])
    if gr > GAIN_RANGE[1]:
        why.append(f"le saut a bougé {theme.fr(gr, 1)} fois plus que prévu : quelque chose "
                   f"d'autre que les rayons a déplacé la jante")
    return not why, why


class SidesDialog(QDialog):
    """Renvoie ``Accepted`` si l'opérateur choisit d'inverser le côté du rayon 01."""

    def __init__(self, parent, report: dict, first_spoke_left: bool,
                 lat_pp: tuple[float, float], rad_pp: tuple[float, float], n_spokes_turned: int):
        super().__init__(parent)
        self.setWindowTitle("Côtés gauche / droite inversés ?")
        self.setModal(True)
        self.setMinimumWidth(620)
        self.setStyleSheet(f"QDialog {{ background: {theme.SURFACE}; }}")
        nom = report["nominal"]
        ok, doubts = reliability(report)
        side = "gauche" if first_spoke_left else "droite"
        other = "droite" if first_spoke_left else "gauche"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(14)

        title = QLabel("La jante a bougé latéralement dans le sens <b>inverse</b> du sens prévu.")
        title.setWordWrap(True)
        title.setFont(theme.font(15))
        lay.addWidget(title)

        # --- chiffres ---------------------------------------------------------------------
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        rows = [
            ("Rayons tournés à ce tour", f"{n_spokes_turned}"),
            ("Déplacement latéral prévu (crête à crête)", f"{theme.fr(report['pred_lat_pp'], 2)} mm"),
            ("Déplacement latéral mesuré", f"{theme.fr(report['meas_lat_pp'], 2)} mm"),
            ("Gain voile mesuré / prévu", f"×{theme.fr(nom['gain_lat'], 2)}"
                                          + ("  (négatif = sens inverse)" if nom["gain_lat"] < 0 else "")),
            ("Gain saut mesuré / prévu", f"×{theme.fr(nom['gain_rad'], 2)}"),
            ("Part du mouvement expliquée par les tours", f"{nom['explained'] * 100:.0f} %"),
            ("Voile avant → après", f"{theme.fr(lat_pp[0], 2)} → {theme.fr(lat_pp[1], 2)} mm"),
            ("Saut avant → après", f"{theme.fr(rad_pp[0], 2)} → {theme.fr(rad_pp[1], 2)} mm"),
        ]
        for r, (k, v) in enumerate(rows):
            a, b = QLabel(k), QLabel(v)
            a.setStyleSheet(f"color: {theme.TEXT_DIM};")
            b.setFont(theme.num_font(13))
            grid.addWidget(a, r, 0)
            grid.addWidget(b, r, 1)
        lay.addLayout(grid)

        # --- verdict ----------------------------------------------------------------------
        if ok:
            verdict = ("<b>Diagnostic fiable</b> : la jante a bien bougé d'autant que prévu, "
                       "mais de l'autre côté. Le côté du rayon 01 est très probablement faux.")
            color = theme.WARN
        else:
            verdict = ("<b>Diagnostic peu fiable</b> — ne changez pas le côté sur cette seule "
                       "mesure :<ul style='margin:4px 0 0 -20px'>"
                       + "".join(f"<li>{d}</li>" for d in doubts) + "</ul>"
                       "Causes probables : roue déplacée ou serrée autrement dans le banc entre "
                       "les deux cartographies, capteur heurté, ou tours appliqués différents des "
                       "consignes (clé tournée dans le mauvais sens, mauvais rayon). Refaites un "
                       "tour de corrections ; si l'inversion se confirme, ce sera fiable.")
            color = theme.TEXT
        v = QLabel(verdict)
        v.setWordWrap(True)
        v.setTextFormat(Qt.RichText)
        v.setStyleSheet(f"color: {color}; background: {theme.SURFACE_2}; border: 1px solid "
                        f"{theme.BORDER}; border-radius: 9px; padding: 10px 12px;")
        lay.addWidget(v)

        how = QLabel(f"Réglage actuel : rayon 01 (marqueur ID 0) côté <b>{side}</b>. Pour vérifier "
                     f"sur la roue : le rayon 01 part-il vers la bride du capteur "
                     f"<span style='color:{theme.LEFT}'>Gauche</span> ou "
                     f"<span style='color:{theme.RIGHT}'>Droite</span> ? Changer le côté inverse "
                     f"toutes les consignes gauche / droite.")
        how.setWordWrap(True)
        how.setTextFormat(Qt.RichText)
        how.setStyleSheet(f"color: {theme.TEXT_DIM};")
        lay.addWidget(how)

        # --- choix ------------------------------------------------------------------------
        btns = QHBoxLayout()
        btns.addStretch(1)
        keep = QPushButton(f"Garder le rayon 01 côté {side}")
        swap = QPushButton(f"Passer le rayon 01 côté {other}")
        # bouton mis en avant = choix conseillé
        keep.setObjectName("Ghost" if ok else "Primary")
        swap.setObjectName("Primary" if ok else "Ghost")
        keep.clicked.connect(self.reject)
        swap.clicked.connect(self.accept)
        btns.addWidget(keep)
        btns.addWidget(swap)
        (swap if ok else keep).setDefault(True)
        lay.addLayout(btns)

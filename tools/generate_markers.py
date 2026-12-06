"""Génère la planche imprimable des marqueurs ArUco (PDF A4, à l'échelle exacte).

    python tools/generate_markers.py [sortie.pdf]

* ID 0 : sur un rayon — origine de la roue (rayon 01) ;
* ID 2, 3, 4 : sur d'autres rayons, idéalement tous les ~90° (position libre,
  le logiciel apprend leur décalage) — la roue reste suivie même si l'un est
  masqué par le banc ;
* ID 1 : sur le support des capteurs (position des capteurs).

Les marqueurs sont dessinés en vectoriel (un carré par cellule) : aucun flou
quelle que soit l'imprimante. Imprimer à 100 % / « taille réelle », puis
vérifier la règle de 100 mm.
"""

import sys
from pathlib import Path

import cv2
from PyQt5.QtCore import QMarginsF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPageLayout, QPageSize, QPainter, QPdfWriter, QPen
from PyQt5.QtWidgets import QApplication

DICT = cv2.aruco.DICT_4X4_50   # le même que devoileur/vision.py
CELLS = 6                        # 4×4 bits + bordure noire d'une cellule


def marker_bits(marker_id: int):
    """Matrice CELLS×CELLS de booléens (True = noir)."""
    img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), marker_id, CELLS)
    return img < 128


def main(out: str) -> None:
    app = QApplication.instance() or QApplication([])  # noqa: F841 (polices Qt)
    pdf = QPdfWriter(out)
    pdf.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Portrait,
                                  QMarginsF(0, 0, 0, 0), QPageLayout.Millimeter))
    pdf.setResolution(1200)
    pdf.setTitle("Dévoileur — marqueurs ArUco")
    p = QPainter(pdf)
    mm = pdf.resolution() / 25.4          # unités → millimètres
    p.scale(mm, mm)                        # on dessine désormais en mm

    def text(x, y, w, h, s, size, bold=False, color="#000", align=Qt.AlignLeft | Qt.AlignTop):
        f = QFont("Segoe UI")
        f.setPointSizeF(size)
        f.setBold(bold)
        p.setFont(f)
        p.setPen(QColor(color))
        # les polices sont en points : on les dessine dans un repère non mis à l'échelle
        p.save()
        p.scale(1 / mm, 1 / mm)
        p.drawText(QRectF(x * mm, y * mm, w * mm, h * mm), align | Qt.TextWordWrap, s)
        p.restore()

    def marker(x, y, size, marker_id, label):
        quiet = size / CELLS                   # zone blanche = 1 cellule
        cut = QRectF(x - quiet, y - quiet, size + 2 * quiet, size + 2 * quiet)
        pen = QPen(QColor("#9aa0a6"), 0.2, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRect(cut)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#000"))
        c = size / CELLS
        for r, row in enumerate(marker_bits(marker_id)):
            for k, black in enumerate(row):
                if black:
                    # léger recouvrement pour éviter les liserés blancs entre cellules
                    p.drawRect(QRectF(x + k * c, y + r * c, c + 0.01, c + 0.01))
        text(x - quiet, y + size + quiet + 1, size + 2 * quiet + 20, 8,
             f"ID {marker_id} · {size:g} mm\n{label}", 7, color="#444")

    size = 40.0
    text(15, 12, 180, 10, "Dévoileur — marqueurs ArUco 40 mm (dictionnaire 4x4_50)", 15, bold=True)
    text(15, 21, 180, 26,
         "Imprimer à 100 % (« taille réelle », pas « ajuster à la page ») puis vérifier la règle : "
         "elle doit mesurer exactement 100 mm. Découper sur les pointillés en gardant la marge "
         "blanche, indispensable à la détection. Coller bien à plat (carton rigide fixé au rayon "
         "par un serflex). ID 0 : rayon d'origine. ID 2, 3, 4 : trois autres rayons, environ tous "
         "les 90°, à la même distance du moyeu si possible. ID 1 : support des capteurs.",
         9, color="#333")

    # règle de contrôle 100 mm
    p.setPen(QPen(QColor("#000"), 0.25))
    p.drawLine(QRectF(15, 50, 100, 0).topLeft(), QRectF(15, 50, 100, 0).topRight())
    for i in range(0, 101):
        h = 4 if i % 10 == 0 else (2.5 if i % 5 == 0 else 1.5)
        p.drawLine(QRectF(15 + i, 50, 0, -h).topLeft(), QRectF(15 + i, 50 - h, 0, 0).topLeft())
    text(118, 46, 60, 6, "100 mm", 8)

    jeu = [(0, "roue · ORIGINE (rayon 01)"), (2, "roue"), (3, "roue"),
           (4, "roue"), (1, "support des capteurs")]
    quiet = size / CELLS
    pitch = size + 2 * quiet + 9
    for k, (mid, label) in enumerate(jeu):
        x = 15 + quiet + (k % 3) * pitch
        y = 64 + quiet + (k // 3) * (pitch + 12)
        marker(x, y, size, mid, label)
    text(15, 282, 180, 8, "Les ID 0 à 4 sont tous différents : n'imprimer qu'un exemplaire de "
         "chacun par roue (relancer l'impression pour un second jeu).", 8, color="#666")
    p.end()
    print("écrit :", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path("docs") / "marqueurs_aruco.pdf"))

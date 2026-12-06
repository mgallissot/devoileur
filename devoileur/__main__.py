"""Point d'entrée.

Maquette (tout simulé)::

    python -m devoileur [--phase correction] [--screenshot capture.png]

Banc réel (Arduino + webcam)::

    python -m devoileur --reel [--port COM4] [--camera 0] [--rayons 36]
"""

import argparse
import sys

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication

from . import theme
from .app import MainWindow, Phase
from .model import WheelGeometry


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="devoileur", description="Assistant de dévoilage de roue.")
    parser.add_argument("--reel", action="store_true", help="banc réel : Arduino + webcam")
    parser.add_argument("--port", default="COM4", help="port série de l'Arduino (défaut COM4)")
    parser.add_argument("--camera", type=int, default=0, help="index de la webcam (défaut 0)")
    parser.add_argument("--rayons", type=int, default=None,
                        help="nombre de rayons (sinon détecté pendant la rotation)")
    parser.add_argument("--capteurs-angle", type=float, default=None,
                        help="angle des capteurs dans l'image en degrés (270 = en bas) ; "
                             "sinon donné par le marqueur ID 1")
    parser.add_argument("--rayon-repere", choices=["gauche", "droite"], default="gauche",
                        help="côté (bride) du rayon qui porte le marqueur ID 0")
    parser.add_argument("--seed", type=int, default=7, help="graine de la roue simulée")
    parser.add_argument("--phase", choices=[p.name.lower() for p in Phase][1:5],
                        help="démarre directement à une étape (maquette)")
    parser.add_argument("--screenshot", metavar="PNG",
                        help="enregistre une capture de la fenêtre puis quitte")
    parser.add_argument("--delay", type=float, default=4.0,
                        help="délai avant capture (s), avec --screenshot")
    args = parser.parse_args(argv)

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv[:1])
    app.setFont(theme.font(13))
    app.setStyleSheet(theme.STYLESHEET)

    hardware = None
    geom = WheelGeometry(first_spoke_left=args.rayon_repere == "gauche")
    if args.reel:
        from .hardware import HardwareConfig
        hardware = HardwareConfig(port=args.port, camera=args.camera)
        geom.sensor_angle_deg = 270.0          # capteurs en bas, affiné par le marqueur ID 1
        geom.n_spokes = args.rayons or 36
        geom.count_known = bool(args.rayons)   # sinon : compté par la caméra pendant la rotation
    elif args.rayons:
        geom.n_spokes = args.rayons
    if args.capteurs_angle is not None:
        geom.sensor_angle_deg = args.capteurs_angle
        if hardware is not None:
            hardware.sensor_angle = args.capteurs_angle   # figée : l'ID 1 n'est pas recherché

    win = MainWindow(hardware=hardware, seed=args.seed, geom=geom)
    if args.rayons:
        win.spokes_confirmed = True
    if args.phase:
        win.jump_to(int(Phase[args.phase.upper()]) - 1)
    win.show()

    if args.screenshot:
        def shoot():
            win.grab().save(args.screenshot)
            win.close()
            app.quit()
        QTimer.singleShot(int(args.delay * 1000), shoot)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

"""Point d'entrée.

Maquette (tout simulé)::

    python -m devoileur [--phase correction] [--screenshot capture.png]

Banc réel (Arduino + webcam)::

    python -m devoileur --reel [--port COM4] [--camera 0] [--rayons 36]
                        [--rayon-repere droite] [--jante acier] [--roue avant]
"""

import argparse
import sys

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication

from . import theme
from .app import MainWindow, Phase
from .config import read_bench_file, update_bench_file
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
    parser.add_argument("--rayon-repere", choices=["gauche", "droite"], default=None,
                        help="côté (bride) du rayon qui porte le marqueur ID 0 "
                             "(défaut : dernier choix, modifiable dans l'interface)")
    parser.add_argument("--jante", choices=["acier", "aluminium"], default="acier",
                        help="matériau de la jante (modèle mécanique ; défaut acier)")
    parser.add_argument("--roue", choices=["avant", "arriere"], default="avant",
                        help="avant = brides symétriques ; arriere = roue déportée (défaut avant)")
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
    if args.reel:
        # une seule instance sur le banc : la webcam, le micro et le port série
        # ne peuvent être ouverts que par un programme à la fois
        from PyQt5.QtCore import QLockFile
        from PyQt5.QtWidgets import QMessageBox
        from .config import BENCH_FILE
        BENCH_FILE.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(BENCH_FILE.parent / "banc.lock"))
        lock.setStaleLockTime(0)
        if not lock.tryLock(100):
            QMessageBox.warning(None, "Dévoileur",
                                "Le dévoileur est déjà ouvert sur le banc.\n"
                                "Fermez l'autre fenêtre (webcam, micro et capteurs y sont pris).")
            return 1
    if args.rayon_repere:
        update_bench_file(rayon_repere=args.rayon_repere)
    side = args.rayon_repere or read_bench_file().get("rayon_repere", "gauche")
    geom = WheelGeometry(first_spoke_left=side == "gauche")
    if args.roue == "avant":
        geom.flange_left_mm, geom.flange_right_mm = -35.0, 35.0
    if args.reel:
        from .hardware import HardwareConfig
        hardware = HardwareConfig(port=args.port, camera=args.camera)
        geom.sensor_angle_deg = 270.0          # capteurs en bas, affiné par le marqueur ID 1
        # imposé (--rayons, ou mémorisé depuis la fenêtre « Nombre de rayons »),
        # sinon compté par la caméra pendant la rotation
        n = args.rayons or read_bench_file().get("rayons")
        geom.n_spokes = int(n) if n else 36
        geom.count_known = bool(n)
    elif args.rayons:
        geom.n_spokes = args.rayons
    if args.capteurs_angle is not None:
        geom.sensor_angle_deg = args.capteurs_angle
        if hardware is not None:
            hardware.sensor_angle = args.capteurs_angle   # figée : l'ID 1 n'est pas recherché

    win = MainWindow(hardware=hardware, seed=args.seed, geom=geom, rim=args.jante)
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

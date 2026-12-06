"""Point d'entrée : ``python -m devoileur [--camera N] [--screenshot FICHIER]``."""

import argparse
import sys

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication

from . import theme
from .app import MainWindow, Phase


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="devoileur", description=__doc__)
    parser.add_argument("--camera", type=int, default=None,
                        help="index de la webcam OpenCV (sinon caméra synthétique)")
    parser.add_argument("--seed", type=int, default=7, help="graine de la roue simulée")
    parser.add_argument("--phase", choices=[p.name.lower() for p in Phase][:5],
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
    win = MainWindow(camera_index=args.camera, seed=args.seed)
    if args.phase:
        win.jump_to(int(Phase[args.phase.upper()]))
    win.show()

    if args.screenshot:
        def shoot():
            win.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(int(args.delay * 1000), shoot)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())

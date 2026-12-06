"""Vérifie en direct que chaque capteur VL6180X réagit.

    .venv\Scripts\python tools\capteurs_live.py [COM4]

Affiche 5 fois par seconde la moyenne des ~20 dernières mesures de chaque
capteur (au dixième de mm) et l'écart à la valeur de départ. Passer une carte
devant un capteur, ou pousser la jante sur le côté : la valeur doit bouger
nettement. Ctrl+C pour quitter. (Fermer l'application et le moniteur série
avant : le port ne peut être ouvert qu'une fois.)
"""

import sys
import time
from collections import deque

import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM4"
ser = serial.Serial(port, 115200, timeout=1)
print(f"Connexion à {port} (l'Arduino redémarre)…")
time.sleep(2.5)
ser.reset_input_buffer()

hist = {k: deque(maxlen=20) for k in "gds"}
ref = None
last = time.time()
noms = {"g": "gauche", "d": "droite", "s": "saut"}
try:
    while True:
        line = ser.readline().decode("ascii", "replace").strip()
        if not line.startswith("t:"):
            if line:
                print(line)
            continue
        v = dict(p.split(":") for p in line.split())
        for k in "gds":
            if int(v[k]) >= 0:
                hist[k].append(int(v[k]))
        if time.time() - last >= 0.2 and all(hist.values()):
            last = time.time()
            moy = {k: sum(h) / len(h) for k, h in hist.items()}
            ref = ref or moy
            txt = []
            for k in "gds":
                d = moy[k] - ref[k]
                barre = ("+" if d > 0 else "-") * min(20, int(abs(d) * 4))
                txt.append(f"{noms[k]:>6} {moy[k]:6.1f} mm ({d:+5.1f}) {barre:<20}")
            print("  ".join(txt), flush=True)
except KeyboardInterrupt:
    pass
finally:
    ser.close()

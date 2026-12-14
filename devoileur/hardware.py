"""Banc réel : Arduino (3 × VL6180X) sur port série + webcam OpenCV.

Fils d'exécution
----------------
* :class:`SerialSensors` lit le port série et date chaque ligne reçue.
* :class:`CameraWorker` capture la webcam (1920×1080 si possible), détecte les
  marqueurs ArUco, calibre la roue et compte les rayons, hors du fil de l'IHM.

Formats série acceptés
----------------------
* firmware actuel : ``saut:-0.13 voile:0.06 sautPP:0.13 voilePP:0.06``
  (valeurs déjà lissées par une moyenne exponentielle et remises à zéro) ;
* format brut recommandé : ``g:14.20 d:9.10 s:11.50`` (distances en mm).

Le lissage du firmware actuel retarde la mesure d'environ 0,25 s : on
compense en datant la mesure dans le passé (``sensor_lag_s``).

Calibration automatique
-----------------------
* centre et rayon de la jante : transformée de Hough sur les premières images
  (un clic sur l'image permet de corriger le centre) ;
* position des capteurs : angle du marqueur ID 1 collé sur leur support ;
* angle de la roue : jusqu'à 4 marqueurs sur la roue. L'ID 0 (rayon 01) est
  l'origine ; les décalages des ID 2, 3, 4 (collés n'importe où) sont appris
  automatiquement quand ils sont vus en même temps que l'ID 0. L'angle est
  ensuite la moyenne de tous les marqueurs visibles, interpolé entre deux
  images. Si tout est masqué, :class:`RingOdometry` suit la rotation sur les
  rayons ; l'écart constaté au retour d'un marqueur est réparti sur le
  passage masqué (:class:`AngleTracker`) ;
* nombre de rayons : profil d'intensité sur un anneau proche de la jante,
  accumulé dans le repère de la roue pendant la rotation (le décor s'efface,
  les rayons se renforcent), puis analyse de Fourier.
"""

from __future__ import annotations

import bisect
import math
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np

# Media Foundation répète un avertissement par image manquée : inutile en console
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

from . import theme
from .config import BENCH_FILE, read_bench_file, update_bench_file
from .bench import CameraFrame, Sample
from .model import WheelGeometry, wrap180
from .vision import CameraCalibration, bgr_to_qimage

MARKER_WHEEL = 0                  # origine : sur le rayon 01
WHEEL_MARKERS = (0, 2, 3, 4)      # tous les marqueurs collés sur la roue
MARKER_SENSORS = 1                # sur le support des capteurs
PLAUSIBLE_SPOKES = (20, 24, 28, 32, 36, 40, 48)
DISPLAY_WIDTH = 800   # largeur de l'image affichée (recadrée sur la roue)


class SensorLock:
    """Position des capteurs dans l'image : apprise une fois, puis figée.

    Les capteurs ne bougent pas : dès que l'angle de l'ID 1 est stable
    (``N`` détections à moins de ``MAX_SPREAD_DEG`` de leur moyenne), il est
    figé et l'ID 1 n'est plus du tout utilisé (il peut être masqué, sali ou
    retiré). La valeur est mémorisée dans ``BENCH_FILE`` avec le centre de la
    roue : à la séance suivante, si la caméra n'a pas bougé (centre à moins
    de ``MAX_CENTER_SHIFT`` du rayon de jante), elle est reprise directement.
    """

    N = 30
    MAX_SPREAD_DEG = 0.6
    MAX_CENTER_SHIFT = 0.03

    def __init__(self, path: Path | None = BENCH_FILE, fixed: float | None = None):
        self.path = path
        self.angle: float | None = fixed
        self.locked = fixed is not None
        self.source = "imposée" if self.locked else ""
        self._samples: deque = deque(maxlen=self.N)
        self._saved = None
        if not self.locked and path is not None:
            saved = read_bench_file(path)
            self._saved = saved if "angle" in saved else None

    def calibrated(self, c: CameraCalibration) -> None:
        """Jante trouvée : reprend la position mémorisée si la caméra n'a pas bougé."""
        s = self._saved
        if self.locked or not s:
            return
        shift = math.hypot(c.cx - s["cx"], c.cy - s["cy"]) / c.rim_radius_px
        if shift <= self.MAX_CENTER_SHIFT and abs(c.rim_radius_px / s["r"] - 1) <= self.MAX_CENTER_SHIFT:
            self.angle, self.locked, self.source = float(s["angle"]) % 360, True, "mémorisée"

    def add(self, ang: float, c: CameraCalibration) -> None:
        if self.locked:
            return
        if self.angle is None:
            self.angle = ang
        else:          # provisoire, lissé, en attendant d'être figé
            self.angle = (self.angle + 0.1 * float(wrap180(ang - self.angle))) % 360
        self._samples.append(ang)
        if len(self._samples) == self.N:
            mean = circular_mean(self._samples)
            if np.max(np.abs(wrap180(np.array(self._samples) - mean))) <= self.MAX_SPREAD_DEG:
                self.angle, self.locked, self.source = mean, True, "repérée (ID 1)"
                self._save(c)

    def unlock(self) -> None:
        """Capteurs déplacés : on recherche l'ID 1."""
        self.locked, self.source, self._saved = False, "", None
        self._samples.clear()

    def _save(self, c: CameraCalibration) -> None:
        if self.path is None:
            return
        update_bench_file(self.path, angle=self.angle, cx=float(c.cx), cy=float(c.cy),
                          r=float(c.rim_radius_px))


# ======================================================================
# Capteurs
# ======================================================================
_PAIR = re.compile(r"([A-Za-z]+)\s*:\s*(-?\d+(?:\.\d+)?)")
INVALID = "invalide"


def parse_line(line: str):
    """Ligne série → mesure, :data:`INVALID`, ou ``None`` (message, pas une mesure).

    Une mesure est ``(lat_raw, rad_raw, valeurs affichées, t_arduino_s | None)``.
    Firmware v2 : ``t:<ms> g:<mm> d:<mm> s:<mm>`` (−1 = invalide).
    Firmware v1 : ``saut:… voile:…`` (lissé, sans horodatage).
    """
    v = {k.lower(): float(x) for k, x in _PAIR.findall(line)}
    if {"g", "d", "s"} <= v.keys():
        if min(v["g"], v["d"], v["s"]) < 0:
            return INVALID
        t = v["t"] / 1000.0 if "t" in v else None
        return (v["g"] - v["d"]) / 2, -v["s"], (v["g"], v["d"], v["s"]), t
    if {"voile", "saut"} <= v.keys():
        return v["voile"], -v["saut"], (v["voile"], v["saut"], v.get("voilepp", 0.0)), None
    return None


class ClockSync:
    """Convertit l'horloge de l'Arduino (millis) en horloge du PC.

    Le décalage retenu est le plus petit écart (arrivée PC − heure Arduino)
    sur les ~3 dernières secondes : c'est la ligne qui a traversé l'USB le plus
    vite. La fenêtre glissante suit la dérive entre les deux quartz et un
    redémarrage de l'Arduino.
    """

    def __init__(self, window: int = 300):
        self._cands: deque = deque(maxlen=window)
        self.offset: float | None = None

    def to_pc(self, t_dev: float, t_arrival: float) -> float:
        cand = t_arrival - t_dev
        if self._cands and cand - min(self._cands) > 1.0:
            self._cands.clear()                      # Arduino redémarré (millis repart à 0)
        self._cands.append(cand)
        self.offset = min(self._cands)
        return t_dev + self.offset


class SerialSensors(threading.Thread):
    """Lecture continue du port série ; les mesures arrivent dans :attr:`queue`.

    Chien de garde : si plus aucune mesure **valide** n'arrive pendant
    ``SILENCE_S`` (bus I2C bloqué que le firmware n'a pas su relancer,
    Arduino figé, capteurs qui ne renvoient plus que -1...), le port est
    refermé puis rouvert, ce qui **redémarre l'Arduino** (signal DTR) et donc
    réinitialise les capteurs ; au plus une fois toutes les ``RESET_BACKOFF_S``.
    :meth:`reset` fait la même chose à la demande (boutons « Recommencer »...).
    Câble débranché : on réessaie chaque seconde. Messages « # SILENCE »,
    « # RESET » et « # RECONNEXION » pour le journal.
    """

    SILENCE_S = 2.0
    RESET_BACKOFF_S = 8.0

    def __init__(self, port: str, baud: int = 115200):
        super().__init__(daemon=True)
        self.port, self.baud = port, baud
        self.queue: queue.Queue = queue.Queue()
        self.events: queue.Queue = queue.Queue()
        self.connected = False
        self.raw_format = False
        self.rate = 0.0
        self.invalid = 0
        self.error = ""
        self._stop = threading.Event()
        self._reset = threading.Event()
        self._last_reset = -1e9

    def reset(self) -> None:
        """Redémarre l'Arduino (et ses capteurs) en rouvrant le port série."""
        self._reset.set()

    def run(self) -> None:
        import serial
        first = True
        while not self._stop.is_set():
            try:
                ser = serial.Serial(self.port, self.baud, timeout=0.5)
            except Exception as exc:  # noqa: BLE001 — affiché tel quel à l'opérateur
                self.error, self.connected = str(exc), False
                self._stop.wait(1.0)
                continue
            self.error = ""
            if not first:
                # impulsion sur DTR = bouton reset du Nano (rouvrir le port ne suffit pas sous Windows)
                ser.dtr = False
                time.sleep(0.1)
                ser.dtr = True
                ser.reset_input_buffer()
                self.events.put("# RECONNEXION")
            first = False
            self.connected = True
            with ser:
                self._read(ser)
            self.connected = False
            self.rate = 0.0

    def _read(self, ser) -> None:
        """Lit jusqu'à l'arrêt, une erreur du port ou un silence trop long."""
        arrivals: deque = deque(maxlen=200)
        clock = ClockSync()                    # nouvelle horloge : l'Arduino redémarre
        t_est = None
        last_dev = None
        last_data = time.perf_counter() + 3.0  # le temps que l'Arduino démarre
        while not self._stop.is_set():
            if self._reset.is_set():
                self._reset.clear()
                self._last_reset = time.perf_counter()
                self.events.put("# RESET")
                return
            try:
                line = ser.readline().decode("ascii", "replace").strip()
            except Exception as exc:  # noqa: BLE001 — câble débranché…
                self.error = str(exc)
                return
            now = time.perf_counter()
            if now - last_data > self.SILENCE_S and now - self._last_reset > self.RESET_BACKOFF_S:
                self._last_reset = now
                self.events.put("# SILENCE")
                return
            if not line:
                continue
            t_arrival = time.perf_counter()
            parsed = parse_line(line)
            if parsed is None:
                self.events.put(line)        # BOUTON, « # … », « --- ZERO --- »
                continue
            arrivals.append(t_arrival)
            span = arrivals[-1] - arrivals[0]
            if span > 0.5:
                self.rate = (len(arrivals) - 1) / span
            if parsed == INVALID:
                self.invalid += 1
                continue
            last_data = t_arrival                # mesure valide : capteurs vivants
            lat, rad, tiles, t_dev = parsed
            self.raw_format = t_dev is not None
            if t_dev is not None:
                if last_dev is not None and t_dev < last_dev - 1.0:
                    clock = ClockSync()      # l'Arduino a redémarré (millis repart de 0)
                last_dev = t_dev
                t_est = clock.to_pc(t_dev, t_arrival)
            else:
                # firmware v1 sans horodatage : on redate à cadence régulière
                # (les lignes arrivent parfois par paquets via l'USB)
                period = 1.0 / self.rate if self.rate > 1 else 0.045
                t_est = t_arrival if t_est is None else \
                    min(t_arrival, max(t_est + period, t_arrival - 0.15))
            self.queue.put((t_est, lat, rad, tiles))

    def stop(self) -> None:
        self._stop.set()


# ======================================================================
# Vision
# ======================================================================
def make_detector() -> cv2.aruco.ArucoDetector:
    """Détecteur réglé pour de petits marqueurs (~25–35 px) un peu flous.

    La correction d'erreur est au maximum : cela fait apparaître de faux
    marqueurs dans le décor, éliminés ensuite (seuls les ID 0 et 1 comptent,
    et l'ID 0 doit se trouver sur la roue).
    """
    p = cv2.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMin = 5
    p.adaptiveThreshWinSizeMax = 45
    p.adaptiveThreshWinSizeStep = 20
    p.minMarkerPerimeterRate = 0.03
    p.maxMarkerPerimeterRate = 0.5
    p.polygonalApproxAccuracyRate = 0.06
    # 1.0 = indispensable avec les marqueurs de 20 mm ; avec des marqueurs de
    # 40 mm on peut redescendre à 0.6 (moins de faux marqueurs dans le décor).
    p.errorCorrectionRate = 1.0
    p.perspectiveRemovePixelPerCell = 4
    p.perspectiveRemoveIgnoredMarginPerCell = 0.25
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)


def find_rim(gray: np.ndarray):
    """Cercle de la jante (cx, cy, r) en pixels par Hough, ou None."""
    s = 0.25          # en quart de résolution : ~60 ms au lieu de >1 s en 1080p
    h = gray.shape[0] * s
    small = cv2.medianBlur(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), 3)
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.2, minDist=h / 4,
                               param1=120, param2=40, minRadius=int(h * 0.12),
                               maxRadius=int(h * 0.48))
    if circles is None:
        return None
    cx, cy, r = circles[0][0] / s
    return float(cx), float(cy), float(r)


class SpokeCounter:
    """Compte les rayons en moyennant un anneau d'image dans le repère de la roue."""

    BINS = 1440

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.sum = np.zeros(self.BINS)
        self.count = np.zeros(self.BINS)
        self.visited: set[int] = set()
        self.estimate: int | None = None
        self.confidence = 0.0

    def add(self, gray: np.ndarray, calib: CameraCalibration, marker_angle: float) -> None:
        wheel = np.arange(self.BINS) * 360.0 / self.BINS
        world = np.radians(wheel + marker_angle)
        prof = np.zeros(self.BINS)
        for frac in (0.86, 0.90, 0.94):
            r = frac * calib.rim_radius_px
            xs = (calib.cx + r * np.cos(world)).astype(np.float32)[None]
            ys = (calib.cy - r * np.sin(world) * calib.squash).astype(np.float32)[None]
            prof += cv2.remap(gray, xs, ys, cv2.INTER_LINEAR).astype(float)[0]
        self.sum += prof
        self.count += 1
        self.visited.add(int(marker_angle // 15) % 24)
        if len(self.visited) >= 16 and int(self.count[0]) % 5 == 0:
            self._estimate()

    def grid_offset(self, n_spokes: int):
        """Position de la grille des rayons dans le repère du marqueur ID 0.

        Le profil de l'anneau est replié sur un espacement de rayon : les
        rayons (traits fins, clairs ou sombres selon le fond) y forment un pic
        étroit. Renvoie (δ, force) : le rayon 01 est à δ degrés de l'ID 0
        (le marqueur n'est jamais collé pile sur l'axe du rayon) ; ``force``
        = netteté du pic (≥ 4 : fiable). None tant qu'il n'y a pas d'image.
        """
        if self.count.max() < 3:
            return None
        ring = self.sum / np.maximum(self.count, 1)
        k = 41
        smooth = np.convolve(np.r_[ring[-k:], ring, ring[:k]], np.ones(k) / k, "same")[k:-k]
        d = ring - smooth
        m = 48
        period = self.BINS / n_spokes
        phase = ((np.arange(self.BINS) % period) / period * m).astype(int) % m
        fold = np.bincount(phase, d, m) / np.maximum(np.bincount(phase, None, m), 1)
        dev = fold - np.median(fold)
        j = int(np.argmax(np.abs(dev)))
        y0, y1, y2 = np.abs(dev[(j - 1) % m]), np.abs(dev[j]), np.abs(dev[(j + 1) % m])
        den = y0 - 2 * y1 + y2
        frac = j + (0.5 * (y0 - y2) / den if den != 0 else 0.0)
        spacing = 360.0 / n_spokes
        delta = float(wrap180((frac / m * spacing + spacing / 2) % spacing - spacing / 2))
        strength = float(np.abs(dev[j]) / (np.std(np.delete(dev, [(j - 1) % m, j, (j + 1) % m])) + 1e-9))
        return delta, strength

    def _estimate(self) -> None:
        ring = self.sum / np.maximum(self.count, 1)
        k = 41
        smooth = np.convolve(np.r_[ring[-k:], ring, ring[:k]], np.ones(k) / k, "same")[k:-k]
        spec = np.abs(np.fft.rfft(ring - smooth))
        scores = {n: spec[n] for n in PLAUSIBLE_SPOKES}
        best = max(scores, key=scores.get)
        noise = np.median(spec[16:60]) + 1e-9
        self.estimate, self.confidence = best, float(scores[best] / noise)


def circular_mean(angles_deg) -> float:
    a = np.radians(np.asarray(angles_deg, dtype=float))
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360)


class MarkerSet:
    """Fusion des marqueurs de roue (ID 0 = origine, ID 2-4 = décalage appris)."""

    MIN_SAMPLES = 8          # observations conjointes avec l'ID 0 avant d'utiliser un marqueur
    MAX_RESIDUAL_DEG = 6.0   # au-delà, la détection est jugée fausse et ignorée

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.samples: dict[int, deque] = {}
        self.prior: dict[int, float] = {}    # décalages mémorisés (séance précédente)

    def load(self, offsets: dict[int, float]) -> None:
        """Décalages mémorisés : utilisés tant que la séance ne les a pas réappris."""
        self.prior = {int(k): float(v) % 360 for k, v in offsets.items() if int(k) != MARKER_WHEEL}

    def learned(self) -> dict[int, float]:
        """Décalages appris pendant cette séance (à mémoriser)."""
        out = {}
        for i in WHEEL_MARKERS:
            s = self.samples.get(i)
            if i != MARKER_WHEEL and s is not None and len(s) >= self.MIN_SAMPLES:
                out[i] = self.offset(i)
        return out

    def offset(self, marker_id: int) -> float | None:
        """Angle du marqueur dans le repère roue (0 pour l'ID 0), None si pas encore appris."""
        if marker_id == MARKER_WHEEL:
            return 0.0
        s = self.samples.get(marker_id)
        if s is None or len(s) < self.MIN_SAMPLES:
            return self.prior.get(marker_id)
        ref = s[-1]   # médiane circulaire autour d'une valeur de référence
        return (ref + float(np.median(wrap180(np.array(s) - ref)))) % 360

    @property
    def known(self) -> list[int]:
        return [i for i in WHEEL_MARKERS if self.offset(i) is not None]

    @staticmethod
    def snap(rel_deg: float, n_spokes: int) -> tuple[int, float]:
        """Rayon le plus proche d'un marqueur vu à ``rel_deg`` du rayon 01.

        Renvoie (index du rayon, écart en espacements de rayon, dans [-0,5 ; 0,5]).
        """
        k = (rel_deg % 360.0) / (360.0 / n_spokes)
        base = int(round(k))
        return base % n_spokes, float(k - base)

    def _vote(self, estimates: list[float]) -> float:
        """Plus grand groupe d'estimations concordantes, moyenné (une simple moyenne
        serait faussée par une seule fausse détection)."""
        groups = [[e for e in estimates if abs(float(wrap180(e - ref))) <= self.MAX_RESIDUAL_DEG]
                  for ref in estimates]
        return circular_mean(max(groups, key=len))

    def wheel_angle(self, angles: dict[int, float]) -> float | None:
        """Angle monde du rayon 01 à partir des marqueurs vus sur une image.

        Chaque marqueur dont le décalage est connu donne une estimation ; on vote.
        Apprentissage des décalages : par rapport à l'ID 0 quand il est visible
        (origine exacte), sinon par rapport aux **autres marqueurs déjà connus**
        visibles sur la même image. Un marqueur jamais vu en même temps que
        l'ID 0 s'apprend ainsi de proche en proche.
        """
        # un seul appel à offset() par marqueur : l'interface peut réinitialiser
        # les échantillons entre deux appels (thread caméra ≠ thread Qt)
        offsets = {i: self.offset(i) for i in angles}
        est = {i: (a - off) % 360 for i, a in angles.items() if (off := offsets[i]) is not None}
        for i, a in angles.items():
            if i == MARKER_WHEEL:
                continue
            if MARKER_WHEEL in angles:
                ref = angles[MARKER_WHEEL]
            else:
                others = [e for j, e in est.items() if j != i]
                if not others:
                    continue
                ref = self._vote(others)
            self.samples.setdefault(i, deque(maxlen=60)).append(float(wrap180(a - ref)) % 360)
        if not est:
            return None
        return self._vote(list(est.values()))


class RingOdometry:
    """Rotation de la roue d'une image à l'autre, mesurée sur les rayons.

    Sert quand tous les marqueurs sont masqués (passés derrière le cadre, la
    main, le support...). On échantillonne un anneau de pixels proche de la
    jante (0,80 à 0,92 R), là où les rayons défilent.

    * La **différence temporelle** de deux profils successifs efface le décor
      fixe (seul ce qui bouge reste) ; on compare deux différences
      successives par corrélation circulaire (FFT), ce qui donne le décalage
      angulaire d'une image à l'autre, au dixième de degré.
    * La recherche est limitée à ±0,45 espacement de rayons autour du
      décalage prévu (vitesse précédente) : les rayons se ressemblent tous,
      on ne doit pas confondre un rayon avec son voisin.
    * **Roue arrêtée** : la différence ne contient que du bruit, la
      corrélation normalisée s'effondre (< ``MIN_QUALITY``) → rotation nulle.

    Dérive mesurée sur images de synthèse avec décor très texturé : ~2° en
    5 s, corrigée ensuite au retour d'un marqueur.
    """

    BINS = 1440                       # 0,25° par case
    RADII = (0.80, 0.86, 0.92)        # fractions du rayon de jante
    LOW_CUT = 12                      # harmoniques retirées (éclairage, décor large)
    MIN_QUALITY = 0.5                 # corrélation normalisée minimale
    WINDOW_SPACING = 0.45             # demi-fenêtre de recherche (en espacements de rayons)

    def __init__(self):
        self.n_spokes = 36
        self.reset()

    def reset(self) -> None:
        self._maps = None
        self._calib = None
        self._prev = None             # profil précédent
        self._prev_diff = None        # spectre de la différence précédente
        self._step = 0.0              # dernier décalage (cases / image)
        self.quality = 0.0

    def _profile(self, gray: np.ndarray, c: CameraCalibration) -> np.ndarray:
        if self._calib is not c:
            th = np.radians(np.arange(self.BINS) * 360.0 / self.BINS)
            f = np.array(self.RADII)[:, None] * c.rim_radius_px
            self._maps = ((c.cx + f * np.cos(th)).astype(np.float32),
                          (c.cy - f * np.sin(th) * c.squash).astype(np.float32))
            self._calib = c
            self._prev = self._prev_diff = None
        ring = cv2.remap(gray, *self._maps, cv2.INTER_LINEAR)
        return ring.astype(np.float64).sum(axis=0)

    def update(self, gray: np.ndarray, c: CameraCalibration) -> float | None:
        """Rotation (°, sens des angles monde) depuis l'image précédente ; None = pas encore."""
        p = self._profile(gray, c)
        prev, self._prev = self._prev, p
        if prev is None:
            return None
        spec = np.fft.rfft(p - prev)
        spec[:self.LOW_CUT] = 0
        prev_spec, self._prev_diff = self._prev_diff, spec
        if prev_spec is None:
            return None
        corr = np.fft.irfft(np.conj(prev_spec) * spec, n=self.BINS)
        norm = math.sqrt(float(np.sum(np.abs(prev_spec) ** 2) * np.sum(np.abs(spec) ** 2)))
        win = self.WINDOW_SPACING * self.BINS / max(self.n_spokes, 8)
        cand = np.arange(math.floor(self._step - win), math.ceil(self._step + win) + 1)
        vals = corr[cand % self.BINS]
        i = int(np.argmax(vals))
        shift = float(cand[i])
        if 0 < i < len(vals) - 1:                       # sommet parabolique (sous-case)
            y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]
            den = y0 - 2 * y1 + y2
            if den != 0:
                shift += 0.5 * (y0 - y2) / den
        self.quality = float(vals[i] * self.BINS / 2 / (norm + 1e-9))   # 1 = identiques
        if self.quality < self.MIN_QUALITY:
            shift = 0.0                                 # rien ne bouge (ou bruit)
        self._step = shift
        return shift * 360.0 / self.BINS


class CameraWorker(threading.Thread):
    """Capture + détection + calibration, publiés dans :attr:`latest`.

    Angle de la roue : celui des marqueurs quand au moins un est visible
    (« ancré ») ; sinon, estime à l'estime avec :class:`RingOdometry`
    pendant au plus ``DEAD_RECKONING_S``. Au retour d'un marqueur, l'écart
    accumulé est publié pour corriger rétroactivement le passage masqué.
    """

    DEAD_RECKONING_S = 6.0
    FALLBACK_LATENCY_S = 0.10      # retard typique d'une webcam 1080p si pas d'horodatage
    EXPOSURE_OFFSET_S = 0.0        # décalage éventuel horodatage → milieu de l'exposition

    def __init__(self, index: int, width: int = 1920, height: int = 1080,
                 sensor_angle: float | None = None):
        super().__init__(daemon=True)
        self.index, self.size = index, (width, height)
        self.lock = threading.Lock()
        self.latest = None            # (t, image affichée, détections, échelle)
        self.calib: CameraCalibration | None = None
        self.sensors = SensorLock(fixed=sensor_angle)
        self.sensor_angle: float | None = sensor_angle
        self.spokes = SpokeCounter()
        self.markers = MarkerSet()
        self.count_spokes = True
        self.fps = 0.0
        self.latency = 0.0             # prise de vue → arrivée dans le programme (s)
        self.processing_ms = 0.0       # prise de vue → résultat disponible (ms, lissé)
        self.dropped = 0               # images abandonnées (traitement trop lent)
        self._grabbed = None           # (t prise de vue, image) en attente de traitement
        self._new_frame = threading.Condition()
        self.resolution = (0, 0)
        self.error = ""
        # (t, angle roue, ancré par un marqueur ?, écart corrigé au retour du marqueur)
        self.marker_events: queue.Queue = queue.Queue()
        self.odometry = RingOdometry()
        self.dead_reckoning = False   # angle estimé sans marqueur en ce moment
        self.last_correction = 0.0    # dernier écart rattrapé (°), pour le journal
        self._angle: float | None = None
        self._anchor_t = 0.0
        self._rims: list = []
        self._stop = threading.Event()
        self._manual_center = False

    def set_center(self, x: float, y: float) -> None:
        with self.lock:
            r = self.calib.rim_radius_px if self.calib else 300.0
            self.calib = CameraCalibration(x, y, r, 1.0)
            self._manual_center = True
        if self.sensors.source != "imposée":
            self.sensors.unlock()      # l'angle des capteurs dépend du centre : on le réapprend

    def run(self) -> None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.error = f"webcam {self.index} introuvable"
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        grabber = threading.Thread(target=self._grab, args=(cap,), daemon=True)
        grabber.start()
        detector = make_detector()
        last = None
        while not self._stop.is_set():
            with self._new_frame:
                while self._grabbed is None and not self._stop.is_set():
                    self._new_frame.wait(0.2)
                item, self._grabbed = self._grabbed, None
            if item is None:
                continue
            t, frame = item          # t : instant de la prise de vue (horloge perf_counter)
            if last is not None:
                self.fps = 0.9 * self.fps + 0.1 / max(t - last, 1e-3)
            last = t
            h, w = frame.shape[:2]
            self.resolution = (w, h)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self._calibrate(gray)
            corners, ids, _ = detector.detectMarkers(gray)
            dets = self._filter(corners, ids)
            try:
                self._use_markers(t, dets, gray)
            except Exception as exc:   # une image ratée ne doit pas tuer la caméra
                print(f"caméra : image ignorée ({exc!r})", flush=True)
            with self.lock:
                self.latest = (t, frame, dets)
            self.processing_ms = 0.9 * self.processing_ms + 100 * (time.perf_counter() - t)
        grabber.join(1.0)
        cap.release()

    def _grab(self, cap) -> None:
        """Lit la webcam sans arrêt et ne garde que la dernière image.

        * Le traitement (ArUco ~20 ms en 1080p) ne retarde jamais la lecture :
          une image qui n'a pas pu être traitée à temps est abandonnée au lieu
          de s'accumuler (sinon l'image affichée et l'angle « traînent »).
        * Horodatage : instant de **prise de vue** donné par le pilote
          (CAP_PROP_POS_MSEC, même horloge que ``time.perf_counter`` sous
          Windows/Media Foundation). Mesuré : l'image arrive 63 à 138 ms après
          sa prise de vue ; dater à l'arrivée donnait un angle faux de
          plusieurs degrés en rotation. Repli sur arrivée − ``FALLBACK_LATENCY_S``.
        """
        lats = deque(maxlen=60)
        last_ok = time.perf_counter()
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if time.perf_counter() - last_ok > 3.0:
                    self.error = "webcam sans image (occupée par un autre programme ?)"
                time.sleep(0.01)
                continue
            last_ok = now = time.perf_counter()
            if self.error.startswith("webcam sans image"):
                self.error = ""
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if 0.0 <= now - t <= 1.0:
                lats.append(now - t)
                self.latency = float(np.median(lats))
            else:                       # horodatage absent ou d'une autre horloge
                t = now - self.FALLBACK_LATENCY_S
                self.latency = self.FALLBACK_LATENCY_S
            t += self.EXPOSURE_OFFSET_S
            with self._new_frame:
                if self._grabbed is not None:
                    self.dropped += 1
                self._grabbed = (t, frame)
                self._new_frame.notify()

    def _calibrate(self, gray) -> None:
        """Hough sur les 5 premières images, médiane des cercles trouvés."""
        if self._manual_center or len(self._rims) >= 5:
            return
        rim = find_rim(gray)
        if rim is not None:
            self._rims.append(rim)
        if len(self._rims) >= 3:
            cx, cy, r = np.median(np.array(self._rims), axis=0)
            with self.lock:
                self.calib = CameraCalibration(cx, cy, r, 1.0)
            if len(self._rims) == 5:
                self.sensors.calibrated(self.calib)

    def _filter(self, corners, ids):
        """Garde les marqueurs utiles, un seul par ID, ceux de la roue sur la roue."""
        if ids is None:
            return []
        best: dict[int, np.ndarray] = {}
        c = self.calib
        for cc, i in zip(corners, ids.flatten()):
            i = int(i)
            if i not in WHEEL_MARKERS and i != MARKER_SENSORS:
                continue
            q = cc.reshape(4, 2)
            if c is not None:
                d = math.hypot(*(q.mean(axis=0) - (c.cx, c.cy))) / c.rim_radius_px
                lo, hi = (0.2, 1.05) if i in WHEEL_MARKERS else (0.7, 1.5)
                if not lo <= d <= hi:
                    continue
            if i not in best:
                best[i] = q
        return list(best.items())

    def _use_markers(self, t, dets, gray) -> None:
        c = self.calib
        if c is None:
            return
        angles = {i: c.angle_of(*q.mean(axis=0)) for i, q in dets}
        if MARKER_SENSORS in angles:
            self.sensors.add(angles.pop(MARKER_SENSORS), c)   # ignoré une fois figé
        if self.sensors.angle is not None:
            self.sensor_angle = self.sensors.angle
        wheel = self.markers.wheel_angle(angles)
        step = self.odometry.update(gray, c)
        predicted = None if self._angle is None or step is None else self._angle + step
        if wheel is not None:
            err = 0.0
            if self.dead_reckoning and predicted is not None:
                err = float(wrap180(wheel - predicted))
                self.last_correction = err
            self.dead_reckoning = False
            self._angle, self._anchor_t = wheel, t
            self.marker_events.put((t, wheel, True, err))
            if self.count_spokes:
                self.spokes.add(gray, c, wheel)
        elif predicted is not None and t - self._anchor_t <= self.DEAD_RECKONING_S:
            self.dead_reckoning = True
            self._angle = predicted % 360
            self.marker_events.put((t, self._angle, False, 0.0))
        else:
            self.dead_reckoning = False
            self._angle = None        # perdu : il faudra revoir un marqueur

    def stop(self) -> None:
        self._stop.set()


class AngleTracker:
    """Angle de la roue (rayon 01) à un instant donné (interpolation / extrapolation courte).

    Les points « à l'estime » (odométrie, marqueurs masqués) sont corrigés
    après coup : au retour d'un marqueur, l'écart constaté est réparti
    linéairement sur le passage masqué (la dérive s'accumule avec le temps).
    """

    MAX_GAP_S = 0.6

    def __init__(self):
        self.points: deque = deque(maxlen=400)   # (t, angle déroulé) : > 6 s à 30 ips
        self.anchor_t: float | None = None       # dernier point donné par un marqueur
        self.dead_reckoning = False              # le dernier point est à l'estime

    def add(self, t: float, angle: float, anchored: bool = True, correction: float = 0.0) -> None:
        if self.points:
            if t <= self.points[-1][0]:
                return
            if anchored and correction and self.anchor_t is not None and self.dead_reckoning:
                self._ramp(self.anchor_t, t, correction)
            prev = self.points[-1][1]
            angle = prev + float(wrap180(angle - prev))
        self.points.append((t, angle))
        self.dead_reckoning = not anchored
        if anchored:
            self.anchor_t = t

    def _ramp(self, t0: float, t1: float, err: float) -> None:
        """Ajoute err·(t−t0)/(t1−t0) aux points du passage masqué ]t0, t1[."""
        self.points = deque(((ti, a + err * (ti - t0) / (t1 - t0)) if ti > t0 else (ti, a)
                             for ti, a in self.points), maxlen=self.points.maxlen)

    def _fit(self, t: float):
        pts = [(ti, a) for ti, a in self.points if t - 1.5 <= ti][-6:]
        if not pts or t - pts[-1][0] > self.MAX_GAP_S:
            return None
        if len(pts) == 1:
            return pts[0][1], 0.0
        ts = np.array([p[0] for p in pts])
        ans = np.array([p[1] for p in pts])
        slope, icpt = np.polyfit(ts - ts[-1], ans, 1)
        return float(icpt), float(slope)

    def angle_at(self, t: float) -> float | None:
        if not self.points:
            return None
        # interpolation si t est encadré par deux détections, sinon droite de régression
        pts = self.points
        k = bisect.bisect_left([p[0] for p in pts], t)
        if k < len(pts) and pts[k][0] == t:
            return pts[k][1] % 360
        if 0 < k < len(pts):
            (t0, a0), (t1, a1) = pts[k - 1], pts[k]
            if t1 - t0 > self.MAX_GAP_S:
                return None           # trou trop long : la roue a pu faire n'importe quoi
            return (a0 + (a1 - a0) * (t - t0) / (t1 - t0)) % 360
        fit = self._fit(t)
        if fit is None:
            return None
        icpt, slope = fit
        return (icpt + slope * (t - pts[-1][0])) % 360

    def speed_at(self, t: float) -> float:
        fit = self._fit(t)
        return 0.0 if fit is None else fit[1]


@dataclass
class HardwareConfig:
    port: str = "COM4"
    camera: int = 0
    sensor_lag_s: float = 0.25        # retard du lissage du firmware v1
    raw_lag_s: float = 0.006          # firmware v2 : milieu de la mesure (~5 ms) avant l'horodatage
    sensor_angle: float | None = None # imposée (--capteurs-angle) : l'ID 1 n'est pas recherché


class RealBench:
    """Banc réel : mêmes services que :class:`devoileur.bench.SimBench`."""

    virtual_operator = False
    DISPLAY_ALPHA = 0.1      # lissage des tuiles capteurs (~0,1 s à 100 Hz)
    HOLD_S = 3.0             # attente max d'une mesure prise marqueurs masqués
    FRAME_WAIT_S = 0.4       # attente max de l'image qui suit une mesure

    def __init__(self, geom: WheelGeometry, config: HardwareConfig):
        self.geom, self.cfg = geom, config
        self.serial = SerialSensors(config.port)
        self.camera = CameraWorker(config.camera, sensor_angle=config.sensor_angle)
        self.serial.start()
        self.camera.start()
        self.tracker = AngleTracker()
        self.tile_values = (0.0, 0.0, 0.0)
        self.marker_angle = 0.0
        self.tracked = False
        self.speed = 0.0
        self._last_t: float | None = None
        self._shown: tuple | None = None
        self._pending: deque = deque()     # (t, lat, rad) en attente d'un angle sûr
        # décalage ID 0 → axe du rayon 01, mesuré sur la grille des rayons de l'image
        self.grid_delta = 0.0
        self.grid_locked = False
        # rayon de chaque marqueur, indiqué par l'opérateur : {ID : n° affiché}
        self.marker_spokes: dict[int, int] = {
            int(k): int(v) for k, v in read_bench_file().get("reperes_rayons", {}).items()}
        # décalages des marqueurs ID 2-4 appris lors des séances précédentes (même roue)
        self.camera.markers.load(read_bench_file().get("decalages_reperes", {}))
        self._saved_offsets: dict[int, float] = {}
        self._next_save = time.perf_counter() + self.SAVE_EVERY_S
        self._sensors_reported = False
        self.messages: list[str] = []

    @property
    def tile_names(self):
        return ("Gauche", "Droite", "Saut") if self.serial.raw_format else \
            ("Voile", "Saut", "Voile c-à-c")

    @property
    def rot_deg(self) -> float:
        return self.marker_angle

    @property
    def phi(self) -> float:
        return (self.geom.sensor_angle_deg - self.marker_angle) % 360

    def _sync_camera(self) -> None:
        """Transfère détections et calibration du fil caméra vers le suivi."""
        q = self.camera.marker_events
        self._lock_grid()
        while not q.empty():
            t, ang, anchored, err = q.get()
            # angle du rayon 01 lui-même (et non du centre du marqueur ID 0)
            self.tracker.add(t, (ang + self.grid_delta) % 360, anchored, err)   # t = prise de vue
            if abs(err) >= 2.0:
                self.messages.append(f"# ODO {err:+.1f}")
        self.camera.odometry.n_spokes = self.geom.n_spokes
        if self.camera.sensor_angle is not None:
            self.geom.sensor_angle_deg = self.camera.sensor_angle
        lock = self.camera.sensors
        if lock.locked and not self._sensors_reported:
            self.messages.append(f"# CAPTEURS {lock.angle:.1f} {lock.source}")
        self._sensors_reported = lock.locked

    SAVE_EVERY_S = 20.0      # mémorisation des décalages de marqueurs appris

    def save_marker_offsets(self) -> None:
        """Mémorise les décalages appris (s'ils ont changé de plus de 0,2°)."""
        learned = self.camera.markers.learned()
        if not learned:
            return
        same = (learned.keys() == self._saved_offsets.keys() and
                all(abs(float(wrap180(learned[i] - self._saved_offsets[i]))) < 0.2 for i in learned))
        if not same:
            stored = {int(k): v for k, v in read_bench_file().get("decalages_reperes", {}).items()}
            stored.update(learned)
            update_bench_file(decalages_reperes={str(k): round(v, 2) for k, v in sorted(stored.items())})
            self._saved_offsets = dict(learned)

    def spokes_changed(self) -> None:
        """Nombre de rayons modifié : la grille des rayons est à recaler."""
        self.grid_delta, self.grid_locked = 0.0, False

    GRID_MIN_FRAMES = 20
    GRID_MIN_STRENGTH = 4.0

    def _lock_grid(self) -> None:
        """Fige le décalage marqueur ID 0 → rayon 01 dès que la grille des rayons est nette."""
        if self.grid_locked or not self.geom.count_known:
            return
        sc = self.camera.spokes
        if sc.count.max() < self.GRID_MIN_FRAMES:
            return
        res = sc.grid_offset(self.geom.n_spokes)
        if res is not None and res[1] >= self.GRID_MIN_STRENGTH:
            self.grid_delta, self.grid_locked = res[0], True
            self.messages.append(f"# GRILLE {res[0]:+.1f} {res[1]:.0f}")

    def poll(self, dt: float, mode: str, target: float | None) -> list[Sample]:
        self._sync_camera()
        now = time.perf_counter()
        if now >= self._next_save:
            self._next_save = now + self.SAVE_EVERY_S
            self.save_marker_offsets()
        ang = self.tracker.angle_at(now)            # extrapolé jusqu'à maintenant
        self.tracked = ang is not None
        if ang is not None:
            self.marker_angle = ang
        self.speed = self.tracker.speed_at(now)
        while not self.serial.events.empty():
            self.messages.append(self.serial.events.get())
        while not self.serial.queue.empty():
            t, lat, rad, tiles = self.serial.queue.get()
            # Affichage seulement : lissage ~0,1 s pour que les dixièmes de mm soient
            # lisibles malgré le bruit des mesures brutes (±1,5 mm, pas de 1 mm).
            # La cartographie, elle, reçoit les mesures brutes et les moyenne par angle.
            self.tile_values = tuple(
                v if self._shown is None or abs(v - p) > 10 else p + self.DISPLAY_ALPHA * (v - p)
                for v, p in zip(tiles, self._shown or tiles))
            self._shown = self.tile_values
            ts = t - (self.cfg.raw_lag_s if self.serial.raw_format else self.cfg.sensor_lag_s)
            gd = (tiles[0], tiles[1]) if self.serial.raw_format else (None, None)
            self._pending.append((ts, lat, rad, *gd))
        return self._release(now)

    def _release(self, now: float) -> list[Sample]:
        """Positionne les mesures en attente.

        Chaque mesure attend l'image prise juste après elle (jusqu'à
        ``FRAME_WAIT_S``) : son angle est alors interpolé entre deux images.
        Une mesure prise pendant que l'angle est estimé à l'estime (marqueurs
        masqués) est retenue jusqu'au retour d'un marqueur, qui corrige
        rétroactivement l'angle ; au-delà de ``HOLD_S`` elle part avec l'angle
        estimé (dérive de l'ordre du degré).
        """
        tr = self.tracker
        last_t = tr.points[-1][0] if tr.points else None
        out = []
        while self._pending:
            ts, lat, rad, g, d = self._pending[0]
            # l'image prise après la mesure n'est pas encore traitée (~150 ms) :
            # on l'attend pour interpoler l'angle plutôt que l'extrapoler
            wait_frame = last_t is not None and ts > last_t and now - ts < self.FRAME_WAIT_S
            hold = tr.dead_reckoning and tr.anchor_t is not None and ts > tr.anchor_t
            if wait_frame or (hold and now - ts < self.HOLD_S):
                break
            self._pending.popleft()
            a = tr.angle_at(ts)
            phi = None if a is None else (self.geom.sensor_angle_deg - a) % 360
            sdt = 0.0 if self._last_t is None else ts - self._last_t
            self._last_t = ts
            out.append(Sample(lat, rad, phi, abs(tr.speed_at(ts)), sdt, g, d))
        return out

    def camera_frame(self, fps: float) -> CameraFrame | None:
        with self.camera.lock:
            latest, calib = self.camera.latest, self.camera.calib
        if latest is None:
            return None
        _, frame, dets = latest
        h, w = frame.shape[:2]
        # recadrage 4:3 centré sur la roue (image entière tant que la jante n'est pas trouvée)
        if calib is not None:
            ch = min(h, int(calib.rim_radius_px * 2.5))
            cw = min(w, ch * 4 // 3)
            x0 = int(np.clip(calib.cx - cw / 2, 0, w - cw))
            y0 = int(np.clip(calib.cy - ch / 2, 0, h - ch))
        else:
            x0, y0, cw, ch = 0, 0, w, h
        s = DISPLAY_WIDTH / cw
        view = cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (DISPLAY_WIDTH, int(ch * s)),
                          interpolation=cv2.INTER_AREA)
        disp_calib = None if calib is None else CameraCalibration(
            (calib.cx - x0) * s, (calib.cy - y0) * s, calib.rim_radius_px * s, calib.squash)
        dets = [(i, (q - (x0, y0)) * s) for i, q in dets]
        self._view = (x0, y0, s)
        return CameraFrame(bgr_to_qimage(view), dets, disp_calib, self.camera.fps,
                           f"WEBCAM {w}×{h}")

    def set_center(self, x: float, y: float) -> None:
        """Clic sur l'image affichée → centre du moyeu (coordonnées pleine résolution)."""
        view = getattr(self, "_view", None)
        if view is not None:
            x0, y0, s = view
            self.camera.set_center(x0 + x / s, y0 + y / s)

    @property
    def spoke_estimate(self):
        sc = self.camera.spokes
        return sc.estimate, sc.confidence

    def apply(self, spoke: int, turns: float) -> None:
        """Sur le banc réel, c'est l'opérateur qui tourne l'écrou."""

    def reset_sensors(self) -> None:
        """Redémarre l'Arduino et ses capteurs (~2 s sans mesures)."""
        self.serial.reset()
        self._pending.clear()

    def new_wheel(self) -> None:
        self.camera.spokes.reset()
        self.camera.markers.reset()          # oublie aussi les décalages mémorisés
        self._saved_offsets = {}
        update_bench_file(decalages_reperes={})
        self.grid_delta, self.grid_locked = 0.0, False

    @property
    def markers_known(self) -> list[int]:
        return self.camera.markers.known

    @property
    def tracking(self) -> str:
        """« marker » (repère vu), « odo » (suivi par les rayons) ou « lost »."""
        if not self.tracked:
            return "lost"
        return "odo" if self.camera.dead_reckoning else "marker"

    def set_marker_spoke(self, marker_id: int, number: int | None) -> None:
        """L'opérateur indique le rayon (n° affiché) d'un marqueur ; None = automatique."""
        if number is None:
            self.marker_spokes.pop(marker_id, None)
        else:
            self.marker_spokes[marker_id] = int(number)
        update_bench_file(reperes_rayons={str(k): v for k, v in sorted(self.marker_spokes.items())})

    def marker_report(self) -> dict[int, dict]:
        """État de chaque marqueur de roue, pour l'interface « Repères ».

        * ``rel`` : angle mesuré par rapport à l'axe du rayon 01 (None : pas encore appris) ;
        * ``seen`` : visible sur la dernière image ;
        * ``auto`` : rayon le plus proche de la mesure (index interne) ;
        * ``declared`` : n° de rayon indiqué par l'opérateur, ou None ;
        * ``spoke`` : rayon retenu (indiqué, sinon ``auto``) ;
        * ``gap`` : écart mesure − rayon retenu, en espacements (alerte au-delà de ±0,5).
        """
        latest = self.camera.latest
        seen = {i for i, _ in latest[2]} if latest else set()
        g = self.geom
        sp = g.spoke_spacing_deg
        out = {}
        for i in WHEEL_MARKERS:
            off = self.camera.markers.offset(i)
            rel = auto = gap = None
            declared = None if i == MARKER_WHEEL else self.marker_spokes.get(i)
            if off is not None:
                rel = 0.0 if i == MARKER_WHEEL else (off - self.grid_delta) % 360
            if i == MARKER_WHEEL:
                auto = 0
            elif rel is not None and g.count_known:
                auto = MarkerSet.snap(rel, g.n_spokes)[0]
            spoke = g.index_of_label(declared) if declared is not None else auto
            if rel is not None and spoke is not None and g.count_known:
                gap = float(wrap180(rel - spoke * sp)) / sp
            out[i] = dict(rel=rel, seen=i in seen, auto=auto, declared=declared,
                          spoke=spoke, gap=gap)
        return out

    @property
    def wheel_markers(self) -> dict[int, tuple[float, bool]]:
        """{ID : (angle dans le repère roue, visible maintenant)} des marqueurs de roue connus.

        Chaque marqueur est placé sur **son rayon** : celui indiqué par
        l'opérateur, sinon le plus proche de la mesure (nombre de rayons connu).
        """
        g = self.geom
        out = {}
        for i, m in self.marker_report().items():
            if m["rel"] is None:
                continue
            rel = m["rel"]
            if m["spoke"] is not None and g.count_known:     # sinon : position mesurée
                rel = m["spoke"] * g.spoke_spacing_deg
            out[i] = (rel, m["seen"])
        return out

    def fast_mapping(self, *_, **__):
        return []

    def status(self):
        s = self.serial
        if s.error:
            sensors = (f"{self.cfg.port} · erreur", theme.LOOSEN)
        elif not s.connected:
            sensors = (f"{self.cfg.port} · connexion…", theme.WARN)
        else:
            fmt = "brut" if s.raw_format else "lissé"
            sensors = (f"{self.cfg.port} · {s.rate:.0f} Hz · {fmt}",
                       theme.TIGHTEN if s.rate > 5 else theme.WARN)
        c = self.camera
        if c.error:
            camera = (c.error, theme.LOOSEN)
        elif c.calib is None:
            camera = ("recherche de la jante…", theme.WARN)
        else:
            n = len(c.markers.known)
            if not self.tracked:
                txt, col = "repère perdu", theme.WARN
            elif c.dead_reckoning:
                txt, col = "repères masqués · suivi par les rayons", theme.ACCENT
            else:
                txt, col = f"roue suivie ({n} repère{'s' if n > 1 else ''})", theme.TIGHTEN
            camera = (f"{c.fps:.0f} ips · {c.processing_ms:.0f} ms · {txt}", col)
        return {"sensors": sensors, "camera": camera, "mode": ("banc réel", theme.TIGHTEN)}

    def close(self) -> None:
        self.save_marker_offsets()
        self.serial.stop()
        self.camera.stop()

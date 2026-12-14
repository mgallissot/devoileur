"""Bancs de mesure : interface commune entre l'application et la source des données.

L'application ne parle qu'à un *banc* :

* :class:`SimBench` — roue, capteurs, caméra et opérateur simulés (maquette) ;
* :class:`devoileur.hardware.RealBench` — Arduino (port série) + webcam.

À chaque tick, :meth:`poll` renvoie les nouvelles mesures sous forme de
:class:`Sample` : valeurs latérale / radiale brutes, angle roue sous les
capteurs au moment de la mesure (``None`` si inconnu) et vitesse.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtGui import QImage

from . import theme
from .model import WheelGeometry
from .simulator import WheelSimulator
from .vision import MARKER_ID, ArucoTracker, CameraCalibration, SyntheticCamera, qimage_to_gray

SAMPLE_DT = 0.02  # cadence des capteurs simulés (50 Hz)


@dataclass
class Sample:
    """Une mesure capteurs datée et positionnée."""

    lat_raw: float          # (gauche − droite) / 2, à une constante près
    rad_raw: float          # −saut, à une constante près
    phi: float | None       # angle roue sous les capteurs ; None = angle inconnu
    speed: float            # °/s (valeur absolue)
    dt: float               # temps écoulé depuis la mesure précédente
    left: float | None = None    # distance brute du capteur gauche (mm), si disponible
    right: float | None = None   # distance brute du capteur droit (mm)


@dataclass
class CameraFrame:
    """Image prête à afficher + détections, dans les coordonnées de l'image affichée."""

    image: QImage
    detections: list
    calib: CameraCalibration | None
    fps: float
    source: str


class SimBench:
    """Banc simulé : la maquette."""

    virtual_operator = True       # l'opérateur virtuel applique lui-même les corrections
    tile_names = ("Gauche", "Droite", "Saut")

    def __init__(self, geom: WheelGeometry, seed: int = 7):
        self.geom = geom
        self.seed = seed
        self.sim = WheelSimulator(geom, seed)
        self.synth = SyntheticCamera(geom.n_spokes, geom.sensor_angle_deg)
        self.tracker = ArucoTracker()
        self.tile_values = (0.0, 0.0, 0.0)
        self.tracked = True
        self._acc = 0.0
        self._frame = 0
        self._detections = []
        self.marker_angle = self.sim.rot_deg

    # --- état courant ---------------------------------------------------------
    @property
    def phi(self) -> float:
        return self.sim.phi_under_sensor()

    @property
    def speed(self) -> float:
        return self.sim.speed

    @property
    def rot_deg(self) -> float:
        return self.sim.rot_deg

    # --- cycle --------------------------------------------------------------------
    def poll(self, dt: float, mode: str, target: float | None) -> list[Sample]:
        out = []
        self._acc += dt
        while self._acc >= SAMPLE_DT:
            self._acc -= SAMPLE_DT
            self.sim.step(SAMPLE_DT, mode, target)
            g, d, s = self.sim.read()
            self.tile_values = (g, d, s)
            out.append(Sample((g - d) / 2, -s, self.sim.phi_under_sensor(),
                              abs(self.sim.speed), SAMPLE_DT, g, d))
        return out

    def camera_frame(self, fps: float) -> CameraFrame:
        img = self.synth.render(self.sim.rot_deg)
        self._frame += 1
        if self._frame % 2 == 0 or not self._detections:   # 15 Hz suffit
            self._detections = self.tracker.detect(qimage_to_gray(img))
        marker = [c for i, c in self._detections if i == MARKER_ID]
        if marker:
            self.marker_angle = self.synth.calib.angle_of(*marker[0].mean(axis=0))
            self.tracked = True
        else:   # repli : suivi par les rayons (ici la vérité du simulateur)
            self.marker_angle = self.sim.rot_deg
            self.tracked = False
        return CameraFrame(img, self._detections, self.synth.calib, fps, "SIMULATION")

    # --- actions ------------------------------------------------------------------
    def apply(self, spoke: int, turns: float) -> None:
        self.sim.apply(spoke, turns)

    def reset_sensors(self) -> None:
        """Sans objet en simulation."""

    def new_wheel(self) -> None:
        self.seed += 1
        self.sim = WheelSimulator(self.geom, self.seed)

    def fast_mapping(self, turns: float = 2.2, speed: float = 40.0):
        """Mesures d'une cartographie instantanée (pour explorer la maquette)."""
        out = []
        for _ in range(int(turns * 360 / (speed * SAMPLE_DT))):
            self.sim.rot_deg = (self.sim.rot_deg + speed * SAMPLE_DT) % 360
            g, d, s = self.sim.read()
            out.append(Sample((g - d) / 2, -s, self.sim.phi_under_sensor(), speed, SAMPLE_DT, g, d))
        return out

    def set_center(self, x: float, y: float) -> None:
        """Sans objet en simulation (calibration connue)."""

    @property
    def tracking(self) -> str:
        return "marker" if self.tracked else "odo"

    @property
    def wheel_markers(self) -> dict[int, tuple[float, bool]]:
        return {MARKER_ID: (0.0, self.tracked)}

    def marker_report(self) -> dict[int, dict]:
        """Seul l'ID 0 existe dans la maquette."""
        return {MARKER_ID: dict(rel=0.0, seen=self.tracked, auto=0, declared=None, spoke=0, gap=0.0)}

    def set_marker_spoke(self, marker_id: int, number: int | None) -> None:
        """Sans objet en simulation."""

    def status(self):
        return {"sensors": ("simulés · 50 Hz", theme.TIGHTEN),
                "camera": ("synthétique", theme.TIGHTEN if self.tracked else theme.WARN),
                "mode": ("maquette", theme.ACCENT)}

    def close(self) -> None:
        pass

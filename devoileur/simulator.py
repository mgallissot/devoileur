"""Banc virtuel pour la maquette : roue voilée, capteurs et opérateur simulés.

Le simulateur remplace l'Arduino et la roue réelle tant que l'interface est
en cours de mise au point. Il volontairement *imparfait* :

* sa jante (modèle mécanique) est un peu plus souple et plus « efficace »
  que celle supposée par le solveur — comme une vraie roue diffère du modèle ;
* les capteurs ne sont pas centrés et sont bruités ;
* l'opérateur virtuel tourne la roue à une vitesse irrégulière, parfois
  trop vite, pour exercer le « coach » de vitesse ;
* une correction appliquée n'a qu'un rendement de 80 à 105 %.
"""

import numpy as np

from .mechanics import STEEL, RimMaterial, RimModel
from .model import WheelGeometry, wrap180


class WheelSimulator:
    """Roue + capteurs + opérateur virtuels."""

    # Distances capteur ↔ jante au repos (mm) : volontairement décentrées.
    GAP_LEFT = 14.2
    GAP_RIGHT = 9.1
    GAP_RADIAL = 11.5
    NOISE_MM = 0.06

    def __init__(self, geom: WheelGeometry, seed: int = 7):
        self.geom = geom
        self.rng = np.random.default_rng(seed)
        softer = RimMaterial("acier (réel)", STEEL.young_pa, STEEL.i_lat_m4 * 0.8, STEEL.i_rad_m4 * 0.9)
        self.truth = RimModel(geom, softer, gain_lat=1.3, gain_rad=1.15)
        n = geom.n_spokes
        # Erreur de tension initiale (en tours d'écrou) : du bruit + des défauts locaux.
        self.tension = self.rng.normal(0.0, 0.9, n)
        k = int(self.rng.integers(0, n))
        self.tension[k] += 2.4
        self.tension[(k + 2) % n] += 1.5
        self.tension[(k + 9) % n] -= 1.8
        self._phi_fine = np.arange(0.0, 360.0, 0.5)
        self._recompute()

        self.rot_deg = geom.sensor_angle_deg - 70.0   # repère loin des capteurs
        self.speed = 0.0          # °/s, sens trigo
        self._speed_target = 40.0
        self._t = 0.0
        self._next_change = 0.0

    # --- Roue ---------------------------------------------------------------
    def _recompute(self) -> None:
        a_lat, a_rad = self.truth.matrices(self._phi_fine)
        self._lat = a_lat @ self.tension
        self._rad = a_rad @ self.tension

    def _interp(self, profile: np.ndarray, phi: float) -> float:
        return float(np.interp(phi % 360.0, self._phi_fine, profile, period=360.0))

    def apply(self, spoke: int, turns: float) -> None:
        """L'opérateur tourne l'écrou du rayon ``spoke`` de ``turns`` tours."""
        efficiency = self.rng.uniform(0.8, 1.05)
        self.tension[spoke] += turns * efficiency + self.rng.normal(0, 0.02)
        self._recompute()

    # --- Capteurs -------------------------------------------------------------
    def phi_under_sensor(self) -> float:
        """Angle roue actuellement face aux capteurs."""
        return (self.geom.sensor_angle_deg - self.rot_deg) % 360.0

    def read(self) -> tuple[float, float, float]:
        """Distances (gauche, droite, saut) en mm, comme les renverrait l'Arduino."""
        phi = self.phi_under_sensor()
        lat = self._interp(self._lat, phi)
        rad = self._interp(self._rad, phi)
        n = self.rng.normal(0.0, self.NOISE_MM, 3)
        return (self.GAP_LEFT + lat + n[0],
                self.GAP_RIGHT - lat + n[1],
                self.GAP_RADIAL - rad + n[2])

    # --- Opérateur virtuel ------------------------------------------------------
    def step(self, dt: float, mode: str, target_rot: float | None = None) -> None:
        """Fait avancer la simulation de ``dt`` secondes.

        ``mode`` : ``align`` (amène le repère sous les capteurs), ``spin``
        (rotation continue irrégulière), ``goto`` (amène ``target_rot``),
        ``still`` (roue lâchée, ralentit).
        """
        self._t += dt
        if mode == "spin":
            if self._t >= self._next_change:
                # vitesses choisies pour montrer « trop lent / ok / trop vite »
                self._speed_target = float(self.rng.choice([12, 32, 42, 48, 55, 85],
                                                           p=[.1, .25, .25, .2, .1, .1]))
                self._next_change = self._t + self.rng.uniform(2.5, 5.0)
            self.speed += (self._speed_target - self.speed) * min(1.0, dt / 0.7)
        elif mode in ("align", "goto"):
            goal = self.geom.sensor_angle_deg if mode == "align" else target_rot
            err = float(wrap180(goal - self.rot_deg))
            # ressort amorti : approche douce avec un léger dépassement
            accel = 6.0 * err - 4.2 * self.speed
            self.speed += accel * dt
            self.speed = float(np.clip(self.speed, -70, 70))
        else:  # still
            self.speed *= max(0.0, 1.0 - 2.5 * dt)
        self.rot_deg = (self.rot_deg + self.speed * dt) % 360.0

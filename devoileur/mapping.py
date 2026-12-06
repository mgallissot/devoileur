"""Cartographie du voile et du saut sur un tour de roue.

Chaque mesure capteur est rangée dans une case angulaire (repère roue).
On moyenne les mesures de chaque case sur plusieurs tours, ce qui lisse le
bruit des VL6180X et permet de juger quand la carte est « sûre ».

Les valeurs brutes ne sont pas centrées (les capteurs ne le sont pas) :
on retire simplement la moyenne sur le tour. Seules les *variations* le long
de la jante comptent pour équilibrer la roue.
"""

import numpy as np

from .model import WheelGeometry, wrap180


class RevolutionMap:
    """Accumulateur de mesures par case angulaire."""

    def __init__(self, geom: WheelGeometry, min_samples: int = 2):
        self.geom = geom
        self.min_samples = min_samples
        self.reset()

    def reset(self) -> None:
        n = self.geom.n_bins
        self.count = np.zeros(n, dtype=int)
        self.sum_lat = np.zeros(n)
        self.sum_rad = np.zeros(n)
        self.sumsq_lat = np.zeros(n)
        self.turns = 0.0
        self._last_phi: float | None = None

    def add(self, phi_deg: float, lat_raw: float, rad_raw: float) -> None:
        """Ajoute une mesure prise à l'angle roue ``phi_deg``.

        ``lat_raw`` = (gauche − droite) / 2, ``rad_raw`` = −distance du capteur
        de saut ; tous deux à une constante près.
        """
        b = self.geom.bin_index(phi_deg)
        self.count[b] += 1
        self.sum_lat[b] += lat_raw
        self.sum_rad[b] += rad_raw
        self.sumsq_lat[b] += lat_raw * lat_raw
        if self._last_phi is not None:
            self.turns += abs(float(wrap180(phi_deg - self._last_phi))) / 360.0
        self._last_phi = phi_deg

    @property
    def coverage(self) -> float:
        """Part des cases ayant au moins ``min_samples`` mesures."""
        return float(np.mean(self.count >= self.min_samples))

    def is_complete(self, min_turns: float, min_coverage: float) -> bool:
        return self.turns >= min_turns and self.coverage >= min_coverage

    def profiles(self):
        """Profils (voile, saut) centrés, NaN là où rien n'a été mesuré."""
        mask = self.count > 0
        lat = np.full(self.geom.n_bins, np.nan)
        rad = np.full(self.geom.n_bins, np.nan)
        if mask.any():
            lat[mask] = self.sum_lat[mask] / self.count[mask]
            rad[mask] = self.sum_rad[mask] / self.count[mask]
            lat[mask] -= lat[mask].mean()
            rad[mask] -= rad[mask].mean()
        return lat, rad


def peak_to_peak(values: np.ndarray) -> float:
    """Écart crête-à-crête en ignorant les NaN (0 si vide)."""
    v = values[np.isfinite(values)]
    return float(v.max() - v.min()) if v.size else 0.0

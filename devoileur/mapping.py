"""Cartographie du voile et du saut sur un tour de roue.

Chaque mesure capteur est rangée dans une case angulaire (repère roue).
On moyenne les mesures de chaque case sur plusieurs tours, ce qui lisse le
bruit des VL6180X et permet de juger quand la carte est « sûre » : on
continue tant que l'incertitude du profil (à l'échelle d'un rayon) n'est pas
assez petite devant la tolérance (:meth:`RevolutionMap.uncertainty`).

Les mesures aberrantes (reflet, rayon passant devant le capteur, saleté)
sont écartées dès que la case a assez de mesures : écart à la moyenne de la
case supérieur à ``OUTLIER_SIGMA`` fois le bruit estimé (filtre de Hampel).
Le filtrage *physique* (ne garder que les déformées que des tensions de
rayons peuvent produire) est fait ensuite par :meth:`mechanics.RimModel.fit`.

Les valeurs brutes ne sont pas centrées (les capteurs ne le sont pas) :
on retire simplement la moyenne sur le tour. Seules les *variations* le long
de la jante comptent pour équilibrer la roue.
"""

import numpy as np

from .model import WheelGeometry, wrap180


class RevolutionMap:
    """Accumulateur de mesures par case angulaire."""

    OUTLIER_SIGMA = 4.0
    OUTLIER_MIN_COUNT = 6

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
        self.sumsq_rad = np.zeros(n)
        self.turns = 0.0
        self.outliers = 0
        self._noise = (float("inf"), float("inf"))
        self._since_noise = 0
        self._last_phi: float | None = None

    def add(self, phi_deg: float, lat_raw: float, rad_raw: float) -> None:
        """Ajoute une mesure prise à l'angle roue ``phi_deg``.

        ``lat_raw`` = (gauche − droite) / 2, ``rad_raw`` = −distance du capteur
        de saut ; tous deux à une constante près.
        """
        b = self.geom.bin_index(phi_deg)
        if self._last_phi is not None:
            self.turns += abs(float(wrap180(phi_deg - self._last_phi))) / 360.0
        self._last_phi = phi_deg
        n = self.count[b]
        if n >= self.OUTLIER_MIN_COUNT and np.isfinite(self._noise[0]):
            s_lat, s_rad = self._noise
            if (abs(lat_raw - self.sum_lat[b] / n) > self.OUTLIER_SIGMA * max(s_lat, 0.05) or
                    abs(rad_raw - self.sum_rad[b] / n) > self.OUTLIER_SIGMA * max(s_rad, 0.05)):
                self.outliers += 1
                return
        self._since_noise += 1
        if self._since_noise >= 200:          # bruit réestimé régulièrement
            self._since_noise = 0
            self._noise = self.noise()
        self.count[b] += 1
        self.sum_lat[b] += lat_raw
        self.sum_rad[b] += rad_raw
        self.sumsq_lat[b] += lat_raw * lat_raw
        self.sumsq_rad[b] += rad_raw * rad_raw

    @property
    def coverage(self) -> float:
        """Part des cases ayant au moins ``min_samples`` mesures."""
        return float(np.mean(self.count >= self.min_samples))

    def noise(self) -> tuple[float, float]:
        """Écart-type des mesures autour de la moyenne de leur case (voile, saut), en mm.

        Réunit le bruit des capteurs, l'imprécision de l'angle et ce qui ne se
        répète pas d'un tour à l'autre.
        """
        used = self.count >= 2
        dof = int(self.count[used].sum() - used.sum())
        if dof < 10:
            return float("inf"), float("inf")
        n = self.count[used]
        var_lat = (self.sumsq_lat[used] - self.sum_lat[used] ** 2 / n).sum() / dof
        var_rad = (self.sumsq_rad[used] - self.sum_rad[used] ** 2 / n).sum() / dof
        return float(np.sqrt(max(var_lat, 0.0))), float(np.sqrt(max(var_rad, 0.0)))

    def uncertainty(self, window_deg: float = 10.0) -> tuple[float, float]:
        """Incertitude (écart-type, mm) du profil moyenné sur ``window_deg``.

        C'est l'échelle qui compte : l'effet d'un rayon s'étale sur ~1,6
        espacement de rayons, le solveur ne voit pas les détails plus fins.
        Diminue comme 1/√(nombre de tours).
        """
        s_lat, s_rad = self.noise()
        per_window = self.count.sum() * window_deg / 360.0
        if per_window < 1 or not np.isfinite(s_lat):
            return float("inf"), float("inf")
        k = 1.0 / np.sqrt(per_window)
        return s_lat * k, s_rad * k

    def is_complete(self, min_turns: float, min_coverage: float,
                    precision: tuple[float, float] | None = None) -> bool:
        """Assez de tours, toutes les cases vues et, si demandé, profil assez précis."""
        if self.turns < min_turns or self.coverage < min_coverage:
            return False
        if precision is None:
            return True
        u_lat, u_rad = self.uncertainty()
        return u_lat <= precision[0] and u_rad <= precision[1]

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

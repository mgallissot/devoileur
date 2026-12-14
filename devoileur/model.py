"""Géométrie de la roue et modèle d'influence des rayons.

Conventions (utilisées dans tout le projet)
-------------------------------------------
* Angles en degrés. Le **repère roue** φ a son origine sur le rayon qui porte
  le marqueur ArUco (rayon n°01) et croît dans le sens trigonométrique vu
  depuis la caméra.
* Le **repère monde** (caméra) a son origine à 3 h, sens trigonométrique.
  ``rot`` est l'angle monde du rayon n°01 ; les capteurs sont fixes à
  ``sensor_angle_deg``. L'angle roue sous les capteurs vaut donc
  ``φ = sensor_angle − rot``.
* Voile (latéral) positif = la jante part vers le capteur **droit**.
* Saut (radial) positif = bosse vers l'extérieur.
* Rayons pairs (index 0, 2, ...) = côté gauche, impairs = côté droit.
* Index interne des rayons dans le sens trigonométrique (comme φ), mais
  **numéros affichés dans le sens horaire** : 01 (marqueur), 02, 03...

Modèle d'influence
------------------
Serrer un rayon d'un tour tire localement la jante vers sa bride (latéral)
et vers le moyeu (radial). L'effet est modélisé par une gaussienne angulaire
de largeur ~1,6 espacement de rayons, puis **centré** (moyenne retirée) :
on cherche à *équilibrer* la jante autour de sa position moyenne, pas à la
recentrer, ce qui rend le système insensible au fait que les capteurs ne
soient pas centrés.
"""

from dataclasses import dataclass

import numpy as np

LEFT_SIDE = -1
RIGHT_SIDE = +1


def wrap180(deg):
    """Ramène un angle (ou un tableau) dans [-180, 180[."""
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


@dataclass
class WheelGeometry:
    """Description géométrique de la roue et du banc."""

    n_spokes: int = 32
    rim_radius_mm: float = 300.0
    flange_radius_mm: float = 28.0
    flange_left_mm: float = -36.0     # position latérale de la bride gauche
    flange_right_mm: float = 22.0     # bride droite (roue arrière déportée)
    sensor_angle_deg: float = 90.0    # position des capteurs dans l'image (12 h)
    first_spoke_left: bool = True     # le rayon 01 (marqueur) part vers la bride gauche
    count_known: bool = True          # False tant que la caméra n'a pas compté les rayons
    n_bins: int = 180                 # résolution de la cartographie (2°)

    @property
    def spoke_spacing_deg(self) -> float:
        return 360.0 / self.n_spokes

    @property
    def bin_width_deg(self) -> float:
        return 360.0 / self.n_bins

    def spoke_angles_deg(self) -> np.ndarray:
        return np.arange(self.n_spokes) * self.spoke_spacing_deg

    def spoke_sides(self) -> np.ndarray:
        return np.array([self.side_of(i) for i in range(self.n_spokes)])

    def side_of(self, spoke: int) -> int:
        left = (spoke % 2 == 0) == self.first_spoke_left
        return LEFT_SIDE if left else RIGHT_SIDE

    def bin_centers_deg(self) -> np.ndarray:
        return (np.arange(self.n_bins) + 0.5) * self.bin_width_deg

    def bin_index(self, phi_deg: float) -> int:
        return int((phi_deg % 360.0) / self.bin_width_deg) % self.n_bins

    def spoke_at(self, phi_deg: float) -> int:
        """Rayon le plus proche de l'angle roue ``phi_deg``."""
        return int(round((phi_deg % 360.0) / self.spoke_spacing_deg)) % self.n_spokes

    def label(self, spoke: int) -> str:
        """Numéro affiché à l'opérateur : 01 = rayon du marqueur ArUco, puis
        02, 03... dans le **sens horaire** vu depuis la caméra.

        L'index interne ``spoke`` croît, lui, dans le sens trigonométrique
        (comme les angles φ) : le rayon d'index 1 est donc le n° ``n``.
        """
        if spoke % self.n_spokes == 0:
            return "01"
        if not self.count_known:
            return "?"                # numéro inconnu tant que le nombre de rayons ne l'est pas
        return f"{(-spoke) % self.n_spokes + 1:02d}"

    def index_of_label(self, number: int) -> int:
        """Index interne du rayon affiché sous le n° ``number`` (inverse de :meth:`label`)."""
        return (1 - int(number)) % self.n_spokes


class InfluenceModel:
    """Effet d'un tour d'écrou de chaque rayon sur le profil de la jante."""

    def __init__(self, geom: WheelGeometry, lat_mm_per_turn: float = 1.6,
                 rad_mm_per_turn: float = 0.45, width_spokes: float = 1.6):
        self.geom = geom
        self.lat_mm_per_turn = lat_mm_per_turn
        self.rad_mm_per_turn = rad_mm_per_turn
        self.width_spokes = width_spokes

    @property
    def width_deg(self) -> float:
        # recalculé à chaque fois : le nombre de rayons peut changer (détection auto)
        return self.width_spokes * self.geom.spoke_spacing_deg

    def kernel(self, phi_deg: np.ndarray) -> np.ndarray:
        """Matrice (len(phi), n_spokes) de l'influence brute (gaussienne)."""
        d = wrap180(np.asarray(phi_deg)[:, None] - self.geom.spoke_angles_deg()[None, :])
        return np.exp(-0.5 * (d / self.width_deg) ** 2)

    def matrices(self, phi_deg: np.ndarray | None = None):
        """Matrices d'influence (latérale, radiale), colonnes centrées.

        ``A_lat @ turns`` donne le déplacement latéral (mm) aux angles ``phi``
        pour un vecteur de tours d'écrou (+ = serrer).
        """
        phi = self.geom.bin_centers_deg() if phi_deg is None else phi_deg
        k = self.kernel(phi)
        a_lat = k * self.geom.spoke_sides()[None, :] * self.lat_mm_per_turn
        a_rad = -k * self.rad_mm_per_turn
        a_lat -= a_lat.mean(axis=0, keepdims=True)
        a_rad -= a_rad.mean(axis=0, keepdims=True)
        return a_lat, a_rad

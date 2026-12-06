"""Réglages de l'atelier : tolérances, vitesses de rotation, critères de cartographie."""

from dataclasses import dataclass


@dataclass
class Settings:
    """Paramètres de fonctionnement (à exposer plus tard dans un écran de réglages)."""

    # Tolérances de fin de dévoilage, en mm crête-à-crête sur un tour.
    lat_tolerance_mm: float = 0.5
    rad_tolerance_mm: float = 0.6

    # Vitesse de rotation (°/s) : jauge seulement. Une mesure est gardée tant
    # que l'angle de la roue est connu (repères suivis) ; c'est l'opérateur
    # qui règle sa vitesse pour que les repères restent détectés.
    speed_min: float = 18.0
    speed_max: float = 65.0
    speed_reject: float = 95.0
    speed_gauge_max: float = 120.0

    # Critères de fin de cartographie : on tourne jusqu'à ce que le profil soit
    # sûr, c.-à-d. que son incertitude (à l'échelle d'un rayon) soit petite
    # devant la tolérance ; au plus max_turns tours.
    min_turns: float = 3.0          # tours complets minimum
    max_turns: float = 20.0         # on s'arrête là même si la précision n'est pas atteinte
    min_coverage: float = 0.97      # part des cases angulaires assez mesurées
    min_samples_per_bin: int = 2
    precision_ratio: float = 8.0    # incertitude visée = tolérance / precision_ratio

    @property
    def precision_mm(self) -> tuple[float, float]:
        """Incertitude visée (voile, saut) en mm."""
        return (self.lat_tolerance_mm / self.precision_ratio,
                self.rad_tolerance_mm / self.precision_ratio)

    # Pilotage des corrections.
    turn_quantum: float = 0.125     # plus petite action proposée : 1/8 de tour
    max_turns_per_spoke: float = 1.0
    align_tolerance_deg: float = 2.0

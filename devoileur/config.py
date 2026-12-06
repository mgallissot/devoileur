"""Réglages de l'atelier : tolérances, vitesses de rotation, critères de cartographie."""

from dataclasses import dataclass


@dataclass
class Settings:
    """Paramètres de fonctionnement (à exposer plus tard dans un écran de réglages)."""

    # Tolérances de fin de dévoilage, en mm crête-à-crête sur un tour.
    lat_tolerance_mm: float = 0.5
    rad_tolerance_mm: float = 0.6

    # Vitesse de rotation conseillée à l'opérateur (°/s).
    # Les VL6180X fournissent ~50 mesures/s : à 40 °/s on obtient ~1 mesure
    # par case de 1° ; au-delà de speed_reject les mesures sont ignorées.
    speed_min: float = 18.0
    speed_max: float = 65.0
    speed_reject: float = 95.0
    speed_gauge_max: float = 120.0

    # Critères de fin de cartographie.
    min_turns: float = 2.0          # tours complets minimum
    min_coverage: float = 0.97      # part des cases angulaires assez mesurées
    min_samples_per_bin: int = 2

    # Pilotage des corrections.
    turn_quantum: float = 0.125     # plus petite action proposée : 1/8 de tour
    max_turns_per_spoke: float = 1.0
    align_tolerance_deg: float = 2.0

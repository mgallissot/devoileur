"""Calcul des corrections rayon par rayon.

On cherche le vecteur ``x`` (tours d'écrou par rayon, + = serrer) qui
annule au mieux le profil mesuré, au sens des moindres carrés :

    min  ‖A_lat·x + voile‖² + w²‖A_rad·x + saut‖² + λ‖x‖²

Le terme λ (ridge) préfère les petites actions réparties plutôt que de gros
tours sur un seul rayon, et rend le problème bien posé. Le résultat est
arrondi au 1/8 de tour (précision réaliste d'une clé à rayons) puis on
recalcule le profil prévu après corrections, que l'interface affiche en
pointillés.

Comme le modèle d'influence est centré, la solution *équilibre* la jante :
elle ne cherche pas à la ramener au milieu des capteurs.
"""

from dataclasses import dataclass, field

import numpy as np

from .mapping import peak_to_peak
from .model import InfluenceModel, WheelGeometry, LEFT_SIDE

_FRACTIONS = {1: "⅛", 2: "¼", 3: "⅜", 4: "½", 5: "⅝", 6: "¾", 7: "⅞"}


def format_turns(turns: float) -> str:
    """« ¼ tour », « 1 ⅛ tour »… (valeur absolue, au 1/8 près)."""
    eighths = int(round(abs(turns) * 8))
    whole, frac = divmod(eighths, 8)
    parts = []
    if whole:
        parts.append(str(whole))
    if frac:
        parts.append(_FRACTIONS[frac])
    return (" ".join(parts) or "0") + " tour"


@dataclass
class SpokeAction:
    """Une consigne pour l'opérateur."""

    spoke: int
    side: int
    turns: float          # + = serrer, − = desserrer
    angle_deg: float      # position du rayon dans le repère roue
    label: str = ""       # numéro affiché à l'opérateur (« 01 »...)

    @property
    def tighten(self) -> bool:
        return self.turns > 0

    @property
    def verb(self) -> str:
        return "Serrer" if self.tighten else "Desserrer"

    @property
    def side_name(self) -> str:
        return "gauche" if self.side == LEFT_SIDE else "droite"

    @property
    def amount(self) -> str:
        return format_turns(self.turns)


@dataclass
class CorrectionPlan:
    """Résultat du calcul : actions + profils avant / prévus après."""

    actions: list[SpokeAction] = field(default_factory=list)
    lat_before: np.ndarray | None = None
    rad_before: np.ndarray | None = None
    lat_after: np.ndarray | None = None
    rad_after: np.ndarray | None = None

    @property
    def lat_pp_before(self) -> float:
        return peak_to_peak(self.lat_before)

    @property
    def rad_pp_before(self) -> float:
        return peak_to_peak(self.rad_before)

    @property
    def lat_pp_after(self) -> float:
        return peak_to_peak(self.lat_after)

    @property
    def rad_pp_after(self) -> float:
        return peak_to_peak(self.rad_after)


def _solve(a_lat, a_rad, lat, rad, cols, ridge, radial_weight):
    """Moindres carrés régularisés restreints aux rayons ``cols``."""
    k = len(cols)
    a = np.vstack([a_lat[:, cols], radial_weight * a_rad[:, cols], np.sqrt(ridge) * np.eye(k)])
    b = np.concatenate([-lat, -radial_weight * rad, np.zeros(k)])
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    return x


def compute_plan(geom: WheelGeometry, model: InfluenceModel, lat: np.ndarray,
                 rad: np.ndarray, quantum: float = 0.125, max_turns: float = 1.0,
                 max_actions: int = 10, ridge: float = 0.02,
                 radial_weight: float = 0.5) -> CorrectionPlan:
    """Calcule les corrections à partir des profils cartographiés.

    Deux passes, pour rester praticable par un humain :

    1. solution régularisée sur tous les rayons → repère les rayons utiles ;
    2. on ne garde que les ``max_actions`` rayons les plus influents et on
       résout à nouveau sur ce sous-ensemble (solution parcimonieuse).

    Le reste du défaut est traité à l'itération suivante, après vérification.
    """
    mask = np.isfinite(lat) & np.isfinite(rad)
    plan = CorrectionPlan(lat_before=lat.copy(), rad_before=rad.copy())
    if mask.sum() < geom.n_bins // 2:
        plan.lat_after, plan.rad_after = lat.copy(), rad.copy()
        return plan

    a_lat, a_rad = model.matrices()
    a_lat_m, a_rad_m = a_lat[mask], a_rad[mask]
    n = geom.n_spokes
    x_all = _solve(a_lat_m, a_rad_m, lat[mask], rad[mask], np.arange(n), ridge, radial_weight)
    order = np.argsort(-np.abs(x_all))
    cols = np.sort(order[:max_actions][np.abs(x_all[order[:max_actions]]) >= quantum / 2])
    x = np.zeros(n)
    if cols.size:
        x[cols] = _solve(a_lat_m, a_rad_m, lat[mask], rad[mask], cols, ridge, radial_weight)
    x = np.clip(np.round(x / quantum) * quantum, -max_turns, max_turns)

    def predict(profile, mat):
        out = np.full_like(profile, np.nan)
        out[mask] = profile[mask] + mat[mask] @ x
        out[mask] -= out[mask].mean()
        return out

    plan.lat_after = predict(lat, a_lat)
    plan.rad_after = predict(rad, a_rad)
    angles = geom.spoke_angles_deg()
    plan.actions = [SpokeAction(i, geom.side_of(i), float(x[i]), float(angles[i]), geom.label(i))
                    for i in range(n) if abs(x[i]) >= quantum / 2]
    return plan

"""Calcul des corrections, par groupes de trois ou cinq rayons.

Un monteur ne tourne jamais un rayon isolé : il agit sur **un groupe de rayons
voisins** centré sur le défaut, symétrique (deux rayons à même distance du
centre reçoivent toujours la même consigne). Un défaut court se reprend sur
trois rayons, un défaut large sur cinq :

* **voile court** — centre +c, voisins −c/2 (par ex. +¼, −⅛, −⅛) ;
* **voile large** — +c/2, −c, +c, −c, +c/2 (par ex. +⅛, −¼, +¼, −¼, +⅛) :
  les cinq rayons tirent la jante du même côté sur une plus grande longueur ;
* **saut court** — centre +c, voisins +c/2 (par ex. +¼, +⅛, +⅛) ;
* **saut large** — +c/2, +c, +c, +c, +c/2.

Dans un geste de voile, la tension ajoutée d'un côté est retirée de l'autre :
pas de saut créé. Dans un geste de saut, les tractions latérales s'annulent :
pas de voile créé. Le centre est arrondi au ¼ de tour pour que les autres
rayons tombent pile au ⅛. Les groupes d'un même tour **ne se chevauchent
pas** : chaque rayon appartient à un seul groupe.

Les tours par rayon s'écrivent ``x = G·c``, où ``G`` contient, pour chaque
rayon central possible, ses quatre gestes (voile/saut, court/large) et ``c``
leurs amplitudes. On cherche ``c`` au sens des moindres carrés :

    min  ‖(A_lat·x + voile)/tol_voile‖² + ‖(A_rad·x + saut)/tol_saut‖²
         + μ·[(Σ x_gauche)² + (Σ x_droite)²] + λ‖c‖²   (c restreint à quelques groupes)
         + γ·‖(d + r·x)/tol_tension‖²       (si les tensions ont été mesurées)

* voile et saut sont jugés **chacun par rapport à sa tolérance** ;
* le terme μ garde la **tension moyenne de chaque côté** (déport). Il reste
  faible : un groupe de voile déplace forcément un peu de tension d'un côté
  à l'autre ;
* le terme λ (ridge) rend le problème bien posé ;
* le terme γ **homogénéise les tensions** : ``d`` = écart relatif de chaque
  rayon mesuré à la moyenne de son côté (au son, :mod:`devoileur.tension`),
  ``r`` = ΔT/T d'un tour d'écrou. Il est pondéré pour qu'un rayon à sa
  tolérance de tension « coûte » autant qu'une jante à sa tolérance de voile.

Les groupes sont choisis un à un, comme le ferait un monteur (voir
:func:`_pursuit`) : celui qui réduit le plus le défaut restant, puis on
réajuste tous les groupes retenus, etc. Les matrices viennent du modèle
mécanique (:mod:`devoileur.mechanics`). Les consignes sont arrondies au 1/8
de tour (précision réaliste d'une clé à rayons). On recalcule ensuite le
profil prévu après corrections, que l'interface affiche en pointillés.

Comme le modèle d'influence est centré, la solution *équilibre* la jante :
elle ne cherche pas à la ramener au milieu des capteurs.
"""

from dataclasses import dataclass, field

import numpy as np

from .mapping import peak_to_peak
from .model import WheelGeometry, LEFT_SIDE

MIN_GAIN = 0.001  # un geste de plus doit réduire le défaut d'au moins 0,1 % du départ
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
    tension: float | None = None        # écart de tension avant (relatif), si mesuré
    tension_after: float | None = None  # écart prévu après la correction
    group: str = ""       # groupe de rayons auquel appartient le rayon
    group_center: int = -1  # rayon central de ce groupe (index interne)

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
    def effect(self) -> str:
        """Sens dans lequel la jante bouge : serrer tire vers la bride du rayon et vers
        le moyeu ; desserrer, l'inverse."""
        other = "droite" if self.side == LEFT_SIDE else "gauche"
        if self.tighten:
            return f"jante → vers la {self.side_name.upper()} et vers le moyeu"
        return f"jante → vers la {other.upper()} et vers l'extérieur"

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
    tension_before: np.ndarray | None = None   # écarts relatifs de tension (NaN = non mesuré)
    tension_after: np.ndarray | None = None

    @staticmethod
    def _spread(d) -> float:
        if d is None:
            return 0.0
        d = d[np.isfinite(d)]
        return float(np.max(np.abs(d))) if d.size else 0.0

    @property
    def tension_spread_before(self) -> float:
        return self._spread(self.tension_before)

    @property
    def tension_spread_after(self) -> float:
        return self._spread(self.tension_after)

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


# (voile ?, poids du centre vers l'extérieur) : le poids k s'applique aux deux
# rayons à distance k du centre
SHAPES = (
    (True, (1.0, -0.5)),                 # voile court : +1, −½ −½
    (False, (1.0, 0.5)),                 # saut court  : +1, +½ +½
    (True, (1.0, -1.0, 0.5)),            # voile large : +½ −1 +1 −1 +½
    (False, (1.0, 1.0, 0.5)),            # saut large  : +½ +1 +1 +1 +½
)


@dataclass(frozen=True)
class Gesture:
    center: int
    lateral: bool
    spokes: tuple[int, ...]      # dans l'ordre du tour de roue

    @property
    def width(self) -> int:
        return len(self.spokes)


def gestures(n: int) -> tuple[np.ndarray, list[Gesture]]:
    """Dictionnaire des gestes : matrice ``G`` (n × 4n), une colonne par geste
    (voir :data:`SHAPES`) et par rayon central, et la description de chaque colonne."""
    cols, specs = [], []
    for i in range(n):
        for lateral, weights in SHAPES:
            col = np.zeros(n)
            r = len(weights) - 1
            for k, w in enumerate(weights):
                col[(i - k) % n] = w
                col[(i + k) % n] = w
            cols.append(col)
            specs.append(Gesture(i, lateral, tuple((i + k) % n for k in range(-r, r + 1))))
    return np.array(cols).T, specs


def group_spokes(n: int, center: int, width: int = 3) -> tuple[int, ...]:
    """Les rayons d'un groupe, dans l'ordre du tour de roue."""
    r = width // 2
    return tuple((center + k) % n for k in range(-r, r + 1))


def _system(a_lat, a_rad, lat, rad, sides, balance, tol_lat, tol_rad, tension=None):
    """Système pondéré ``M·x ≈ b`` (x = tours par rayon), et l'échelle de ses colonnes.

    ``tension`` : None, ou (d, r, tol) — écarts relatifs mesurés (NaN = inconnu),
    ΔT/T par tour, tolérance relative.
    """
    al, ar = a_lat / tol_lat, a_rad / tol_rad
    scale = float(np.mean(np.sum(al * al, axis=0) + np.sum(ar * ar, axis=0)))
    bal = np.vstack([(sides < 0).astype(float), (sides > 0).astype(float)])
    rows = [al, ar, np.sqrt(balance * scale) * bal]
    rhs = [-lat / tol_lat, -rad / tol_rad, np.zeros(2)]
    if tension is not None:
        d, r, tol = tension
        known = np.where(np.isfinite(d))[0]
        if known.size:
            # un rayon à sa tolérance pèse comme une case de profil à sa tolérance,
            # ramené au nombre de cases : les deux objectifs ont le même poids
            w = np.sqrt((lat.size + rad.size) / (2.0 * known.size))
            at = np.zeros((known.size, len(sides)))
            at[np.arange(known.size), known] = w * r[known] / tol
            rows.append(at)
            rhs.append(-w * d[known] / tol)
    return np.vstack(rows), np.concatenate(rhs), scale


def _pursuit(mg, b, specs, max_spokes, ridge, scale, prudence, quantum,
             min_gain=MIN_GAIN):
    """Choix glouton des groupes (poursuite orthogonale), comme le ferait un monteur :
    le groupe qui réduit le plus le défaut restant (court ou large selon la forme
    du défaut), puis on réajuste tous les groupes retenus, et ainsi de suite tant
    que le gain est notable. Chaque groupe est un geste pur (voile **ou** saut) ;
    les groupes ne partagent aucun rayon et touchent au plus ``max_spokes``
    rayons en tout. Renvoie (amplitudes c, colonnes de ``G`` retenues)."""
    c = np.zeros(mg.shape[1])
    norms = np.sqrt(np.sum(mg * mg, axis=0))
    norms[norms == 0] = np.inf
    chosen, touched = [], set()
    cost0 = cost = float(b @ b)
    reg = ridge * scale
    while True:
        res = b - mg @ c
        score = np.abs(mg.T @ res) / norms
        best = None
        for j in np.argsort(-score):
            if score[j] <= 0:
                break
            sp = set(specs[j].spokes)
            if not touched & sp and len(touched) + len(sp) <= max_spokes:
                best = int(j)
                break
        if best is None:
            break
        trial = chosen + [best]
        a = mg[:, trial]
        ct = np.linalg.solve(a.T @ a + reg * np.eye(len(trial)), a.T @ b)
        new_cost = float(np.sum((b - a @ ct) ** 2))
        # centre arrondi au ¼ (autres rayons au ⅛) : en deçà, le groupe disparaît
        if cost - new_cost < min_gain * cost0 or abs(prudence * ct[-1]) < quantum:
            break
        chosen, cost = trial, new_cost
        touched |= set(specs[best].spokes)
        c[:] = 0
        c[chosen] = ct
    return c, chosen


def compute_plan(geom: WheelGeometry, model, lat: np.ndarray,
                 rad: np.ndarray, quantum: float = 0.125, max_turns: float = 1.0,
                 max_actions: int = 12, ridge: float = 0.01, balance: float = 0.1,
                 tol_lat: float = 0.5, tol_rad: float = 0.6,
                 prudence: float = 1.0, tension_dev: np.ndarray | None = None,
                 tension_rel: np.ndarray | None = None,
                 tol_tension: float = 0.15) -> CorrectionPlan:
    """Calcule les corrections à partir des profils cartographiés.

    Les corrections sont des groupes de trois ou cinq rayons choisis un à un (voir
    :func:`_pursuit`), sans rayon commun, au plus ``max_actions`` rayons en tout.

    Le reste du défaut est traité à l'itération suivante, après vérification.
    ``prudence`` (< 1) ne propose qu'une fraction de la correction calculée,
    tant que la raideur réelle de la jante n'a pas été mesurée : mieux vaut
    rester en deçà que dépasser.

    ``tension_dev`` / ``tension_rel`` : écarts relatifs de tension mesurés et
    ΔT/T par tour (voir :mod:`devoileur.tension`) ; None = tensions inconnues.
    """
    mask = np.isfinite(lat) & np.isfinite(rad)
    plan = CorrectionPlan(lat_before=lat.copy(), rad_before=rad.copy())
    has_t = tension_dev is not None and tension_rel is not None and np.isfinite(tension_dev).any()
    tension = (tension_dev, tension_rel, tol_tension) if has_t else None
    if has_t:
        plan.tension_before = tension_dev.copy()
    if mask.sum() < geom.n_bins // 2:
        plan.lat_after, plan.rad_after = lat.copy(), rad.copy()
        plan.tension_after = plan.tension_before
        return plan

    a_lat, a_rad = model.matrices()
    a_lat_m, a_rad_m = a_lat[mask], a_rad[mask]
    n = geom.n_spokes
    sides = geom.spoke_sides()
    gmat, specs = gestures(n)
    m, b, scale = _system(a_lat_m, a_rad_m, lat[mask], rad[mask], sides, balance,
                          tol_lat, tol_rad, tension)
    c, chosen = _pursuit(m @ gmat, b, specs, max(3, max_actions), ridge, scale, prudence,
                         quantum)
    x = np.zeros(n)
    groups = []                                # gestes retenus, avec tours au centre
    for j in chosen:
        # tours au centre : limités à max_turns, arrondis au ¼ → autres rayons pile au ⅛
        amp = float(np.clip(prudence * c[j], -max_turns, max_turns))
        amp = float(np.round(amp / (2 * quantum)) * 2 * quantum)
        if amp:
            x += gmat[:, j] * amp
            groups.append(specs[j])

    def predict(profile, mat):
        out = np.full_like(profile, np.nan)
        out[mask] = profile[mask] + mat[mask] @ x
        out[mask] -= out[mask].mean()
        return out

    plan.lat_after = predict(lat, a_lat)
    plan.rad_after = predict(rad, a_rad)
    if has_t:
        after = tension_dev + tension_rel * x
        for s in (-1, 1):                     # toujours par rapport à la moyenne du côté
            m = (sides == s) & np.isfinite(after)
            if m.sum() >= 2:
                after[m] -= after[m].mean()
        plan.tension_after = after

    angles = geom.spoke_angles_deg()

    def t(arr, i):
        return None if arr is None or not np.isfinite(arr[i]) else float(arr[i])

    plan.actions = []
    groups.sort(key=lambda g: g.center)
    for k, g in enumerate(groups, start=1):
        i = g.center
        kind = "voile" if g.lateral else "saut"
        span = f"{geom.label(g.spokes[0])}→{geom.label(g.spokes[-1])}"
        head = f"groupe {k}/{len(groups)} · {kind} {span} ({g.width} rayons)"
        for sp in g.spokes:
            role = "centre" if sp == i else "voisin"
            plan.actions.append(SpokeAction(
                sp, geom.side_of(sp), float(x[sp]), float(angles[sp]), geom.label(sp),
                t(plan.tension_before, sp), t(plan.tension_after, sp),
                f"{head} · {role}", i))
    return plan

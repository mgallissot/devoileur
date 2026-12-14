"""Modèle mécanique de la roue : effet d'un tour d'écrou sur la jante.

Principe
--------
La jante est une **poutre circulaire posée sur une fondation élastique** :
les rayons, tendus, se comportent comme des ressorts répartis le long de la
jante (modèle de Winkler / Hetényi, classique pour les roues à rayons).

Serrer un rayon d'un tour raccourcit sa longueur libre d'un pas de filetage
(≈ 0,45 mm pour un rayon de 2 mm). Ce raccourcissement se partage entre
l'allongement du rayon et l'enfoncement local de la jante :

    ΔT = k_rayon · pas / (1 + k_rayon · c_jante)

``k_rayon = E·A/L`` est la raideur axiale du rayon, ``c_jante`` la souplesse
locale de la jante dans l'axe du rayon. La force ΔT tire la jante :

* **latéralement**, vers la bride du rayon, avec ΔT·sin α (α = angle du
  rayon avec le plan de la roue, donné par le déport de la bride) ;
* **radialement**, vers le moyeu, avec ΔT·cos α.

Sur une fondation élastique, une force ponctuelle F donne la déformée

    w(x) = F·β/(2k) · e^(−β|x|) · (cos β|x| + sin β|x|),   β = (k / 4EI)^¼

où ``k`` est la raideur des rayons par mètre de jante et ``EI`` la raideur en
flexion de la jante. Conséquences, bien connues des monteurs :

* **latéralement**, une jante acier est raide devant la raideur latérale des
  rayons (faible angle α) : l'effet d'un rayon s'étale sur ±3 à 4 rayons, et
  la jante part même un peu **dans l'autre sens** plus loin (lobe négatif) ;
* **radialement**, les rayons sont très raides dans leur axe : l'effet est
  très **local** (≈ un espacement de rayons) et faible par tour ;
* serrer **une paire** gauche + droite au même endroit tire la jante vers le
  moyeu sans la déplacer latéralement (saut) ; serrer d'un côté et desserrer
  de l'autre la déplace latéralement sans toucher au saut (voile).

Les valeurs de la jante (acier par défaut) sont des ordres de grandeur ; les
gains réels sont **réajustés automatiquement** après chaque vérification, en
comparant l'effet mesuré des corrections à l'effet prévu (:meth:`RimModel.identify`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .model import WheelGeometry, wrap180


@dataclass(frozen=True)
class RimMaterial:
    """Raideurs de flexion d'une section de jante."""

    name: str
    young_pa: float          # module d'Young
    i_lat_m4: float          # inertie en flexion hors plan (voile)
    i_rad_m4: float          # inertie en flexion dans le plan (saut)

    @property
    def ei_lat(self) -> float:
        return self.young_pa * self.i_lat_m4

    @property
    def ei_rad(self) -> float:
        return self.young_pa * self.i_rad_m4


# Jante acier simple paroi (profil en U ~22 × 10 mm, tôle 0,8 mm)
STEEL = RimMaterial("acier", 200e9, 2.6e-9, 3.5e-10)
# Jante aluminium à double paroi (pour comparaison)
ALUMINIUM = RimMaterial("aluminium", 70e9, 3.2e-9, 1.4e-9)
MATERIALS = {"acier": STEEL, "aluminium": ALUMINIUM}


@dataclass(frozen=True)
class SpokeSpec:
    diameter_mm: float = 2.0
    young_pa: float = 210e9          # acier inox
    thread_mm: float = 0.4536        # pas d'un rayon de 2 mm (56 filets/pouce)
    tension_n: float = 900.0         # tension moyenne d'une roue montée


@dataclass(frozen=True)
class SideMechanics:
    """Grandeurs mécaniques des rayons d'un côté (gauche ou droit)."""

    length_m: float
    sin_a: float
    cos_a: float
    tension_per_turn_n: float        # ΔT pour un tour d'écrou
    lat_mm_per_turn: float           # déplacement latéral de la jante au droit du rayon
    rad_mm_per_turn: float           # déplacement radial (vers le moyeu)


class RimModel:
    """Matrices d'influence physiques ; même interface que :class:`model.InfluenceModel`."""

    def __init__(self, geom: WheelGeometry, material: RimMaterial = STEEL,
                 spoke: SpokeSpec = SpokeSpec(), gain_lat: float = 1.0, gain_rad: float = 1.0):
        self.geom, self.material, self.spoke = geom, material, spoke
        self.gain_lat, self.gain_rad = gain_lat, gain_rad

    # --- grandeurs physiques ------------------------------------------------------------
    def _side(self, offset_mm: float, k_lat: float, k_rad: float, beta_lat: float,
              beta_rad: float) -> SideMechanics:
        g, sp = self.geom, self.spoke
        r = g.rim_radius_mm / 1000
        radial = r - g.flange_radius_mm / 1000
        length = math.hypot(radial, offset_mm / 1000)
        sin_a, cos_a = abs(offset_mm / 1000) / length, radial / length
        area = math.pi * (sp.diameter_mm / 2000) ** 2
        k_spoke = sp.young_pa * area / length
        c_lat = beta_lat / (2 * k_lat)                 # souplesse locale de la jante (m/N)
        c_rad = beta_rad / (2 * k_rad)
        c_axis = cos_a ** 2 * c_rad + sin_a ** 2 * c_lat
        dt = k_spoke * sp.thread_mm / 1000 / (1 + k_spoke * c_axis)
        return SideMechanics(length, sin_a, cos_a, dt,
                             dt * sin_a * c_lat * 1000, dt * cos_a * c_rad * 1000)

    def foundation(self):
        """(k_lat, k_rad, β_lat, β_rad) : raideur des rayons par mètre de jante et β."""
        g, sp = self.geom, self.spoke
        r = g.rim_radius_mm / 1000
        spacing = 2 * math.pi * r / g.n_spokes
        area = math.pi * (sp.diameter_mm / 2000) ** 2
        k_lat = k_rad = 0.0
        for off in (g.flange_left_mm, g.flange_right_mm):       # un rayon sur deux de chaque côté
            radial = r - g.flange_radius_mm / 1000
            length = math.hypot(radial, off / 1000)
            sin_a, cos_a = abs(off / 1000) / length, radial / length
            k_spoke = sp.young_pa * area / length
            # raideur latérale : composante axiale + raideur « de corde » due à la tension
            k_lat += 0.5 * (k_spoke * sin_a ** 2 + sp.tension_n / length) / spacing
            k_rad += 0.5 * k_spoke * cos_a ** 2 / spacing
        beta_lat = (k_lat / (4 * self.material.ei_lat)) ** 0.25
        beta_rad = (k_rad / (4 * self.material.ei_rad)) ** 0.25
        return k_lat, k_rad, beta_lat, beta_rad

    def sides(self) -> tuple[SideMechanics, SideMechanics]:
        """(gauche, droite)."""
        f = self.foundation()
        return self._side(self.geom.flange_left_mm, *f), self._side(self.geom.flange_right_mm, *f)

    def tension_rel_per_turn(self, nominal_n: float = 1000.0) -> np.ndarray:
        """ΔT/T d'un tour d'écrou, pour chaque rayon.

        ``nominal_n`` : tension du côté le plus tendu. L'autre côté s'en déduit
        par l'équilibre latéral au moyeu (T_g·sin α_g = T_d·sin α_d) : sur une
        roue arrière, le côté le plus incliné est le moins tendu.
        """
        left, right = self.sides()
        s_min = min(left.sin_a, right.sin_a)
        t_left, t_right = nominal_n * s_min / left.sin_a, nominal_n * s_min / right.sin_a
        sides = self.geom.spoke_sides()
        return np.where(sides < 0, left.tension_per_turn_n / t_left,
                        right.tension_per_turn_n / t_right)

    @property
    def lat_mm_per_turn(self) -> float:
        left, right = self.sides()
        return self.gain_lat * (left.lat_mm_per_turn + right.lat_mm_per_turn) / 2

    @property
    def rad_mm_per_turn(self) -> float:
        left, right = self.sides()
        return self.gain_rad * (left.rad_mm_per_turn + right.rad_mm_per_turn) / 2

    @property
    def width_deg(self) -> float:
        """Demi-largeur de l'effet latéral (premier passage par zéro), en degrés."""
        beta_lat = self.foundation()[2]
        return math.degrees(0.75 * math.pi / beta_lat / (self.geom.rim_radius_mm / 1000))

    # --- matrices -------------------------------------------------------------------------
    def _shape(self, d_deg: np.ndarray, beta: float) -> np.ndarray:
        """Déformée normalisée (1 au droit du rayon), fermée sur le cercle (images ±2 tours)."""
        r = self.geom.rim_radius_mm / 1000
        circ = 2 * math.pi * r
        x = np.abs(np.radians(np.asarray(d_deg)) * r)
        out = np.zeros_like(x, dtype=float)
        for k in range(-2, 3):
            xx = np.abs(x + k * circ)
            out += np.exp(-beta * xx) * (np.cos(beta * xx) + np.sin(beta * xx))
        return out

    def matrices(self, phi_deg: np.ndarray | None = None):
        """(A_lat, A_rad) : déplacement (mm) aux angles ``phi`` pour 1 tour par rayon.

        Colonnes centrées (moyenne retirée) : on équilibre la jante, on ne
        cherche pas à la recentrer (les capteurs ne sont pas centrés).
        """
        g = self.geom
        phi = g.bin_centers_deg() if phi_deg is None else np.asarray(phi_deg)
        d = wrap180(phi[:, None] - g.spoke_angles_deg()[None, :])
        _, _, beta_lat, beta_rad = self.foundation()
        left, right = self.sides()
        sides = g.spoke_sides()
        lat_amp = np.where(sides < 0, left.lat_mm_per_turn, right.lat_mm_per_turn) * sides
        rad_amp = np.where(sides < 0, left.rad_mm_per_turn, right.rad_mm_per_turn)
        a_lat = self.gain_lat * self._shape(d, beta_lat) * lat_amp[None, :]
        a_rad = -self.gain_rad * self._shape(d, beta_rad) * rad_amp[None, :]
        a_lat -= a_lat.mean(axis=0, keepdims=True)
        a_rad -= a_rad.mean(axis=0, keepdims=True)
        return a_lat, a_rad

    # --- filtrage et identification ---------------------------------------------------------
    def fit(self, lat: np.ndarray, rad: np.ndarray, ridge: float = 1e-3):
        """Part *physique* des profils mesurés (filtrage par le modèle).

        Projette chaque profil sur les déformées que des variations de tension
        peuvent produire. Le bruit des capteurs, les reflets et les défauts
        propres de la jante (soudure, choc, saleté) ne s'y projettent pas :
        ils restent dans le résidu. Renvoie (voile filtré, saut filtré).
        """
        a_lat, a_rad = self.matrices()
        out = []
        for prof, a in ((lat, a_lat), (rad, a_rad)):
            m = np.isfinite(prof)
            filt = np.full_like(prof, np.nan)
            if m.sum() >= self.geom.n_bins // 2:
                am = a[m]
                lam = ridge * float(np.mean(np.sum(am * am, axis=0)))
                x = np.linalg.solve(am.T @ am + lam * np.eye(am.shape[1]), am.T @ (prof[m] - prof[m].mean()))
                filt[m] = am @ x
            out.append(filt)
        return out[0], out[1]

    def diagnose(self, before: tuple, after: tuple, turns: np.ndarray, max_shift_deg: float = 17.0):
        """Les corrections ont-elles bougé la jante comme prévu ?

        Compare la variation mesurée (après − avant, profils bruts) à la
        variation prévue sous plusieurs hypothèses : configuration actuelle,
        roue vue en miroir (numérotation à l'envers), décalage angulaire de
        quelques degrés. Pour chacune, gain voile et gain saut ajustés (signe
        libre) et part de la variation expliquée. Un gain de voile négatif
        dans la bonne géométrie = côtés gauche/droite inversés ; un gain de
        saut négatif = sens du saut inversé.
        """
        a_lat, a_rad = self.matrices()
        n = self.geom.n_bins
        bw = self.geom.bin_width_deg
        preds = (a_lat @ turns, a_rad @ turns)
        meas = []
        for i in range(2):
            d = np.asarray(after[i], float) - np.asarray(before[i], float)
            meas.append(d)
        m = np.isfinite(meas[0]) & np.isfinite(meas[1])
        if m.sum() < n // 2:
            return None
        dl, dr = (d[m] - d[m].mean() for d in meas)
        total = float(dl @ dl + dr @ dr)
        if total <= 0:
            return None
        hyps = []
        idx = np.arange(n)
        for mirror in (False, True):
            src = (n - 1 - idx) if mirror else idx
            for sh in range(-int(max_shift_deg / bw), int(max_shift_deg / bw) + 1):
                k = (src - sh) % n
                pl, pr = preds[0][k][m], preds[1][k][m]
                pl, pr = pl - pl.mean(), pr - pr.mean()
                gl = float(dl @ pl / (pl @ pl)) if pl @ pl > 0 else 0.0
                gr = float(dr @ pr / (pr @ pr)) if pr @ pr > 0 else 0.0
                expl = (gl * gl * float(pl @ pl) + gr * gr * float(pr @ pr)) / total
                hyps.append(dict(mirror=mirror, shift_deg=sh * bw, gain_lat=gl, gain_rad=gr,
                                 explained=expl))
        nominal = next(h for h in hyps if not h["mirror"] and h["shift_deg"] == 0)
        best = max(hyps, key=lambda h: h["explained"])
        pred_pp = float(np.ptp(preds[0][m])) if m.any() else 0.0
        return dict(nominal=nominal, best=best, pred_lat_pp=pred_pp,
                    meas_lat_pp=float(np.ptp(dl)), meas_rad_pp=float(np.ptp(dr)))

    def identify(self, before: tuple, after: tuple, turns: np.ndarray,
                 lo: float = 0.3, hi: float = 3.0) -> tuple[float, float]:
        """Réajuste les gains d'après l'effet mesuré des corrections appliquées.

        ``before`` / ``after`` : profils (voile, saut) avant et après ;
        ``turns`` : tours réellement appliqués par rayon. Renvoie les facteurs
        appliqués (voile, saut) ; 1 si l'effet est trop faible pour conclure.
        """
        a_lat, a_rad = self.matrices()
        factors = []
        for i, a in enumerate((a_lat, a_rad)):
            d = after[i] - before[i]
            m = np.isfinite(d)
            pred = a[m] @ turns
            if m.sum() < self.geom.n_bins // 2 or np.std(pred) < 0.05:
                factors.append(1.0)
                continue
            d = d[m] - d[m].mean()
            g = float(np.dot(d, pred) / np.dot(pred, pred))
            factors.append(float(np.clip(g, lo, hi)))
        # ajustement amorti (moyenne géométrique avec la valeur actuelle)
        f_lat, f_rad = (math.sqrt(f) for f in factors)
        self.gain_lat *= f_lat
        self.gain_rad *= f_rad
        return f_lat, f_rad

    def describe(self) -> str:
        left, right = self.sides()
        sp = self.geom.spoke_spacing_deg
        return (f"jante {self.material.name} : 1 tour ≈ {self.lat_mm_per_turn:.2f} mm de voile, "
                f"{self.rad_mm_per_turn:.2f} mm de saut, effet latéral sur ±"
                f"{self.width_deg / sp:.1f} rayons, ΔT ≈ {left.tension_per_turn_n:.0f} N/tour")

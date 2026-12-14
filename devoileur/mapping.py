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

from collections import deque

import numpy as np

from .model import WheelGeometry, wrap180


class WidthFilter:
    """Contrôle de la largeur vue par les capteurs gauche et droit.

    La jante a une largeur fixe : ``gauche + droite`` est constant, quel que
    soit le voile. (Le voile ``(gauche − droite) / 2`` repose déjà sur ce
    fait ; avec deux capteurs aussi bruités l'un que l'autre, connaître la
    largeur n'apporte pas de précision de plus.) Ce que la largeur apporte :

    * **mesure fausse d'un capteur** : la somme s'écarte de sa valeur
      habituelle → la mesure est écartée tout de suite, sans attendre que sa
      case angulaire ait assez de mesures pour le filtre de Hampel ;
    * **capteurs inégaux** : si l'un est plus bruité, on le pondère moins
      (voir :meth:`lateral`), ce qui réduit le nombre de tours nécessaires.
    """

    WINDOW = 400            # ~4 s à 100 Hz : suit une lente dérive des capteurs
    MIN_SAMPLES = 50
    SIGMA = 5.0             # seuil de rejet, en écarts-types robustes de la somme
    FLOOR_MM = 2.0          # jamais plus serré (mesures au mm près)

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.sums: deque = deque(maxlen=self.WINDOW)
        self.rejected = 0
        self.accepted = 0
        self._recent: deque = deque(maxlen=100)   # rejets récents (True = rejetée)
        self._med = None
        self._sigma = None
        self._since = 0

    def _update_stats(self) -> None:
        s = np.fromiter(self.sums, float)
        self._med = float(np.median(s))
        # écart-type des valeurs « normales » (la MAD seule est trop grossière sur des mm entiers)
        mad = 1.4826 * float(np.median(np.abs(s - self._med)))
        core = s[np.abs(s - self._med) <= max(3.0 * mad, 2.0)]
        self._sigma = float(np.std(core)) if core.size > 10 else mad

    @property
    def width(self) -> float | None:
        """Somme gauche + droite habituelle (mm) : écart capteurs − largeur de jante."""
        return self._med

    @property
    def sigma(self) -> float | None:
        """Dispersion robuste de la somme (mm) : bruit des deux capteurs réunis."""
        return self._sigma

    def accept(self, left: float, right: float) -> bool:
        """True si la mesure est cohérente avec la largeur de jante."""
        s = left + right
        ok = True
        if len(self.sums) >= self.MIN_SAMPLES:
            if self._med is None or self._since >= 25:
                self._update_stats()
                self._since = 0
            ok = abs(s - self._med) <= max(self.SIGMA * self._sigma, self.FLOOR_MM)
        self._recent.append(not ok)
        if ok:
            self.sums.append(s)
            self._since += 1
            self.accepted += 1
        else:
            self.rejected += 1
            if len(self._recent) >= 50 and sum(self._recent) > 0.5 * len(self._recent):
                # la moitié des mesures rejetées : c'est la largeur qui a vraiment changé
                # (capteurs relancés, banc déplacé…), pas des mesures fausses → on réapprend
                rejected = self.rejected
                self.reset()
                self.rejected = rejected
        return ok

    def lateral(self, left: float, right: float, w_left: float = 0.5) -> float:
        """Voile (à une constante près) pondéré : ``w_left`` = poids du capteur gauche.

        Chaque capteur donne seul le voile si la largeur est connue :
        ``gauche − W/2`` et ``W/2 − droite``. Avec ``w_left = 0,5`` on retrouve
        exactement ``(gauche − droite) / 2``.
        """
        half = 0.5 * (self._med if self._med is not None else left + right)
        return w_left * (left - half) + (1.0 - w_left) * (half - right)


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
        # capteurs gauche / droit séparément (bruit propre à chacun)
        self.side_count = np.zeros(n, dtype=int)
        self.side_sum = np.zeros((2, n))
        self.side_sumsq = np.zeros((2, n))
        self.turns = 0.0
        self.outliers = 0
        self._noise = (float("inf"), float("inf"))
        self._since_noise = 0
        self._last_phi: float | None = None

    def add(self, phi_deg: float, lat_raw: float, rad_raw: float,
            left: float | None = None, right: float | None = None) -> None:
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
        if left is not None and right is not None:
            self.side_count[b] += 1
            v = np.array([left, right])
            self.side_sum[:, b] += v
            self.side_sumsq[:, b] += v * v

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

    def side_noise(self) -> tuple[float, float] | None:
        """Écart-type de chaque capteur (gauche, droit) autour de la moyenne de sa case, en mm."""
        used = self.side_count >= 2
        dof = int(self.side_count[used].sum() - used.sum())
        if dof < 100:
            return None
        n = self.side_count[used]
        var = (self.side_sumsq[:, used] - self.side_sum[:, used] ** 2 / n).sum(axis=1) / dof
        return float(np.sqrt(max(var[0], 0.0))), float(np.sqrt(max(var[1], 0.0)))

    def side_profiles(self, smooth_bins: int = 5):
        """Écarts de chaque capteur à sa moyenne, par case : (gauche, droit, largeur), mm.

        ``largeur`` = −(gauche + droite) centré : + = jante plus large ici. Moyenne
        glissante sur ``smooth_bins`` cases (les capteurs mesurent au mm près).
        """
        return _side_profiles(self.side_sum, self.side_count, smooth_bins)

    def left_weight(self, lo: float = 0.2, hi: float = 0.8) -> float:
        """Poids optimal du capteur gauche dans le voile (inverse des variances), borné."""
        sn = self.side_noise()
        if sn is None:
            return 0.5
        vl, vr = sn[0] ** 2, sn[1] ** 2
        if vl + vr <= 0:
            return 0.5
        return float(np.clip(vr / (vl + vr), lo, hi))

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


def _smooth(v: np.ndarray, k: int) -> np.ndarray:
    """Moyenne glissante circulaire sur ``k`` cases, en ignorant les NaN."""
    if k <= 1:
        return v
    ok = np.isfinite(v)
    val = np.where(ok, v, 0.0)
    ker = np.ones(k)
    pad = k // 2
    num = np.convolve(np.concatenate([val[-pad:], val, val[:pad]]), ker, "valid")
    den = np.convolve(np.concatenate([ok[-pad:], ok, ok[:pad]]).astype(float), ker, "valid")
    out = np.full_like(v, np.nan)
    m = ok & (den > 0)
    out[m] = num[m] / den[m]
    return out


def _side_profiles(sums: np.ndarray, counts: np.ndarray, smooth_bins: int):
    m = counts > 0
    out = []
    g = np.full(counts.shape, np.nan)
    d = np.full(counts.shape, np.nan)
    g[m] = sums[0, m] / counts[m]
    d[m] = sums[1, m] / counts[m]
    w = -(g + d)
    for v in (g, d, w):
        v = _smooth(v, smooth_bins)
        if np.isfinite(v).any():
            v = v - np.nanmean(v)
        out.append(v)
    return tuple(out)


class LiveMap:
    """Profil glissant du **mode continu** : on serre / desserre en faisant tourner.

    Chaque case angulaire garde une moyenne pondérée qui **oublie les passages
    anciens** (poids divisé par e toutes les ``tau_s`` secondes) : à un tour
    toutes les 1 à 3 s, le profil reflète les deux ou trois derniers tours, et
    l'effet d'un écrou apparaît dès le passage suivant sous les capteurs.

    Une mesure qui s'écarte de plus de ``jump_mm`` de la valeur de sa case
    (déjà bien établie) est ignorée : un tour d'écrou ne déplace pas la jante
    d'autant d'un coup, c'est une erreur de capteur.
    """

    def __init__(self, geom: WheelGeometry, tau_s: float = 3.0, jump_mm: float = 2.0):
        self.geom = geom
        self.tau_s, self.jump_mm = tau_s, jump_mm
        self.reset()

    def reset(self) -> None:
        n = self.geom.n_bins
        self.lat = np.zeros(n)
        self.rad = np.zeros(n)
        self.weight = np.zeros(n)
        self.sides = np.zeros((2, n))            # gauche, droit (mm), même moyenne glissante
        self.sides_ok = np.zeros(n, dtype=bool)
        self.t_last = np.full(n, -np.inf)
        self.turn_last = np.full(n, -np.inf)     # tours comptés au dernier passage
        self.t = 0.0
        self.turns = 0.0
        self.outliers = 0
        self._last_phi: float | None = None

    def add(self, dt: float, phi_deg: float, lat_raw: float, rad_raw: float,
            left: float | None = None, right: float | None = None) -> None:
        self.t += dt
        if self._last_phi is not None:
            self.turns += abs(float(wrap180(phi_deg - self._last_phi))) / 360.0
        self._last_phi = phi_deg
        b = self.geom.bin_index(phi_deg)
        w = self.weight[b] * np.exp(-(self.t - self.t_last[b]) / self.tau_s)
        if w >= 3 and (abs(lat_raw - self.lat[b]) > self.jump_mm or
                       abs(rad_raw - self.rad[b]) > self.jump_mm):
            self.outliers += 1
            return
        self.lat[b] = (self.lat[b] * w + lat_raw) / (w + 1)
        self.rad[b] = (self.rad[b] * w + rad_raw) / (w + 1)
        if left is not None and right is not None:
            v = np.array([left, right])
            self.sides[:, b] = v if not self.sides_ok[b] else (self.sides[:, b] * w + v) / (w + 1)
            self.sides_ok[b] = True
        self.weight[b] = w + 1
        self.t_last[b] = self.t
        self.turn_last[b] = self.turns

    def fresh(self, max_turns: float = 3.0) -> np.ndarray:
        """Cases vues pendant les ``max_turns`` derniers tours (roue arrêtée : rien ne vieillit)."""
        return (self.weight > 0) & (self.turns - self.turn_last <= max_turns)

    @property
    def coverage(self) -> float:
        return float(np.mean(self.fresh()))

    def side_profiles(self, smooth_bins: int = 5):
        """Comme :meth:`RevolutionMap.side_profiles` : (gauche, droit, largeur) centrés."""
        m = self.fresh() & self.sides_ok
        return _side_profiles(self.sides * m, m.astype(int), smooth_bins)

    def profiles(self):
        """Profils (voile, saut) centrés ; NaN pour les cases pas vues récemment."""
        m = self.fresh()
        lat = np.full(self.geom.n_bins, np.nan)
        rad = np.full(self.geom.n_bins, np.nan)
        if m.any():
            lat[m] = self.lat[m] - self.lat[m].mean()
            rad[m] = self.rad[m] - self.rad[m].mean()
        return lat, rad


def peak_to_peak(values: np.ndarray) -> float:
    """Écart crête-à-crête en ignorant les NaN (0 si vide)."""
    v = values[np.isfinite(values)]
    return float(v.max() - v.min()) if v.size else 0.0

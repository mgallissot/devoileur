"""Tensions des rayons, mesurées au son et suivies au fil des corrections.

On compare chaque rayon à la moyenne **de son côté** (les deux côtés d'une
roue arrière n'ont pas la même tension) : écart relatif

    d_i = f_i² / moyenne_côté(f²) − 1      (T ∝ f² à longueur égale)

Mesure : on pince chaque rayon **10 fois** et on garde la note **la plus
plausible**, celle sur laquelle le plus de notes s'accordent (à ±1,5 %). Les
notes parasites (bip, choc, rayon voisin qui vibre) restent isolées et ne
comptent pas. La confiance est la part des 10 notes qui concordent.

Après chaque correction appliquée, l'écart est mis à jour par le modèle
(ΔT par tour d'écrou / tension moyenne du côté), jusqu'à ce que le rayon
soit pincé de nouveau.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import WheelGeometry


@dataclass
class SpokeStats:
    n: int                     # notes recueillies (au plus ``TensionMap.TARGET_PLUCKS``)
    freq: float                # note la plus plausible (Hz) : centre du plus grand groupe concordant
    agree: int                 # notes de ce groupe (à ±``AGREE`` près)
    validated: bool            # les 10 notes sont prises et une note domine

    @property
    def confidence(self) -> float:
        return self.agree / self.n if self.n else 0.0


class TensionMap:
    TARGET_PLUCKS = 10         # notes par rayon
    AGREE = 0.015              # deux notes « concordent » à ±1,5 % (±3 % de tension)
    MIN_AGREE = 3              # au moins 3 notes concordantes pour retenir une note

    def __init__(self, geom: WheelGeometry):
        self.geom = geom
        self.reset()

    def reset(self) -> None:
        n = self.geom.n_spokes
        self.plucks: dict[int, list[tuple[float, float]]] = {}   # rayon → [(Hz, signal/bruit)]
        self.turns = np.zeros(n)          # tours appliqués à chaque rayon depuis le début
        self._turns_at = {}               # tours appliqués au moment de la dernière mesure

    def _resize(self) -> None:
        if self.turns.size != self.geom.n_spokes:   # nombre de rayons changé (comptage) : on repart
            self.reset()

    # --- mesures ---------------------------------------------------------------------
    def add(self, spoke: int, freq: float, snr: float = 0.0) -> float:
        """Enregistre une note (les 10 dernières sont gardées). Renvoie la fréquence gardée."""
        self._resize()
        lst = self.plucks.setdefault(spoke, [])
        if spoke in self._turns_at and self._turns_at[spoke] != self.turns[spoke]:
            lst.clear()                    # rayon retendu depuis : les anciennes notes sont périmées
        lst.append((freq, snr))
        del lst[:-self.TARGET_PLUCKS]
        self._turns_at[spoke] = float(self.turns[spoke])
        return freq

    def clear_spoke(self, spoke: int) -> None:
        self.plucks.pop(spoke, None)
        self._turns_at.pop(spoke, None)

    @classmethod
    def plausible(cls, notes: list[tuple[float, float]]) -> tuple[float, int]:
        """(note la plus plausible, nombre de notes concordantes).

        Pour chaque note on compte celles qui tombent à ±1,5 % (à signal/bruit
        égal) ; la note la plus « entourée » l'emporte, et la note retenue est
        la médiane de son groupe. Une note parasite (bip, choc, rayon voisin)
        reste isolée et ne pèse rien.
        """
        f = np.array([x for x, _ in notes])
        w = np.log1p(np.array([s for _, s in notes]))
        close = np.abs(f[:, None] / f[None, :] - 1) <= cls.AGREE
        score = close.sum(axis=1) + 1e-3 * (close * w[None, :]).sum(axis=1)
        i = int(np.argmax(score))
        group = f[close[i]]
        return float(np.median(group)), int(group.size)

    def freq(self, spoke: int) -> float:
        return self.plausible(self.plucks[spoke])[0]

    def stats(self, spoke: int) -> SpokeStats | None:
        lst = self.plucks.get(spoke)
        if not lst:
            return None
        f, k = self.plausible(lst)
        return SpokeStats(len(lst), f, k, len(lst) >= self.TARGET_PLUCKS and k >= self.MIN_AGREE)

    def applied(self, spoke: int, turns: float) -> None:
        """Une correction a été faite sur ``spoke``."""
        self._resize()
        self.turns[spoke] += turns

    @property
    def measured(self) -> int:
        return sum(1 for v in self.plucks.values() if v)

    @property
    def validated(self) -> int:
        return sum(1 for i in self.plucks if (s := self.stats(i)) is not None and s.validated)

    @property
    def coverage(self) -> float:
        return self.measured / self.geom.n_spokes

    # --- écarts ----------------------------------------------------------------------
    def deviation(self, rel_per_turn: np.ndarray | None = None) -> np.ndarray:
        """Écart relatif de tension de chaque rayon à la moyenne de son côté (NaN si non mesuré).

        ``rel_per_turn`` : ΔT/T par tour de chaque rayon, pour tenir compte des
        corrections faites depuis la mesure.
        """
        self._resize()
        g = self.geom
        n = g.n_spokes
        sq = np.full(n, np.nan)
        for i, lst in self.plucks.items():
            if lst:
                sq[i] = self.freq(i) ** 2
        dev = np.full(n, np.nan)
        sides = g.spoke_sides()
        for s in (-1, 1):
            m = (sides == s) & np.isfinite(sq)
            if m.sum() >= 2:
                dev[m] = sq[m] / sq[m].mean() - 1
        if rel_per_turn is not None:
            for i in self.plucks:
                if np.isfinite(dev[i]):
                    dev[i] += rel_per_turn[i] * (self.turns[i] - self._turns_at.get(i, 0.0))
            for s in (-1, 1):                 # écart à la moyenne du côté, toujours
                m = (sides == s) & np.isfinite(dev)
                if m.sum() >= 2:
                    dev[m] -= dev[m].mean()
        return dev

    def spread(self, dev: np.ndarray | None = None) -> float:
        """Plus grand écart relatif (valeur absolue) parmi les rayons mesurés."""
        d = self.deviation() if dev is None else dev
        d = d[np.isfinite(d)]
        return float(np.max(np.abs(d))) if d.size else 0.0

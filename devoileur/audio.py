"""Mesure de la tension des rayons au son : on pince un rayon, on écoute sa note.

Un rayon est une corde : sa fréquence fondamentale vaut

    f = 1 / (2 L) · √(T / μ)

(L : longueur libre, μ : masse linéique). Pour des rayons identiques d'un
même côté de la roue (même longueur, même diamètre, même croisement), la
tension est donc **proportionnelle à f²** : comparer les notes suffit à
comparer les tensions, sans tensiomètre.

Bruit de l'atelier
------------------
Mesuré sur le banc : fort grondement sous 100 Hz et une raie vers 120 Hz
(moteur, ventilation). :class:`PluckDetector` s'en protège :

1. **profil de bruit** appris en continu, fréquence par fréquence (spectres
   de 46 ms), quand personne ne pince ;
2. **attaque** jugée sur l'énergie qui *dépasse* ce profil, entre 150 Hz et
   4 kHz seulement (le grondement n'y compte plus) ;
3. **spectre blanchi** pour chercher la note : chaque fréquence est divisée
   par son niveau de bruit, une raie permanente (120 Hz) disparaît ; la
   netteté renvoyée est le rapport signal / bruit *à la fréquence de la note* ;
4. **tenue** : la note doit être présente, à la même fréquence, dans les
   deux moitiés de la fenêtre analysée (une corde sonne, un choc ou une voix
   non).

:class:`Microphone` alimente le détecteur depuis l'entrée audio du PC
(QtMultimedia : aucune dépendance de plus).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

F_MIN = 150.0          # Hz : rayon très détendu (au-dessus de la raie de 120 Hz de l'atelier)
F_MAX = 1600.0         # Hz : rayon court très tendu
BAND = (150.0, 4000.0) # bande où l'on juge les attaques


@dataclass
class Pluck:
    freq: float        # fondamentale (Hz)
    snr: float         # rapport signal / bruit (amplitude) du partiel le plus fort
    t: float           # instant de l'attaque (horloge du PC, s)
    partials: int = 1  # nombre d'harmoniques retrouvées
    inharm: float = 0.0  # raideur du rayon (coefficient B)


def _whitened_spectrum(x: np.ndarray, fs: float, noise=None):
    """(fréquences, amplitude blanchie) d'un extrait ; ``noise`` = (fréquences, puissance par
    case pour une fenêtre de Hann de taille ``nfr``, nfr)."""
    w = np.hanning(x.size)
    n = 1 << max(16, int(np.ceil(np.log2(x.size))) + 2)
    spec = np.abs(np.fft.rfft((x - x.mean()) * w, n))
    freqs = np.arange(spec.size) * fs / n
    if noise is None:
        band = (freqs >= F_MIN) & (freqs <= 3.2 * F_MAX)
        return freqs, spec / (np.median(spec[band]) + 1e-12)
    nf, npow, nfr = noise
    # même bruit blanc → puissance proportionnelle à Σw² : on ramène le profil à cette fenêtre
    scale = np.sum(w * w) / np.sum(np.hanning(nfr) ** 2)
    floor = np.sqrt(np.interp(freqs, nf, npow) * scale) + 1e-12
    return freqs, spec / floor


def spoke_band(length_mm: float = 230.0, diameter_mm: float = 2.0,
               t_min: float = 200.0, t_max: float = 2500.0, free_min: float = 0.35):
    """Plage de notes plausible pour un rayon de cette taille.

    f = 1/(2 L)·√(T/μ). La longueur qui vibre va de la longueur entière (rayons
    qui ne se touchent pas) à ~1/3 (de l'écrou au croisement) ; tension de
    ``t_min`` à ``t_max`` newtons. Ex. 230 mm × 2 mm : ~200 à ~2000 Hz.
    """
    mu = 7850 * np.pi * (diameter_mm / 2000) ** 2
    L = length_mm / 1000
    return (float(np.sqrt(t_min / mu) / (2 * L)), float(np.sqrt(t_max / mu) / (2 * free_min * L)))


def _peaks(freqs, sp, f_lo, f_hi, min_w=4.0, max_n=24):
    """Pics du spectre blanchi : (fréquences affinées, amplitudes), triés par fréquence."""
    lo, hi = int(f_lo / freqs[1]), min(int(f_hi / freqs[1]), sp.size - 2)
    b = sp[lo:hi]
    if b.size < 3:
        return np.zeros(0), np.zeros(0)
    k = np.where((b[1:-1] > b[:-2]) & (b[1:-1] >= b[2:]) & (b[1:-1] >= min_w))[0] + 1 + lo
    if k.size == 0:
        return np.zeros(0), np.zeros(0)
    k = k[np.argsort(-sp[k])][:max_n]
    a, c, e = (np.log(sp[k + d] + 1e-12) for d in (-1, 0, 1))
    den = a - 2 * c + e
    frac = np.where(den != 0, 0.5 * (a - e) / np.where(den != 0, den, 1), 0.0)
    f = (k + frac) * freqs[1]
    order = np.argsort(f)
    return f[order], sp[k][order]


@dataclass
class HarmonicFit:
    f0: float            # fondamentale (Hz)
    snr: float           # signal/bruit du partiel le plus fort
    n: int               # nombre de partiels retrouvés
    inharm: float        # coefficient B : f_k = k·f0·√((1 + B·k²) / (1 + B))
    strongest: float     # fréquence du partiel le plus fort (contrôle de tenue)


B_MAX = 0.4
N_PARTIALS = 8
MATCH_TOL = 0.008        # un partiel prévu est « retrouvé » à ±0,8 %
MISS_PENALTY = 1.5


def harmonic_fit(x: np.ndarray, fs: float, noise=None, f_min: float = F_MIN,
                 f_max: float = F_MAX) -> HarmonicFit | None:
    """Fondamentale d'un rayon pincé, en s'appuyant sur toute sa série d'harmoniques.

    Un rayon est une tige raide : ses partiels ne sont pas à k·f0 mais un peu
    au-dessus, f_k = k·f0·√((1 + B·k²)/(1 + B)) (B de quelques % pour un rayon
    de 2 mm). Pour chaque fondamentale candidate (chaque pic, sa moitié, son
    tiers) et chaque B, on compte les partiels prévus retrouvés dans le
    spectre (score = Σ √amplitude) moins une pénalité par partiel manquant
    sous le plus haut retrouvé. Le meilleur couple (f0, B) l'emporte : une
    harmonique plus forte que la fondamentale, ou une fondamentale presque
    absente, ne trompe plus la mesure, et une sous-octave est pénalisée par
    ses partiels impairs absents.
    """
    if x.size < 256:
        return None
    freqs, sp = _whitened_spectrum(x, fs, noise)
    pf, pw = _peaks(freqs, sp, f_min * 0.95, min(f_max * N_PARTIALS * 1.3, fs / 2.2))
    if pf.size == 0:
        return None
    cands = np.unique(np.round(np.concatenate([pf, pf / 2, pf / 3]), 2))
    cands = cands[(cands >= f_min) & (cands <= f_max)]
    if cands.size == 0:
        return None
    k = np.arange(1, N_PARTIALS + 1)
    weight = np.sqrt(np.minimum(pw, 400.0))
    k2 = (k[1:, None] ** 2).astype(float)
    best = None
    for f0 in cands:
        # valeurs de B qui placent exactement un pic sur un partiel k ≥ 2 :
        # (pf / (k f0))² = (1 + B k²)/(1 + B)  →  B = (r² − 1)/(k² − r²)
        r2 = (pf[None, :] / (k[1:, None] * f0)) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            bc = (r2 - 1) / (k2 - r2)
        bc = bc[np.isfinite(bc) & (bc >= 0) & (bc <= B_MAX)]
        b_set = np.unique(np.concatenate([[0.0], np.round(bc, 6)]))
        stretch = np.sqrt((1 + b_set[:, None] * k ** 2) / (1 + b_set[:, None]))  # (nB, K)
        pred = f0 * k[None, :] * stretch                                          # (nB, K)
        j = np.clip(np.searchsorted(pf, pred), 1, pf.size - 1)
        j = np.where(np.abs(pf[j - 1] - pred) < np.abs(pf[j] - pred), j - 1, j)
        hit = np.abs(pf[j] / pred - 1) <= MATCH_TOL
        if pf.size == 1:
            j = np.zeros_like(j)
            hit = np.abs(pf[0] / pred - 1) <= MATCH_TOL
        gain = np.where(hit, weight[j], 0.0).sum(axis=1)
        top = np.where(hit, k[None, :], 0).max(axis=1)                          # plus haut partiel retrouvé
        missed = ((~hit) & (k[None, :] < top[:, None])).sum(axis=1)
        score = gain - MISS_PENALTY * missed
        ib = int(np.argmax(score))                                              # à égalité : le plus petit B
        if best is None or score[ib] > best[0] + 1e-9:
            best = (score[ib], f0, float(b_set[ib]), hit[ib], j[ib], stretch[ib])
    _, f0, B, hit, j, st = best
    if not hit.any():
        return None
    if hit[0]:
        f1 = float(pf[j[0]])                       # fondamentale vue : sa fréquence mesurée
    else:                                          # sinon : déduite des partiels retrouvés
        w = weight[j[hit]]
        f1 = float(np.sum(w * pf[j[hit]] / (k[hit] * st[hit])) / np.sum(w))
        if hit.sum() >= 2:
            # affinage : (f_k/k)² = g + g·B·k², droite en k² → g et B, puis f0 = √(g(1+B))
            kk = k[hit].astype(float) ** 2
            y = (pf[j[hit]] / k[hit]) ** 2
            A = np.c_[np.ones_like(kk), kk] * w[:, None]
            (g, gb), *_ = np.linalg.lstsq(A, y * w, rcond=None)
            if g > 0 and gb >= 0:
                B = float(gb / g)
                f1 = float(np.sqrt(g * (1 + B)))
    amps = pw[j[hit]]
    return HarmonicFit(f1, float(amps.max()), int(hit.sum()), B, float(pf[j[hit]][np.argmax(amps)]))


def fundamental(x: np.ndarray, fs: float, noise=None, f_min: float = F_MIN, f_max: float = F_MAX):
    """(fréquence, rapport signal/bruit) de la fondamentale, ou None (voir :func:`harmonic_fit`)."""
    h = harmonic_fit(x, fs, noise, f_min, f_max)
    return None if h is None else (h.f0, h.snr)


class PluckDetector:
    """Repère les pincements dans un flux audio bruité et en donne la fondamentale."""

    FRAME = 2048               # spectres de ~46 ms à 44,1 kHz…
    HOP = 1024                 # …tous les ~23 ms
    SKIP_S = 0.025             # on saute le claquement du doigt
    WINDOW_S = 0.30            # durée analysée
    REFRACTORY_S = 0.35        # pas de nouveau pincement avant
    ONSET = 4.0                # énergie en excès du bruit / énergie du bruit (dans la bande)
    MIN_SNR = 10.0             # amplitude de la note / bruit à sa fréquence (20 dB) ; un
                               # pincement donne 150 à 350, les bruits tonals de l'atelier ~10-20
    HALF_SNR = 3.0             # présence minimale de la note dans chaque moitié
    HALF_AGREE = 0.015         # les deux moitiés d'accord à 1,5 % près
    LEARN_S = 0.5              # apprentissage initial du bruit

    def __init__(self, fs: float, f_range: tuple[float, float] = (F_MIN, F_MAX)):
        self.fs = float(fs)
        self.f_range = (max(f_range[0], F_MIN), f_range[1])
        self.freqs = np.fft.rfftfreq(self.FRAME, 1 / self.fs)
        self.band = (self.freqs >= BAND[0]) & (self.freqs <= BAND[1])
        self.win = np.hanning(self.FRAME)
        self.buf = np.zeros(0, dtype=np.float32)
        self.pos = 0                 # index absolu du premier échantillon de ``buf``
        self.next_frame = 0          # index absolu du prochain spectre
        self.noise: np.ndarray | None = None
        self._frames = 0
        self.prev_excess = 0.0
        self._onset: int | None = None
        self._last_onset = -10 ** 12
        self.level = 0.0             # dB au-dessus du bruit, pour l'affichage
        self.rejected = 0            # attaques sans note tenue (chocs, voix…)
        self.events: list = []       # (t, extrait brut, fit, raison du rejet ou None), pour le journal

    @property
    def noise_profile(self):
        return None if self.noise is None else (self.freqs, self.noise, self.FRAME)

    def _frame(self, seg: np.ndarray, idx: int) -> None:
        p = np.abs(np.fft.rfft(seg * self.win)) ** 2
        self._frames += 1
        if self.noise is None:
            self.noise = p.copy()
            return
        nb = self.noise[self.band]
        excess = float(np.sum(np.maximum(p[self.band] - 2 * nb, 0)) / (np.sum(nb) + 1e-20))
        self.level = 10 * np.log10(1 + excess)
        learning = self._frames * self.HOP < self.LEARN_S * self.fs
        if (not learning and self._onset is None and excess > self.ONSET
                and excess > 2 * self.prev_excess
                and idx - self._last_onset > self.REFRACTORY_S * self.fs):
            self._onset = idx
            self._last_onset = idx
        self.prev_excess = excess
        # profil de bruit : suit vite à la baisse, lentement à la hausse, figé pendant un pincement
        if self._onset is None and idx - self._last_onset > self.WINDOW_S * self.fs:
            k = np.where(p < self.noise, 0.3, 0.3 if learning else 0.02)
            self.noise += k * (p - self.noise)

    def feed(self, x: np.ndarray, t_end: float | None = None) -> list[Pluck]:
        """Ajoute des échantillons (float, ±1) ; renvoie les pincements terminés."""
        t_end = time.perf_counter() if t_end is None else t_end
        self.buf = np.concatenate([self.buf, np.asarray(x, dtype=np.float32)])
        out = []
        while self.next_frame + self.FRAME <= self.pos + self.buf.size:
            a = self.next_frame - self.pos
            self._frame(self.buf[a:a + self.FRAME].astype(np.float64), self.next_frame)
            self.next_frame += self.HOP
        if self._onset is not None:
            a = self._onset - self.pos + int(self.SKIP_S * self.fs)
            b = a + int(self.WINDOW_S * self.fs)
            if b <= self.buf.size:
                seg = self.buf[a:b].astype(np.float64)
                h, why = self._analyse(seg)
                t = t_end - (self.pos + self.buf.size - self._onset) / self.fs
                start = self._onset - self.pos
                self.events.append((t, self.buf[max(start - int(0.05 * self.fs), 0):b].copy(), h, why))
                if why is None:
                    out.append(Pluck(h.f0, h.snr, t, h.n, h.inharm))
                else:
                    self.rejected += 1
                self._onset = None
        keep = int(self.fs)
        if self.buf.size > 2 * keep and self._onset is None:
            drop = self.buf.size - keep
            self.buf = self.buf[drop:]
            self.pos += drop
        return out

    def _analyse(self, seg: np.ndarray):
        """(HarmonicFit, None) si c'est une note tenue, sinon (fit ou None, raison du rejet)."""
        noise = self.noise_profile
        h = harmonic_fit(seg, self.fs, noise, *self.f_range)
        if h is None:
            return None, "pas de note"
        if h.snr < self.MIN_SNR:
            return h, f"trop faible (signal/bruit {h.snr:.0f})"
        if h.n < 2:
            return h, "son pur (une seule harmonique : bip, sifflement)"
        f = h.strongest
        # tenue : le partiel le plus fort est-il bien là, au même endroit, au début de la note ?
        # (pas plus loin : un rayon pincé perd la moitié de son son en 50 à 100 ms)
        half = seg.size // 2
        for n, part in enumerate((seg[:half],)):
            fr, sp = _whitened_spectrum(part, self.fs, noise)
            m = (fr >= f * 0.97) & (fr <= f * 1.03)
            if not m.any():
                return h, "note non tenue"
            k = int(np.argmax(np.where(m, sp, 0)))
            if sp[k] < self.HALF_SNR or abs(fr[k] / f - 1) > self.HALF_AGREE:
                return h, f"note non tenue ({'début' if n == 0 else 'fin'})"
        return h, None


class Microphone:
    """Entrée audio du PC → :class:`PluckDetector`. ``plucks`` : pincements reçus."""

    def __init__(self, name_hint: str = "", f_range: tuple[float, float] = (F_MIN, F_MAX),
                 log_dir=None):
        from PyQt5.QtMultimedia import QAudio, QAudioDeviceInfo, QAudioFormat, QAudioInput
        self.plucks: deque[Pluck] = deque(maxlen=50)
        self.log_dir = log_dir            # dossier du journal des attaques (None : pas de journal)
        self._n_events = 0
        if log_dir is not None:
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.log_dir = None
        self.error = None
        devices = QAudioDeviceInfo.availableDevices(QAudio.AudioInput)
        info = next((d for d in devices if name_hint and name_hint.lower() in d.deviceName().lower()),
                    QAudioDeviceInfo.defaultInputDevice())
        if info.isNull():
            self.error, self.name = "aucun micro", ""
            self.detector = None
            return
        self.name = info.deviceName()
        fmt = QAudioFormat()
        fmt.setSampleRate(44100)
        fmt.setChannelCount(1)
        fmt.setSampleSize(16)
        fmt.setCodec("audio/pcm")
        fmt.setByteOrder(QAudioFormat.LittleEndian)
        fmt.setSampleType(QAudioFormat.SignedInt)
        if not info.isFormatSupported(fmt):
            fmt = info.nearestFormat(fmt)
        self.fmt = fmt
        self.detector = PluckDetector(fmt.sampleRate(), f_range)
        self._input = QAudioInput(info, fmt)
        self._input.setBufferSize(int(fmt.sampleRate() * fmt.channelCount() * fmt.sampleSize() / 8 * 0.1))
        self._dev = self._input.start()
        if self._dev is None:
            self.error = "micro indisponible"
            return
        self._dev.readyRead.connect(self._read)

    def _decode(self, raw: bytes) -> np.ndarray:
        from PyQt5.QtMultimedia import QAudioFormat
        f = self.fmt
        size, kind = f.sampleSize(), f.sampleType()
        if kind == QAudioFormat.Float and size == 32:
            x = np.frombuffer(raw, "<f4").astype(np.float32)
        elif size == 16:
            x = np.frombuffer(raw, "<i2" if kind == QAudioFormat.SignedInt else "<u2").astype(np.float32)
            x = x / 32768.0 if kind == QAudioFormat.SignedInt else x / 32768.0 - 1.0
        elif size == 32:
            x = np.frombuffer(raw, "<i4").astype(np.float32) / 2 ** 31
        else:                                     # 8 bits non signés
            x = np.frombuffer(raw, np.uint8).astype(np.float32) / 128.0 - 1.0
        ch = f.channelCount()
        if ch > 1:
            x = x[: x.size // ch * ch].reshape(-1, ch).mean(axis=1)
        return x

    def _read(self) -> None:
        raw = bytes(self._dev.readAll())
        bps = self.fmt.sampleSize() // 8 * self.fmt.channelCount()
        raw = raw[: len(raw) // bps * bps]
        if raw:
            self.plucks.extend(self.detector.feed(self._decode(raw)))
            ev, self.detector.events = self.detector.events, []
            if self.log_dir is not None:
                for e in ev:
                    self._log_event(*e)

    def _log_event(self, t, seg, h, why) -> None:
        """Journal des attaques : un .wav par attaque + une ligne dans attaques.jsonl."""
        import json
        import wave
        self._n_events += 1
        name = f"attaque_{self._n_events:04d}.wav"
        try:
            with wave.open(str(self.log_dir / name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(int(self.detector.fs))
                w.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())
            rec = dict(t=round(t, 3), wav=name, raison=why or "ok",
                       f0=None if h is None else round(h.f0, 2), snr=None if h is None else round(h.snr, 1),
                       partiels=None if h is None else h.n, B=None if h is None else round(h.inharm, 4))
            with open(self.log_dir / "attaques.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass

    @property
    def level(self) -> float:
        return self.detector.level if self.detector else 0.0

    def stop(self) -> None:
        if getattr(self, "_input", None) is not None:
            self._input.stop()

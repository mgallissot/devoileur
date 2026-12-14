"""Retours sonores pour l'opérateur : bips et annonces vocales.

Pendant la mesure des tensions, l'opérateur a les mains sur la roue et ne
regarde pas l'écran : un bip confirme chaque note, un carillon valide le
rayon et une voix annonce le suivant (« Rayon 8 »).

Le micro entend aussi ces sons : :meth:`Announcer.busy_at` dit si un instant
tombe pendant un son émis (plus une marge d'écho), pour ignorer ces
« pincements » fantômes.
"""

from __future__ import annotations

import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ECHO_S = 0.8             # marge après chaque son : retard de la sortie audio et du micro
                         # (mesuré : le bip revenait ~0,5 s après sa commande)

_TONES = {
    # nom : liste de (fréquence Hz, durée s)
    "tick": "click",                              # note acceptée : clic sans note
    "low": [(220, 0.18)],                         # son trop faible / refusé
    "ok": [(988, 0.09), (1319, 0.16)],            # rayon validé
    "done": [(784, 0.1), (988, 0.1), (1319, 0.25)],
}


def _write_wav(path: Path, notes, fs: int = 44100) -> float:
    parts = []
    if notes == "click":
        # bruit bref filtré : aucune hauteur, le détecteur de notes ne peut pas le prendre
        # pour un rayon
        rng = np.random.default_rng(0)
        n = int(fs * 0.012)
        parts.append(0.5 * rng.normal(0, 1, n) * np.exp(-np.arange(n) / (fs * 0.003)))
        notes = []
    for f, d in notes:
        t = np.arange(int(fs * d)) / fs
        env = np.minimum(1, t / 0.005) * np.exp(-t * 6)
        parts.append(0.4 * np.sin(2 * np.pi * f * t) * env)
        parts.append(np.zeros(int(fs * 0.02)))
    x = (np.concatenate(parts) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(x.tobytes())
    return x.size / fs


class Announcer:
    def __init__(self):
        from PyQt5.QtCore import QUrl
        from PyQt5.QtMultimedia import QSoundEffect
        self.enabled = True
        self.voice_enabled = True
        self._busy: list[tuple[float, float]] = []     # intervalles (début, fin) de sons émis
        self._played: list[tuple[float, str]] = []     # (instant, nom) des bips joués
        self._speaking_since: float | None = None
        folder = Path(tempfile.gettempdir()) / "devoileur_sons"
        folder.mkdir(exist_ok=True)
        self._effects, self._dur = {}, {}
        for name, notes in _TONES.items():
            p = folder / f"{name}.wav"
            self._dur[name] = _write_wav(p, notes)
            e = QSoundEffect()
            e.setSource(QUrl.fromLocalFile(str(p)))
            e.setVolume(0.8)
            self._effects[name] = e
        self._tts = None
        try:
            from PyQt5.QtTextToSpeech import QTextToSpeech
            from PyQt5.QtCore import QLocale
            self._tts = QTextToSpeech()
            self._tts.setLocale(QLocale(QLocale.French, QLocale.France))
            self._tts.stateChanged.connect(self._tts_state)
        except Exception:          # pas de synthèse vocale : on se contente des bips
            self._tts = None

    # --- intervalles « occupés » (à ignorer par le micro) ---------------------------
    def _mark(self, start: float, end: float) -> None:
        self._busy.append((start, end + ECHO_S))
        self._busy = [b for b in self._busy if b[1] > start - 10]

    def recent_tone(self, freq: float, t: float, window: float = 2.5) -> bool:
        """La fréquence ``freq`` (ou une harmonique / sous-harmonique) est-elle celle d'un son
        tonal que nous avons joué dans les ``window`` secondes avant ``t`` ?"""
        for start, name in self._played:
            if 0 <= t - start <= window:
                for f, _ in _TONES[name] if _TONES[name] != "click" else []:
                    for k in (1, 2, 3, 0.5, 1 / 3):
                        if abs(freq / (f * k) - 1) < 0.02:
                            return True
        return False

    def busy_at(self, t: float) -> bool:
        if self._speaking_since is not None:
            if time.perf_counter() - self._speaking_since > 8.0:
                self._speaking_since = None          # la voix n'a jamais signalé sa fin
            elif t >= self._speaking_since - 0.05:
                return True
        return any(a - 0.05 <= t <= b for a, b in self._busy)

    def _tts_state(self, state) -> None:
        from PyQt5.QtTextToSpeech import QTextToSpeech
        now = time.perf_counter()
        if state == QTextToSpeech.Speaking:
            if self._speaking_since is None:
                self._speaking_since = now
        elif self._speaking_since is not None:
            self._mark(self._speaking_since, now)
            self._speaking_since = None

    # --- sons -----------------------------------------------------------------------
    def beep(self, name: str) -> None:
        if not self.enabled or name not in self._effects:
            return
        now = time.perf_counter()
        self._mark(now, now + self._dur[name])
        self._played = [(s, n) for s, n in self._played if now - s < 10] + [(now, name)]
        self._effects[name].play()

    def say(self, text: str) -> None:
        if not (self.enabled and self.voice_enabled) or self._tts is None:
            return
        now = time.perf_counter()
        self._speaking_since = self._speaking_since or now
        self._tts.stop()
        self._tts.say(text)

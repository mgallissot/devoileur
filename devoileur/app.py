"""Fenêtre principale et déroulé du dévoilage.

Déroulé (machine à états :class:`Phase`)
----------------------------------------
Pas d'étape d'initialisation : les marqueurs ArUco donnent l'angle absolu
de la roue (origine = rayon de l'ID 0) à tout moment.

1. **Rotation** — l'opérateur fait tourner la roue, à la vitesse qui garde
   les repères détectés ; on compte les rayons sur un tour. La cartographie
   démarre déjà.
2. **Cartographie** — on continue jusqu'à ce que le profil soit sûr :
   incertitude à l'échelle d'un rayon ≤ tolérance / ``precision_ratio``
   (au moins ``min_turns`` tours, au plus ``max_turns``).
3. **Correction** — le solveur propose les actions ; l'opérateur amène
   chaque rayon sous les capteurs et applique la consigne.
4. **Vérification** — nouvelle cartographie ; si hors tolérance on repart
   en correction (itération suivante), sinon la roue est terminée.

**Mode continu** (bouton du bandeau, à tout moment) : on serre / desserre en
faisant tourner la roue. Le profil est mesuré en continu (profil glissant,
:class:`~devoileur.mapping.LiveMap`) et comparé à une **référence** prise au
début (puis à la demande : bouton « Nouvelle référence » ou bouton du banc) :
référence en pointillés, profil actuel en trait plein, changements chiffrés.

Dans la maquette, un opérateur virtuel (:mod:`devoileur.simulator`) joue
tout le scénario en boucle, et les étapes du fil d'Ariane sont cliquables.
"""

from __future__ import annotations

import time
from pathlib import Path
from collections import deque
from enum import IntEnum

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                             QDialog, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget, QButtonGroup)

from . import theme
from .config import Settings
from .mapping import LiveMap, RevolutionMap, WidthFilter, peak_to_peak
from .config import update_bench_file
from .mechanics import MATERIALS, RimModel
from .model import WheelGeometry, wrap180
from .bench import Sample, SimBench
from .solver import CorrectionPlan, compute_plan
from .tension import TensionMap
from .vision import MARKER_ID
from .widgets.actions import ActionsList
from .widgets.camera_view import CameraView
from .widgets.charts import ProfileChart, SensorTile
from .widgets.common import Card, Logo, MetricTile, ProgressRing, StatusPill, hbox
from .widgets.dial import AngleDial, SpeedGauge
from .widgets.stepper import Stepper
from .widgets.sensor_plan import SensorPlanView
from .widgets.wheel3d import Wheel3DView

UI_DT = 1 / 30          # 30 Hz, rafraîchissement écran et caméra
AUTO_DELAY_S = 2.5      # délai des enchaînements automatiques de la démo
WIDTH_CHANGE_MM = 0.4   # changement de largeur signalé entre deux mesures (jante pincée ?)
DWELL_S = 1.3           # temps passé sur un rayon avant de le considérer corrigé


class Phase(IntEnum):
    INIT = 0
    ROTATION = 1
    MAPPING = 2
    CORRECTION = 3
    VERIFY = 4
    DONE = 5


STEP_LABELS = ["Rotation", "Cartographie", "Correction", "Vérification"]
FIRST_STEP = 1          # Phase.INIT n'est plus utilisée (angle absolu donné par les ArUco)


class MainWindow(QMainWindow):
    def __init__(self, hardware=None, seed: int = 7, geom: WheelGeometry | None = None,
                 rim: str = "acier"):
        """``hardware`` : :class:`devoileur.hardware.HardwareConfig` pour le banc réel,
        ``None`` pour la maquette simulée ; ``rim`` : matériau de la jante."""
        super().__init__()
        self.settings = Settings()
        self.geom = geom or WheelGeometry()
        self.model = RimModel(self.geom, MATERIALS[rim])
        self.gains_measured = False        # raideur réelle de la jante pas encore mesurée
        self.raw = None                    # profils bruts (avant filtrage) de la dernière carte
        if hardware is not None:
            from .hardware import RealBench   # importe OpenCV / pyserial seulement si besoin
            self.bench = RealBench(self.geom, hardware)
            self.setWindowTitle("Dévoileur — banc réel")
        else:
            self.bench = SimBench(self.geom, seed)
            self.setWindowTitle("Dévoileur — maquette")
        self.map = RevolutionMap(self.geom, self.settings.min_samples_per_bin)
        self.width = WidthFilter()         # largeur de jante vue par les capteurs G + D
        # poids du capteur gauche dans le voile : toujours ½. Voile = (g − d)/2 exactement,
        # seule combinaison où une variation de largeur (jonction, jante pincée) ne se
        # mélange pas au voile ; c'est aussi ce qui minimise l'écart des deux capteurs.
        self._w_left = 0.5
        self._width_prev = None            # profil de largeur de la cartographie précédente
        self.live = LiveMap(self.geom)     # mode continu : profil glissant
        self.live_mode = False
        self.live_ref = None               # (voile, saut) filtrés de référence
        self._live_now = None              # (voile, saut) filtrés actuels
        self._reset_convergence()
        self.tensions = TensionMap(self.geom)     # tensions mesurées au son
        self.mic = None                           # démarré à l'ouverture de la fenêtre Tensions
        self.announcer = None                     # bips et voix (idem)
        # en réel : nombre de rayons compté par la caméra, sauf s'il est imposé (--rayons)
        self._real = hardware is not None
        self._spokes_forced = hardware is None or self.geom.count_known
        self.spokes_confirmed = self._spokes_forced

        self.phase = Phase.ROTATION
        self.plan: CorrectionPlan | None = None
        self.iteration = 1
        self.done: set[int] = set()
        self.dwell = 0.0
        self.auto_at: float | None = None      # échéance d'un enchaînement automatique
        self.rotation_turns = 0.0
        self.rejected = 0
        self.lost = 0                       # mesures sans angle connu
        self.detections = []
        self._phi = 0.0
        self._t = 0.0
        self._ui_acc = 0.0
        self._fps = 0.0
        self._log = deque(maxlen=5)
        self._frame = 0

        self._build_ui()
        self.log(f"Modèle {self.model.describe()}", theme.TEXT_DIM)
        self.log("Nouvelle roue — faites-la tourner", theme.TEXT_DIM)
        self.set_phase(Phase.ROTATION)
        self._last = time.perf_counter()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(8)

    # ======================================================================
    # Construction de l'interface
    # ======================================================================
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 14, 20, 18)
        outer.setSpacing(14)

        # --- en-tête
        self.stepper = Stepper(STEP_LABELS)
        self.stepper.stepClicked.connect(self.jump_to)
        self.pill_sensors = StatusPill("Capteurs")
        self.pill_camera = StatusPill("Caméra")
        self.pill_mode = StatusPill("Mode")
        outer.addLayout(hbox(Logo(), self.stepper, self.pill_sensors, self.pill_camera,
                             self.pill_mode, spacing=14))

        # --- bandeau d'instruction
        banner = QFrame()
        banner.setObjectName("Banner")
        bl = QHBoxLayout(banner)
        bl.setContentsMargins(18, 14, 18, 14)
        bl.setSpacing(16)
        self.ring = ProgressRing(58)
        self.banner_title = QLabel()
        self.banner_title.setFont(theme.font(22, QFont.DemiBold))
        self.banner_sub = QLabel()
        self.banner_sub.setFont(theme.font(13))
        self.banner_sub.setStyleSheet(f"color: {theme.TEXT_DIM};")
        txt = QVBoxLayout()
        txt.setSpacing(2)
        txt.addWidget(self.banner_title)
        txt.addWidget(self.banner_sub)
        self.coach = QLabel()
        self.coach.setFont(theme.font(13, QFont.DemiBold))
        self.btn_live = QPushButton("Mode continu")
        self.btn_live.setObjectName("Ghost")
        self.btn_live.setCheckable(True)
        self.btn_live.setToolTip("Serrer / desserrer en faisant tourner la roue :\n"
                                 "mesure en continu, comparée à une référence.")
        self.btn_live.toggled.connect(self._toggle_live)
        self.btn_secondary = QPushButton("Recommencer")
        self.btn_secondary.setObjectName("Ghost")
        self.btn_secondary.clicked.connect(self.restart)
        self.btn_primary = QPushButton()
        self.btn_primary.setObjectName("Primary")
        self.btn_primary.setMinimumWidth(210)
        self.btn_primary.clicked.connect(self._primary_clicked)
        bl.addWidget(self.ring)
        bl.addLayout(txt, 1)
        bl.addWidget(self.coach)
        bl.addWidget(self.btn_live)
        bl.addWidget(self.btn_secondary)
        bl.addWidget(self.btn_primary)
        outer.addWidget(banner)

        # --- corps sur trois colonnes
        body = QHBoxLayout()
        body.setSpacing(14)
        outer.addLayout(body, 1)

        # colonne gauche : caméra + repère
        left = QVBoxLayout()
        left.setSpacing(14)
        cam_card = Card("Caméra")
        self.cam_info = QLabel()
        self.cam_info.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 12px;")
        cam_card.header.addWidget(self.cam_info)
        self.camera_view = CameraView()
        self.camera_view.setMinimumHeight(180)
        self.camera_view.clicked.connect(self._camera_clicked)
        cam_card.body.addWidget(self.camera_view)
        left.addWidget(cam_card, 2)

        ref_card = Card("Repère & vitesse")
        self.dial = AngleDial(self.geom, self.settings)
        self.dial.setFixedSize(210, 210)
        self.speed = SpeedGauge(self.settings)
        self.lbl_spokes = MetricTile("Rayons")
        self.lbl_turns = MetricTile("Tours")
        self.btn_side = QPushButton()
        self.btn_side.setObjectName("Ghost")
        self.btn_side.setToolTip("Côté (bride) vers lequel part le rayon qui porte l'ID 0.\n"
                                 "Décide de toutes les consignes gauche / droite : à vérifier !")
        self.btn_side.clicked.connect(self._toggle_side)
        self._update_side_button()
        self.btn_spokes = QPushButton("Nombre de rayons…")
        self.btn_spokes.setObjectName("Ghost")
        self.btn_spokes.setToolTip("Imposer le nombre de rayons à la main\n"
                                   "(ou revenir au comptage par la caméra).")
        self.btn_spokes.clicked.connect(self._open_spokes)
        self.btn_markers = QPushButton("Repères sur les rayons…")
        self.btn_markers.setObjectName("Ghost")
        self.btn_markers.setToolTip("Indiquer sur quel rayon est collé chaque marqueur ArUco\n"
                                    "et vérifier le côté (bride) de chacun.")
        self.btn_markers.clicked.connect(self._open_markers)
        self._markers_dialog = None
        self.btn_tensions = QPushButton("Tensions (au son)…")
        self.btn_tensions.setObjectName("Ghost")
        self.btn_tensions.setToolTip("Mesurer la tension de chaque rayon en le pinçant (micro).")
        self.btn_tensions.clicked.connect(self._open_tensions)
        self._tensions_dialog = None
        side = QVBoxLayout()
        side.setSpacing(10)
        side.addWidget(self.speed)
        side.addLayout(hbox(self.lbl_spokes, self.lbl_turns, spacing=10))
        side.addWidget(self.btn_side)
        side.addWidget(self.btn_spokes)
        side.addWidget(self.btn_markers)
        side.addWidget(self.btn_tensions)
        ref_card.body.addLayout(hbox(self.dial, side, spacing=14))
        # jamais écrasée : c'est la caméra et le journal qui cèdent la place
        ref_card.setMinimumHeight(ref_card.minimumSizeHint().height())
        ref_card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        left.addWidget(ref_card)

        log_card = Card("Journal")
        self.log_label = QLabel()
        self.log_label.setTextFormat(Qt.RichText)
        self.log_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.log_label.setWordWrap(True)
        # dans une zone défilante : le texte ne doit jamais agrandir la fenêtre au-delà de l'écran
        log_scroll = QScrollArea()
        log_scroll.setWidgetResizable(True)
        log_scroll.setFrameShape(QFrame.NoFrame)
        log_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        log_scroll.setMinimumHeight(60)
        log_scroll.setWidget(self.log_label)
        log_card.body.addWidget(log_scroll, 1)
        left.addWidget(log_card, 1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(470)
        left.setContentsMargins(0, 0, 0, 0)
        body.addWidget(lw)

        # colonne centrale : 3D + profil
        center = QVBoxLayout()
        center.setSpacing(14)
        card3d = Card("Vue capteurs — centrage en direct")
        self.card3d = card3d
        self.view3d = Wheel3DView(self.geom)
        self.plan_view = SensorPlanView(self.settings.sensor_gap_mm, self.settings.rim_width_mm)
        self.top_stack = QStackedWidget()
        self.top_stack.addWidget(self.plan_view)
        self.top_stack.addWidget(self.view3d)
        self._exag_widgets = [QLabel("Exagération")]
        group = QButtonGroup(self)
        for k in (20, 50, 100):
            b = QPushButton(f"×{k}")
            b.setObjectName("Seg")
            b.setCheckable(True)
            b.setChecked(k == 50)
            b.clicked.connect(lambda _, v=k: self.view3d.set_exaggeration(v))
            group.addButton(b)
            self._exag_widgets.append(b)
        for w in self._exag_widgets:
            card3d.header.addWidget(w)
        card3d.header.addSpacing(12)
        views = QButtonGroup(self)
        for i, name in enumerate(("Capteurs", "3D")):
            b = QPushButton(name)
            b.setObjectName("Seg")
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.clicked.connect(lambda _, i=i: self._show_top(i))
            views.addButton(b)
            card3d.header.addWidget(b)
        card3d.body.addWidget(self.top_stack)
        self._show_top(0)
        center.addWidget(card3d, 3)
        prof = Card("Profil déroulé — repère ArUco = 0°")
        legend = QLabel()
        legend.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 12px;")
        prof.header.addWidget(legend)
        self.legend = legend
        self._set_legend()
        self.chart = ProfileChart(self.geom, self.settings)
        prof.body.addWidget(self.chart)
        center.addWidget(prof, 2)
        body.addLayout(center, 1)

        # colonne droite : capteurs, indicateurs, actions
        right = QVBoxLayout()
        right.setSpacing(14)
        sens = Card("Capteurs VL6180X — brut")
        self.tile_l = SensorTile("Gauche", theme.LEFT)
        self.tile_r = SensorTile("Droite", theme.RIGHT)
        self.tile_s = SensorTile("Saut", "#c79bff")
        sens.body.addLayout(hbox(self.tile_l, self.tile_r, self.tile_s, spacing=8))
        right.addWidget(sens)

        met = Card("État de la roue")
        grid = QGridLayout()
        grid.setSpacing(8)
        self.m_lat = MetricTile("Voile", "mm")
        self.m_rad = MetricTile("Saut", "mm")
        self.m_cov = MetricTile("Couverture", "%")
        self.m_iter = MetricTile("Itération")
        self.m_sides = MetricTile("Capteurs G / D", "mm")
        self.m_width = MetricTile("Largeur", "mm")
        for i, m in enumerate((self.m_lat, self.m_rad, self.m_sides, self.m_width,
                               self.m_cov, self.m_iter)):
            grid.addWidget(m, i // 2, i % 2)
        met.body.addLayout(grid)
        right.addWidget(met)

        act = Card("Corrections")
        self.act_summary = QLabel()
        self.act_summary.setStyleSheet(f"color: {theme.TEXT_DIM}; font-size: 12px;")
        act.header.addWidget(self.act_summary)
        self.actions = ActionsList()
        act.body.addWidget(self.actions)
        right.addWidget(act, 1)
        rw = QWidget()
        rw.setLayout(right)
        right.setContentsMargins(0, 0, 0, 0)
        rw.setFixedWidth(380)
        body.addWidget(rw)

        self.resize(1720, 1000)

    # ======================================================================
    # Déroulé
    # ======================================================================
    def log(self, text: str, color: str = theme.TEXT_DIM) -> None:
        """Ajoute une ligne horodatée au journal d'atelier."""
        self._log.appendleft((time.strftime("%H:%M:%S"), text, color))
        rows = "".join(
            f"<tr><td style='color:{theme.TEXT_FAINT}; padding-right:10px'>{t}</td>"
            f"<td style='color:{c}; padding-bottom:5px'>{m}</td></tr>" for t, m, c in self._log)
        self.log_label.setText(f"<table cellspacing=0>{rows}</table>")

    def set_phase(self, phase: Phase) -> None:
        messages = {
            Phase.MAPPING: ("Cartographie démarrée", theme.TEXT_DIM),
            Phase.VERIFY: (f"Vérification — itération {self.iteration}", theme.TEXT_DIM),
        }
        if phase in messages:
            self.log(*messages[phase])
        self.phase = phase
        self.auto_at = None
        self._reset_convergence()
        if phase == Phase.INIT:
            self.map.reset()
            self.plan = None
        elif phase == Phase.ROTATION:
            self.rotation_turns = 0.0
            self.map.reset()
        elif phase in (Phase.MAPPING, Phase.VERIFY):
            if phase == Phase.VERIFY:
                self.bench.reset_sensors()
            self.map.reset()
        elif phase == Phase.CORRECTION:
            self.done = set()
            self.dwell = 0.0
            self.actions.set_actions(self.plan.actions if self.plan else [],
                                     "Aucune correction nécessaire.")
        if phase in (Phase.INIT, Phase.ROTATION):
            self.actions.set_actions([], "La liste des rayons à corriger apparaîtra\n"
                                         "après la cartographie.")
        self.rejected = 0
        self.lost = 0
        self.stepper.set_current(min(int(phase), 4) - FIRST_STEP, finished=phase == Phase.DONE)

    def jump_to(self, step: int) -> None:
        """Clic sur le fil d'Ariane (maquette) : saute directement à une étape."""
        target = Phase(step + FIRST_STEP)
        if target in (Phase.CORRECTION, Phase.VERIFY) and self.plan is None:
            self._fast_forward_mapping()          # se termine en CORRECTION (ou DONE)
            if target == Phase.CORRECTION:
                return
        self.set_phase(target)

    def restart(self) -> None:
        """Nouvelle roue (nouveau tirage de voile dans la simulation)."""
        self.bench.reset_sensors()
        self.gains_measured = False
        self.model.gain_lat = self.model.gain_rad = 1.0
        self.bench.new_wheel()
        self.width.reset()
        self.tensions.reset()
        self.spokes_confirmed = self._spokes_forced
        self.geom.count_known = self._spokes_forced
        self.iteration = 1
        self.live.reset()
        self.live_ref = None
        self._width_prev = None
        self.log("Nouvelle roue — faites-la tourner", theme.TEXT_DIM)
        self.set_phase(Phase.ROTATION)

    # --- mode continu ----------------------------------------------------------------
    def _set_legend(self) -> None:
        dash = "référence (avant)" if self.live_mode else "prévu après corrections"
        self.legend.setText(f"<span style='color:#fff'>┄</span> {dash}   "
                            f"<span style='color:{theme.TIGHTEN}'>▲</span> serrer   "
                            f"<span style='color:{theme.LOOSEN}'>▼</span> desserrer")

    def _toggle_live(self, on: bool) -> None:
        """Entrée / sortie du mode continu."""
        if on == self.live_mode:
            return
        self.live_mode = on
        self.btn_live.setText("■  Quitter le mode continu" if on else "Mode continu")
        self.btn_live.setObjectName("Primary" if on else "Ghost")
        self.btn_live.style().unpolish(self.btn_live)
        self.btn_live.style().polish(self.btn_live)
        if not on:
            self._save_live()                 # dernier avant / après avant d'effacer
        self.live.reset()
        self.live_ref = self._live_now = None
        self._set_legend()
        self.auto_at = None
        if on:
            self.log("Mode continu : faites tourner, la référence est prise après un tour complet",
                     theme.ACCENT)
        else:
            self.log("Fin du mode continu : nouvelle cartographie", theme.TEXT_DIM)
            self.live_ref_raw = None
            # on repart d'une mesure propre (les tours donnés ne sont pas connus du solveur)
            self.set_phase(Phase.VERIFY if self.plan is not None else Phase.MAPPING)

    def _take_reference(self) -> None:
        if self._live_now is None:
            self.log("Référence : faites d'abord un tour complet", theme.WARN)
            return
        self._save_live()
        self.live_ref = tuple(a.copy() for a in self._live_now)
        self.live_ref_width = self.live.side_profiles()[2].copy()
        self.live_ref_raw = (self.raw, self.live.side_profiles(smooth_bins=1))
        self.log(f"Référence prise : voile {theme.fr(peak_to_peak(self.live_ref[0]))} mm · "
                 f"saut {theme.fr(peak_to_peak(self.live_ref[1]))} mm", theme.ACCENT)

    def _save_live(self) -> None:
        """Mode continu : garde la référence et l'état actuel (bruts) pour analyse."""
        prev = getattr(self, "live_ref_raw", None)
        if prev is None or prev[0] is None or self.raw is None:
            return
        try:
            d = Path.home() / ".devoileur" / "sessions"
            d.mkdir(parents=True, exist_ok=True)
            f = d / time.strftime("%Y-%m-%d_%H-%M-%S_continu.npz")
            (lb, rb), (gb, db, wb) = prev
            ga, da, wa = self.live.side_profiles(smooth_bins=1)
            np.savez(f, lat_before=lb, rad_before=rb, lat_after=self.raw[0], rad_after=self.raw[1],
                     g_before=gb, d_before=db, g_after=ga, d_after=da,
                     first_spoke_left=self.geom.first_spoke_left,
                     sensor_angle=self.geom.sensor_angle_deg, n_spokes=self.geom.n_spokes)
            self.log(f"Avant / après enregistré : {f.name}", theme.TEXT_DIM)
        except OSError as e:
            self.log(f"Enregistrement impossible : {e}", theme.WARN)

    def _live_fit(self):
        """Profil glissant filtré par le modèle (None tant que la roue n'a pas été vue en entier)."""
        lat, rad = self.live.profiles()
        if self.live.coverage < 0.75:
            self.raw = None
            self._live_now = None
            return lat, rad
        self.raw = (lat, rad)
        self._live_now = self.model.fit(lat, rad)
        if self.live_ref is None and self.live.coverage >= 0.9 \
                and self.live.turns >= 1.0:
            self._take_reference()
        return self._live_now

    def _primary_clicked(self) -> None:
        if self.live_mode:
            self._take_reference()
        elif self.phase == Phase.INIT:
            self.set_phase(Phase.ROTATION)
        elif self.phase == Phase.CORRECTION:
            cur = self._current_action()
            if cur is None:
                self.set_phase(Phase.VERIFY)
            else:
                self._apply(cur)
        elif self.phase == Phase.DONE:
            self.restart()
        elif self.phase in (Phase.MAPPING, Phase.VERIFY) and self._can_stop_now():
            u_lat, u_rad = self.map.uncertainty()
            self.log(f"Mesure arrêtée à la main après {theme.fr(self.map.turns, 1)} tours "
                     f"(précision ±{theme.fr(u_lat, 2)} / ±{theme.fr(u_rad, 2)} mm)", theme.ACCENT)
            self._finish_mapping()
        elif self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            self.bench.reset_sensors()
            self.map.reset()
            self._reset_convergence()
            self.rotation_turns = 0.0

    def _can_stop_now(self) -> bool:
        """Toute la jante a été vue au moins une fois : on peut conclure si l'opérateur le veut."""
        return self.map.coverage >= self.settings.min_coverage and self.map.turns >= 1.0

    # --- arrêt anticipé --------------------------------------------------------------
    def _reset_convergence(self) -> None:
        self._next_check = self.settings.early_min_turns
        self._last_sig = None
        self._stable = 0

    def _plan_signature(self):
        """(dans la tolérance ?, effet latéral prévu, effet radial prévu) pour la carte actuelle.

        On compare l'**effet** des corrections sur la jante, pas les consignes
        rayon par rayon : plusieurs jeux de consignes quasi équivalents existent
        (serrer un rayon gauche ≈ desserrer le droit voisin).
        """
        st = self.settings
        lat, rad = self.model.fit(*self.map.profiles())
        plan = self._compute_plan(lat, rad)
        ok = self._plan_ok(plan) or not plan.actions
        if ok:
            return ok, None, None
        return (ok, np.nan_to_num(plan.lat_before - plan.lat_after),
                np.nan_to_num(plan.rad_before - plan.rad_after))

    def _converged(self) -> bool:
        """Contrôle périodique : les corrections calculées ont-elles cessé de changer ?

        Toutes les ``check_every_turns`` on refait le calcul complet (filtrage
        par le modèle + solveur). Même verdict et mêmes consignes à 1/8 de tour
        près sur ``stable_checks`` contrôles successifs → la carte est assez sûre
        pour décider, même si la précision visée n'est pas encore atteinte.
        """
        st = self.settings
        if self.map.turns < self._next_check or self.map.coverage < st.min_coverage:
            return False
        self._next_check = self.map.turns + st.check_every_turns
        u_lat, u_rad = self.map.uncertainty()
        p_lat, p_rad = st.precision_mm
        k = st.early_precision_factor
        sig = self._plan_signature()
        last, self._last_sig = self._last_sig, sig
        if last is None or not (u_lat <= k * p_lat and u_rad <= k * p_rad):
            self._stable = 0
            return False
        f = st.stable_fraction
        same = sig[0] == last[0] and (sig[0] or (
            np.max(np.abs(sig[1] - last[1])) <= f * st.lat_tolerance_mm and
            np.max(np.abs(sig[2] - last[2])) <= f * st.rad_tolerance_mm))
        self._stable = self._stable + 1 if same else 0
        return self._stable >= st.stable_checks

    def _fast_forward_mapping(self) -> None:
        """Cartographie instantanée (2,2 tours à 40 °/s) pour explorer la maquette."""
        samples = self.bench.fast_mapping()
        if not samples:     # banc réel : il faut vraiment faire tourner la roue
            self.set_phase(Phase.MAPPING)
            return
        self.set_phase(Phase.MAPPING)
        for s in samples:
            self.map.add(s.phi, s.lat_raw, s.rad_raw)
        self._finish_mapping()

    def _applied_turns(self) -> np.ndarray:
        """Tours réellement appliqués (actions validées) par rayon."""
        x = np.zeros(self.geom.n_spokes)
        if self.plan is not None:
            for a in self.plan.actions:
                if a.spoke in self.done:
                    x[a.spoke] += a.turns
        return x

    def _compute_plan(self, lat, rad) -> CorrectionPlan:
        st = self.settings
        dev = rel = None
        if self.tensions.coverage >= st.min_tension_coverage:
            rel = self.tension_rel()
            dev = self.tensions.deviation(rel)
        return compute_plan(self.geom, self.model, lat, rad, st.turn_quantum,
                            st.max_turns_per_spoke, tol_lat=st.lat_tolerance_mm,
                            tol_rad=st.rad_tolerance_mm,
                            prudence=1.0 if self.gains_measured else st.first_prudence,
                            tension_dev=dev, tension_rel=rel, tol_tension=st.tension_tolerance)

    def _plan_ok(self, plan: CorrectionPlan) -> bool:
        """Voile, saut et (si mesurées) tensions dans leurs tolérances."""
        st = self.settings
        return (plan.lat_pp_before <= st.lat_tolerance_mm and
                plan.rad_pp_before <= st.rad_tolerance_mm and
                plan.tension_spread_before <= st.tension_tolerance)

    # --- tensions (au son) ---------------------------------------------------------------
    def tension_rel(self) -> np.ndarray:
        """ΔT/T d'un tour d'écrou pour chaque rayon."""
        return self.model.tension_rel_per_turn(self.settings.nominal_tension_n)

    def spoke_under_sensors(self) -> int | None:
        """Rayon face aux capteurs (à ±0,4 espacement), ou None si on ne sait pas."""
        g = self.geom
        if not self.bench.tracked or not g.count_known:
            return None
        phi = self.bench.phi
        i = g.spoke_at(phi)
        if abs(float(wrap180(phi - i * g.spoke_spacing_deg))) > 0.4 * g.spoke_spacing_deg:
            return None
        return i

    def _open_tensions(self) -> None:
        from .widgets.tensions_dialog import TensionsDialog
        if self.mic is None:
            from .audio import Microphone, spoke_band
            from .sounds import Announcer
            st = self.settings
            from .config import BENCH_FILE
            log_dir = BENCH_FILE.parent / "sons" / time.strftime("%Y-%m-%d_%H-%M-%S")
            self.mic = Microphone("webcam", spoke_band(st.spoke_length_mm, st.spoke_diameter_mm), log_dir)
            self.announcer = Announcer()
            self.log(f"Micro : {self.mic.error or self.mic.name}",
                     theme.LOOSEN if self.mic.error else theme.TEXT_DIM)
        if self._tensions_dialog is None:
            self._tensions_dialog = TensionsDialog(self)
        self._tensions_dialog.show()
        self._tensions_dialog.raise_()
        self._tensions_dialog.activateWindow()

    def _poll_mic(self) -> None:
        """Transmet chaque note entendue à la fenêtre Tensions (qui sait quel rayon est pincé)."""
        if self.mic is None:
            return
        dlg = self._tensions_dialog
        while self.mic.plucks:
            pl = self.mic.plucks.popleft()
            if self.announcer is not None and (self.announcer.busy_at(pl.t) or
                                               self.announcer.recent_tone(pl.freq, pl.t)):
                continue          # c'est notre propre bip / annonce que le micro a entendu
            if dlg is not None and dlg.isVisible():
                dlg.on_pluck(pl)

    def recompute_plan(self) -> None:
        """Refait le plan (côté du rayon 01 changé, tensions mesurées…) sur la dernière carte."""
        if self.plan is None or self.phase not in (Phase.CORRECTION, Phase.DONE):
            return
        self.plan = self._compute_plan(self.plan.lat_before, self.plan.rad_before)
        self.done = set()
        if self._plan_ok(self.plan) or not self.plan.actions:
            self.log("Corrections recalculées : rien à faire ✓", theme.TIGHTEN)
            self.set_phase(Phase.DONE)
        else:
            self.log(f"Corrections recalculées : {len(self.plan.actions)} rayon(s)"
                     + self._tension_summary(self.plan), theme.WARN)
            self.set_phase(Phase.CORRECTION)

    @staticmethod
    def _tension_summary(plan: CorrectionPlan) -> str:
        if plan.tension_before is None:
            return ""
        return (f" · tensions ±{plan.tension_spread_before * 100:.0f} % → "
                f"±{plan.tension_spread_after * 100:.0f} % prévu")

    def _report_sensors(self) -> None:
        """Bruit de chaque capteur latéral et stabilité de la largeur."""
        sn = self.map.side_noise()
        if sn is None:
            return
        msg = (f"Capteurs : gauche ±{theme.fr(sn[0], 2)} mm, droit ±{theme.fr(sn[1], 2)} mm")
        if self.width.sigma is not None:
            msg += f" · largeur G+D stable à ±{theme.fr(self.width.sigma, 2)} mm"
        if self.width.rejected:
            msg += f" · {self.width.rejected} mesure(s) écartée(s) (largeur incohérente)"
        self.log(msg, theme.TEXT_DIM)

    def _report_width(self) -> None:
        """Largeur de jante le long du tour, et son changement depuis la mesure précédente
        (serrer trop fort peut pincer la jante)."""
        g_dev, d_dev, w = self.map.side_profiles()
        if not np.isfinite(w).any():
            return
        msg = (f"Écart des capteurs sur le tour : gauche {theme.fr(peak_to_peak(g_dev))} mm, "
               f"droit {theme.fr(peak_to_peak(d_dev))} mm · largeur {theme.fr(peak_to_peak(w))} mm")
        k = int(np.nanargmax(np.abs(w)))
        if peak_to_peak(w) > self.settings.lat_tolerance_mm:
            msg += f" (plus {'large' if w[k] > 0 else 'étroite'} près du rayon " \
                   f"{self.geom.label(self.geom.spoke_at(self.geom.bin_centers_deg()[k]))})"
        self.log(msg, theme.TEXT_DIM)
        prev, self._width_prev = self._width_prev, w.copy()
        if prev is None:
            return
        dw = w - prev
        if np.isfinite(dw).sum() < len(dw) // 2:
            return
        dw -= np.nanmean(dw)
        k = int(np.nanargmax(np.abs(dw)))
        if abs(dw[k]) >= WIDTH_CHANGE_MM:
            spoke = self.geom.spoke_at(self.geom.bin_centers_deg()[k])
            self.log(f"Largeur de jante changée de {theme.fr(float(dw[k]), 2, signed=True)} mm près du "
                     f"rayon {self.geom.label(spoke)} depuis la dernière mesure : "
                     f"serrage trop fort (jante pincée) ?", theme.WARN)

    def _finish_mapping(self) -> None:
        st = self.settings
        self._report_sensors()
        self._report_width()
        raw_lat, raw_rad = self.map.profiles()
        # filtrage physique : ne garder que ce que des tensions de rayons peuvent produire
        lat, rad = self.model.fit(raw_lat, raw_rad)
        # profil brut sur lequel le plan en cours a été calculé (self.raw, lui, suit l'affichage)
        raw_before = getattr(self, "raw_plan", None)
        self.raw = (raw_lat, raw_rad)
        self.raw_plan = (raw_lat.copy(), raw_rad.copy())
        defect = np.nanmax(np.abs(raw_rad - rad)) if np.isfinite(rad).any() else 0.0
        if defect > st.rad_tolerance_mm:
            k = int(np.nanargmax(np.abs(raw_rad - rad)))
            spoke = self.geom.spoke_at(self.geom.bin_centers_deg()[k])
            self.log(f"Défaut local de jante près du rayon {self.geom.label(spoke)} "
                     f"({theme.fr(defect, 1)} mm, soudure ou choc ?) : non corrigeable par les rayons",
                     theme.WARN)
        was_verify = self.phase == Phase.VERIFY
        turns = self._applied_turns()
        if was_verify and self.plan is not None and np.any(turns):
            self._save_round(raw_before, turns)
            if self._check_corrections(raw_before, turns):
                # raideur réelle de la jante : effet mesuré des corrections / effet prévu
                f_lat, f_rad = self.model.identify((self.plan.lat_before, self.plan.rad_before),
                                                   (lat, rad), turns)
                self.gains_measured = True
                self.log(f"Raideur de la jante ajustée (voile ×{theme.fr(1 / f_lat, 2)}, saut "
                         f"×{theme.fr(1 / f_rad, 2)}) : 1 tour ≈ {theme.fr(self.model.lat_mm_per_turn, 2)} mm "
                         f"de voile, {theme.fr(self.model.rad_mm_per_turn, 2)} mm de saut", theme.ACCENT)
        plan = self._compute_plan(lat, rad)
        ok = self._plan_ok(plan)
        self.plan = plan
        self.log(f"Mesure (filtrée) : voile {theme.fr(plan.lat_pp_before)} mm · saut "
                 f"{theme.fr(plan.rad_pp_before)} mm"
                 + ("" if plan.tension_before is None else
                    f" · tensions ±{plan.tension_spread_before * 100:.0f} %"), theme.TEXT)
        if ok or not plan.actions:
            self.log("Roue dans les tolérances ✓", theme.TIGHTEN)
            self.set_phase(Phase.DONE)
        else:
            if was_verify:
                self.iteration += 1
            n_l = sum(1 for a in plan.actions if a.side_name == "gauche")
            self.log(f"{len(plan.actions)} corrections ({n_l} à gauche, {len(plan.actions) - n_l} à droite) "
                     f"· prévu voile {theme.fr(plan.lat_pp_after)} / saut {theme.fr(plan.rad_pp_after)} mm"
                     + self._tension_summary(plan)
                     + ("" if self.gains_measured else " (prudence 70 % : raideur à mesurer)"),
                     theme.WARN)
            self.set_phase(Phase.CORRECTION)

    def _save_round(self, raw_before, turns) -> None:
        """Garde chaque tour de corrections (avant / après / tours) pour analyse."""
        if raw_before is None:
            return
        try:
            d = Path.home() / ".devoileur" / "sessions"
            d.mkdir(parents=True, exist_ok=True)
            f = d / time.strftime(f"%Y-%m-%d_%H-%M-%S_iter{self.iteration}.npz")
            np.savez(f, lat_before=raw_before[0], rad_before=raw_before[1],
                     lat_after=self.raw_plan[0], rad_after=self.raw_plan[1], turns=turns,
                     first_spoke_left=self.geom.first_spoke_left,
                     sensor_angle=self.geom.sensor_angle_deg, n_spokes=self.geom.n_spokes)
            self.log(f"Tour de corrections enregistré : {f.name}", theme.TEXT_DIM)
        except OSError as e:
            self.log(f"Enregistrement impossible : {e}", theme.WARN)

    def _check_corrections(self, raw_before, turns) -> bool:
        """Compare le mouvement réel de la jante au mouvement prévu.

        Renvoie True si la configuration est cohérente (on peut alors ajuster
        la raideur), False si les mesures la contredisent (on prévient).
        """
        if raw_before is None:
            return True
        r = self.model.diagnose(raw_before, self.raw_plan, turns)
        if r is None:
            return True
        nom, best = r["nominal"], r["best"]
        pct = lambda h: f"{h['explained'] * 100:.0f} %"  # noqa: E731
        self.log(f"Contrôle des corrections : effet prévu retrouvé à {pct(nom)} "
                 f"(voile ×{theme.fr(nom['gain_lat'], 2)}, saut ×{theme.fr(nom['gain_rad'], 2)})",
                 theme.TEXT_DIM)
        if best["explained"] < 0.25:
            self.log("Les corrections n'ont pas bougé la jante comme prévu (effet faible ou "
                     "incohérent) : raideur non ajustée. Vérifiez que chaque rayon a bien été tourné "
                     "du bon nombre de huitièmes.", theme.WARN)
            return False
        geometry_off = ((best["mirror"] or best["shift_deg"] != 0)
                        and best["explained"] >= nom["explained"] + 0.08)
        if geometry_off:
            what = ("la numérotation semble à l'envers (roue vue en miroir)" if best["mirror"] else
                    f"les rayons semblent décalés de {theme.fr(best['shift_deg'], 0, signed=True)}°")
            self.log(f"⚠ D'après le mouvement mesuré, {what} : vérifiez les repères ArUco "
                     f"(effet expliqué {pct(best)} contre {pct(nom)}).", theme.WARN)
            return False
        ok = True
        if nom["gain_rad"] < 0:
            self.log("⚠ Le saut a bougé à l'inverse du prévu : sens du capteur de saut à vérifier.",
                     theme.WARN)
            ok = False
        if nom["gain_lat"] < 0:
            from .widgets.sides_dialog import SidesDialog, reliability
            sure, doubts = reliability(r)
            self.log("⚠ Le voile a bougé à l'inverse du prévu"
                     + (" : côtés gauche/droite probablement inversés." if sure else
                        " (diagnostic peu fiable : " + " ; ".join(doubts) + ")."), theme.WARN)
            dlg = SidesDialog(self, r, self.geom.first_spoke_left,
                              (peak_to_peak(raw_before[0]), peak_to_peak(self.raw_plan[0])),
                              (peak_to_peak(raw_before[1]), peak_to_peak(self.raw_plan[1])),
                              int(np.count_nonzero(turns)))
            if dlg.exec_() == QDialog.Accepted:
                self._toggle_side()
            ok = False
        return ok

    def _current_action(self):
        if not self.plan:
            return None
        for a in self.plan.actions:
            if a.spoke not in self.done:
                return a
        return None

    def _apply(self, action) -> None:
        self.bench.apply(action.spoke, action.turns)
        self.tensions.applied(action.spoke, action.turns)
        self.done.add(action.spoke)
        self.log(f"Rayon {self.geom.label(action.spoke)} : {action.verb.lower()} {action.amount}",
                 theme.TIGHTEN if action.tighten else theme.LOOSEN)
        self.dwell = 0.0

    # ======================================================================
    # Boucle temps réel
    # ======================================================================
    def _tick(self) -> None:
        now = time.perf_counter()
        dt = min(now - self._last, 0.1)
        self._last = now
        self._t += dt
        mode, target = self._operator()
        for s in self.bench.poll(dt, mode, target):
            self._on_sample(s)
        self._poll_mic()
        for msg in getattr(self.bench, "messages", [])[:]:
            if msg == "BOUTON":
                self.log("Bouton du banc", theme.ACCENT)
                self._primary_clicked()
            elif "ZERO" in msg:
                self.log("Zéro capteurs (bouton de l'Arduino)", theme.WARN)
            elif msg.startswith("# ERREUR"):
                self.log(msg[2:], theme.LOOSEN)
            elif msg.startswith("# CAPTEURS"):
                _, _, ang, *src = msg.split()
                self.log(f"Capteurs figés à {float(ang):.1f}° ({' '.join(src)}) : l'ID 1 n'est plus recherché",
                         theme.TIGHTEN)
            elif msg.startswith("# GRILLE"):
                _, _, delta, force = msg.split()
                self.log(f"Rayons repérés à l'image : le rayon 01 est à {delta}° du centre de l'ID 0 "
                         f"(netteté {force})", theme.ACCENT)
                if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
                    self.map.reset()          # repère roue recalé : on repart d'une carte propre
                if self.live_mode:
                    self.live.reset()
                    self.live_ref = None
            elif msg.startswith("# ODO"):
                self.log(f"Repère retrouvé : angle estimé par les rayons corrigé de "
                         f"{float(msg.split()[2]):+.1f}°", theme.ACCENT)
            elif msg.startswith("# SILENCE"):
                self.log("Capteurs muets depuis 2 s : redémarrage de l'Arduino", theme.LOOSEN)
            elif msg.startswith("# RESET"):
                self.log("Redémarrage des capteurs…", theme.ACCENT)
            elif msg.startswith("# RECONNEXION"):
                self.log("Capteurs reconnectés", theme.TIGHTEN)
            elif msg.startswith("# REINIT"):
                self.log("Capteurs bloqués : réinitialisés par l'Arduino", theme.WARN)
            elif msg.startswith("# stats"):
                # « # stats relances:3 invalides:120 i2c:0 » : on signale ce qui augmente
                vals = dict(kv.split(":") for kv in msg.split()[2:] if ":" in kv)
                prev, self._fw_stats = getattr(self, "_fw_stats", {}), vals
                if prev and (int(vals.get("relances", 0)) > int(prev.get("relances", 0)) or
                             int(vals.get("i2c", 0)) > int(prev.get("i2c", 0))):
                    self.log(f"Capteurs : {vals.get('relances')} relances, "
                             f"{vals.get('i2c')} erreurs I2C depuis le démarrage", theme.WARN)
            self.bench.messages.remove(msg)
        self._ui_acc += dt
        if self._ui_acc >= UI_DT:
            self._fps = 0.9 * self._fps + 0.1 / max(self._ui_acc, 1e-3)
            self._ui_acc = 0.0
            self._frame += 1
            self._update_camera()
            self._refresh()
        if self.auto_at is not None and self._t >= self.auto_at:
            self.auto_at = None
            self._auto_advance()

    def _auto_advance(self) -> None:
        if self.phase == Phase.INIT:
            self.set_phase(Phase.ROTATION)
        elif self.phase == Phase.CORRECTION:
            self.set_phase(Phase.VERIFY)
        elif self.phase == Phase.DONE:
            self.restart()

    def _operator(self):
        """Ce que fait l'opérateur virtuel dans la phase courante."""
        if self.live_mode:
            return "spin", None
        if self.phase == Phase.INIT:
            return "align", None
        if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            return "spin", None
        if self.phase == Phase.CORRECTION:
            a = self._current_action()
            if a is not None:
                return "goto", self.geom.sensor_angle_deg - a.angle_deg
        return "still", None

    def _feed_plan_view(self, smp: Sample) -> None:
        """Chaque mesure (50 Hz) va à la vue capteurs, avec le rayon qui passe."""
        if smp.left is None or smp.right is None:
            return
        spoke = None
        g = self.geom
        if smp.phi is not None and g.count_known:
            i = g.spoke_at(smp.phi)
            if abs(float(wrap180(smp.phi - i * g.spoke_spacing_deg))) <= 0.25 * g.spoke_spacing_deg:
                spoke = (g.label(i), int(g.spoke_sides()[i]))
        self.plan_view.push(smp.left, smp.right, -smp.rad_raw, spoke, turning=smp.speed > 5)

    def _refresh_plan_view(self, cur) -> None:
        """Coupe sous les capteurs : distances brutes + rayon face aux capteurs."""
        raw_ok = tuple(self.bench.tile_names) == ("Gauche", "Droite", "Saut")
        i = self.spoke_under_sensors()
        label = side = action = effect = color = None
        if i is not None:
            label, side = self.geom.label(i), int(self.geom.spoke_sides()[i])
            if cur is not None and cur.spoke == i:
                action, effect = f"{cur.verb} {cur.amount}", cur.effect
                color = theme.TIGHTEN if cur.tighten else theme.LOOSEN
            elif cur is not None:
                gap = float(wrap180(self.bench.phi - cur.angle_deg))
                action = (f"à corriger : rayon {self.geom.label(cur.spoke)}, "
                          f"à amener sous les capteurs ({theme.fr(gap, 0, signed=True)}°)")
                color = theme.TEXT_DIM
        elif cur is not None:
            label, side = self.geom.label(cur.spoke), cur.side
            gap = float(wrap180(self.bench.phi - cur.angle_deg))
            action = f"à amener sous les capteurs ({theme.fr(gap, 0, signed=True)}°)"
            effect = f"{cur.verb.lower()} {cur.amount}"
            color = theme.TEXT_DIM
        self.plan_view.set_context(raw_ok, label, side, action, effect, color,
                                   self.settings.lat_tolerance_mm, self.settings.rad_tolerance_mm)

    def _show_top(self, i: int) -> None:
        """Vue du haut : 0 = coupe sous les capteurs (centrage), 1 = 3D."""
        self.top_stack.setCurrentIndex(i)
        self.card3d.title.setText(("VUE CAPTEURS — CENTRAGE EN DIRECT", "VOILE & SAUT — VUE 3D")[i])
        for w in self._exag_widgets:
            w.setVisible(i == 1)

    def _update_side_button(self) -> None:
        name = "gauche" if self.geom.first_spoke_left else "droite"
        self.btn_side.setText(f"Rayon 01 (ID 0) côté {name}  ⇄")

    def _toggle_side(self) -> None:
        """Change le côté du rayon 01 : toutes les consignes gauche/droite s'inversent."""
        g = self.geom
        g.first_spoke_left = not g.first_spoke_left
        update_bench_file(rayon_repere="gauche" if g.first_spoke_left else "droite")
        self._update_side_button()
        self.log(f"Rayon 01 (ID 0) côté {'gauche' if g.first_spoke_left else 'droite'}", theme.ACCENT)
        if self.plan is not None and self.phase == Phase.CORRECTION:
            self.recompute_plan()

    def _open_spokes(self) -> None:
        """Fenêtre « Nombre de rayons » : imposé à la main ou compté par la caméra."""
        from .widgets.spokes_dialog import SpokesDialog
        if not self._real:
            self.log("Maquette : le nombre de rayons se choisit au lancement (--rayons N).",
                     theme.TEXT_DIM)
            return
        est = getattr(self.bench, "spoke_estimate", (None, 0.0))[0]
        manual = self._spokes_forced
        dlg = SpokesDialog(self, self.geom.n_spokes, manual, est, can_auto=True)
        if dlg.exec_() != QDialog.Accepted:
            return
        n = dlg.choice
        if n is None:
            update_bench_file(rayons=None)
            self._spokes_forced = False
            self.spokes_confirmed = False
            self.geom.count_known = False
            self.log("Nombre de rayons : comptage par la caméra", theme.ACCENT)
        else:
            if manual and n == self.geom.n_spokes:
                return
            update_bench_file(rayons=n)
            self._spokes_forced = True
            self.spokes_confirmed = True
            self.geom.count_known = True
            self.geom.n_spokes = n
            self.log(f"Nombre de rayons imposé : {n}", theme.ACCENT)
        if hasattr(self.bench, "spokes_changed"):
            self.bench.spokes_changed()
        if self.plan is not None and self.phase == Phase.CORRECTION:
            self.recompute_plan()

    def _open_markers(self) -> None:
        """Fenêtre « Repères » (non modale : la roue peut tourner pendant ce temps)."""
        from .widgets.markers_dialog import MarkersDialog
        if self._markers_dialog is None:
            self._markers_dialog = MarkersDialog(self)
        self._markers_dialog.show()
        self._markers_dialog.raise_()
        self._markers_dialog.activateWindow()

    def _camera_clicked(self, x: float, y: float) -> None:
        self.bench.set_center(x, y)
        self.log("Centre du moyeu placé à la main", theme.ACCENT)

    def _on_sample(self, smp: Sample) -> None:
        """Une mesure capteurs et la logique de phase associée."""
        dt, speed, st = smp.dt, smp.speed, self.settings
        if self.live_mode:
            self._feed_plan_view(smp)
            if smp.phi is None:
                self.lost += 1
            elif speed > 2:
                self._phi = smp.phi
                lat = smp.lat_raw
                if smp.left is not None and smp.right is not None:
                    if not self.width.accept(smp.left, smp.right):
                        return
                    lat = self.width.lateral(smp.left, smp.right, self._w_left)
                self.live.add(dt, smp.phi, lat, smp.rad_raw, smp.left, smp.right)
            return
        if smp.phi is None:
            self.lost += 1
            if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
                return        # sans angle, la mesure ne peut pas être placée sur la roue
            phi = self._phi
        else:
            phi = self._phi = smp.phi
        self._feed_plan_view(smp)

        if self.phase == Phase.INIT:
            aligned = (smp.phi is not None and speed < 3 and
                       abs(float(wrap180(phi))) <= st.align_tolerance_deg)
            if aligned and self.auto_at is None:
                self.auto_at = self._t + AUTO_DELAY_S
            elif not aligned:
                self.auto_at = None

        elif self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            if speed > 2:     # angle connu (repères suivis) : la mesure est bonne
                lat = smp.lat_raw
                if smp.left is not None and smp.right is not None:
                    if not self.width.accept(smp.left, smp.right):
                        return        # largeur incohérente : un des deux capteurs s'est trompé
                    lat = self.width.lateral(smp.left, smp.right, self._w_left)
                self.map.add(phi, lat, smp.rad_raw, smp.left, smp.right)
            if self.phase == Phase.ROTATION:
                self.rotation_turns += speed * dt / 360
                if self.rotation_turns >= 1.0 and self._confirm_spokes():
                    self.log(f"{self.geom.n_spokes} rayons comptés", theme.ACCENT)
                    self.phase = Phase.MAPPING
                    self.stepper.set_current(int(Phase.MAPPING) - FIRST_STEP)
            elif self.map.is_complete(st.min_turns, st.min_coverage, st.precision_mm):
                self._finish_mapping()
            elif self._converged():
                self.log(f"Résultat stable après {theme.fr(self.map.turns, 1)} tours : "
                         f"inutile de tourner davantage", theme.TIGHTEN)
                self._finish_mapping()
            elif self.map.turns >= st.max_turns and self.map.coverage >= st.min_coverage:
                u_lat, u_rad = self.map.uncertainty()
                self.log(f"Précision visée non atteinte après {st.max_turns:.0f} tours "
                         f"(±{theme.fr(u_lat, 2)} / ±{theme.fr(u_rad, 2)} mm) : on continue avec",
                         theme.WARN)
                self._finish_mapping()

        elif self.phase == Phase.CORRECTION:
            a = self._current_action()
            if a is None:
                if self.auto_at is None:
                    self.auto_at = self._t + AUTO_DELAY_S
            elif not self.bench.virtual_operator:
                pass          # banc réel : l'opérateur valide avec le bouton « Fait »
            elif abs(float(wrap180(phi - a.angle_deg))) < 1.5 and speed < 4:
                self.dwell += dt
                if self.dwell >= DWELL_S:
                    self._apply(a)
            else:
                self.dwell = 0.0

        elif self.phase == Phase.DONE and self.auto_at is None:
            self.auto_at = self._t + 8.0

    def _confirm_spokes(self) -> bool:
        """Banc réel : adopte le nombre de rayons détecté par la caméra."""
        if self.spokes_confirmed:
            return True
        est, conf = getattr(self.bench, "spoke_estimate", (None, 0.0))
        if (est is None or conf < 3.0) and self.rotation_turns < 3.0:
            return False
        # au-delà de 3 tours : meilleure estimation de la caméra, sinon la valeur imposée
        if est is not None and est != self.geom.n_spokes:
            self.geom.n_spokes = est
        self.geom.count_known = True
        self.spokes_confirmed = True
        return True

    def _update_camera(self) -> None:
        """Image caméra (avec détections) fournie par le banc."""
        frame = self.bench.camera_frame(self._fps)
        if frame is None:
            return
        self.detections = frame.detections
        self.camera_view.set_frame(frame.image, frame.detections, frame.calib,
                                   self.geom.sensor_angle_deg,
                                   self.bench.marker_angle if self.bench.tracked else None,
                                   frame.fps, frame.source)

    # ======================================================================
    # Rafraîchissement de l'affichage
    # ======================================================================
    def _profiles_for_display(self):
        """(voile, saut, prévu voile, prévu saut) selon la phase."""
        n = self.geom.n_bins
        empty = np.full(n, np.nan)
        if self.live_mode:
            lat, rad = self._live_fit()
            ref = self.live_ref
            return lat, rad, (ref[0] if ref else None), (ref[1] if ref else None)
        if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            lat, rad = self.map.profiles()
            if self.map.coverage >= 0.9:          # courbe filtrée dès que le tour est presque complet
                self.raw = (lat, rad)
                lat, rad = self.model.fit(lat, rad)
            else:
                self.raw = None
            if self.phase == Phase.VERIFY and self.plan is not None:
                return lat, rad, self.plan.lat_after, self.plan.rad_after
            return lat, rad, None, None
        if self.plan is not None and self.phase in (Phase.CORRECTION, Phase.DONE):
            pred = self.phase == Phase.CORRECTION
            return (self.plan.lat_before, self.plan.rad_before,
                    self.plan.lat_after if pred else None, self.plan.rad_after if pred else None)
        return empty, empty, None, None

    def _refresh(self) -> None:
        st, g = self.settings, self.geom
        phi = self.bench.phi
        lat, rad, plat, prad = self._profiles_for_display()
        in_correction = self.phase == Phase.CORRECTION and self.plan is not None
        actions = {a.spoke: a.turns for a in self.plan.actions} if in_correction else {}
        cur = self._current_action() if in_correction else None

        # vue 3D, profil, cadran
        markers = self.bench.wheel_markers
        tdev = self.tensions.deviation(self.tension_rel()) if self.tensions.measured >= 2 else None
        tpred = self.plan.tension_after if in_correction and self.plan.tension_after is not None else None
        if self.top_stack.currentIndex() == 1:
            self.view3d.set_state(self.bench.rot_deg, lat, rad, actions, self.done,
                                  cur.spoke if cur else None, markers, tdev, st.tension_tolerance)
        else:
            self._refresh_plan_view(cur)
        if self._frame % 2 == 0:  # le profil évolue lentement : 15 Hz
            self.chart.set_data(lat, rad, plat, prad, phi, actions, markers, self.raw, tdev, tpred)
        self.dial.set_state(self.bench.marker_angle, self.bench.tracked, markers)
        self.speed.set_speed(self.bench.speed, self.live_mode or
                             self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY),
                             self.bench.tracking)
        for tile, name, value in zip((self.tile_l, self.tile_r, self.tile_s),
                                     self.bench.tile_names, self.bench.tile_values):
            tile.name = name
            tile.push(value)

        # indicateurs
        lat_pp, rad_pp = peak_to_peak(lat), peak_to_peak(rad)
        ok = lambda v, tol: (theme.TIGHTEN, "dans la tolérance") if v <= tol else \
            (theme.WARN, f"tolérance {theme.fr(tol, 1)} mm")  # noqa: E731
        if np.isfinite(lat).any():
            c, t = ok(lat_pp, st.lat_tolerance_mm)
            self.m_lat.set_value(theme.fr(lat_pp), t, c)
            c, t = ok(rad_pp, st.rad_tolerance_mm)
            self.m_rad.set_value(theme.fr(rad_pp), t, c)
        else:
            self.m_lat.set_value("—", "en attente de mesures")
            self.m_rad.set_value("—", "en attente de mesures")
        cov, turns = (self.live.coverage, self.live.turns) if self.live_mode else \
            (self.map.coverage, self.map.turns)
        self.m_cov.set_value(f"{cov * 100:.0f}", f"{theme.fr(turns, 1)} tour(s) mesuré(s)",
                             theme.TIGHTEN if cov >= st.min_coverage else theme.TEXT_DIM)
        self.m_iter.set_value(str(self.iteration), "jusqu'à tolérance", theme.TEXT_DIM)
        self._refresh_sides()
        if self.spokes_confirmed:
            self.lbl_spokes.set_value(str(g.n_spokes), "confirmé", theme.TIGHTEN)
        else:
            est, conf = getattr(self.bench, "spoke_estimate", (None, 0.0))
            g.count_known = est is not None and conf >= 2.0
            if g.count_known and est != g.n_spokes:
                # provisoire : numéros et graduations cohérents avec ce que voit la caméra
                g.n_spokes = est
            self.lbl_spokes.set_value("?" if est is None else str(est),
                                      "faites tourner" if est is None
                                      else f"confiance {theme.fr(conf, 1)}", theme.WARN)
        u_lat, u_rad = self.map.uncertainty()
        p_lat, p_rad = st.precision_mm
        sure = u_lat <= p_lat and u_rad <= p_rad
        self.lbl_turns.set_value(theme.fr(self.map.turns, 1),
                                 "valeurs sûres" if sure else
                                 ("précision…" if not np.isfinite(u_lat) else
                                  f"±{theme.fr(max(u_lat / p_lat, u_rad / p_rad), 1)}× visé"),
                                 theme.TIGHTEN if sure else theme.TEXT_DIM)

        # actions
        if self.plan is not None and in_correction:
            self.actions.set_progress(self.done, cur.spoke if cur else None)
            self.act_summary.setText(
                f"{len(self.done)}/{len(self.plan.actions)}  ·  voile "
                f"{theme.fr(self.plan.lat_pp_before)} → {theme.fr(self.plan.lat_pp_after)} mm")
        else:
            self.act_summary.setText("")

        # pastilles
        st_ = self.bench.status()
        self.pill_sensors.set_state(*st_["sensors"])
        self.pill_camera.set_state(*st_["camera"])
        self.pill_mode.set_state(*st_["mode"])
        ids = sorted(i for i, _ in self.detections)
        self.cam_info.setText("ArUco 4x4 · " + (" + ".join(f"ID {i}" for i in ids) or "aucun repère")
                              + ("" if self.bench.virtual_operator else "  ·  clic = centre du moyeu"))
        self._refresh_banner(phi)

    def _refresh_sides(self) -> None:
        """Écart crête à crête de chaque capteur latéral et de la largeur, sur le tour."""
        if self._frame % 10:
            return
        src = self.live if self.live_mode else self.map
        g_dev, d_dev, w = src.side_profiles()
        if not np.isfinite(g_dev).any():
            self.m_sides.set_value("—", "en attente de mesures")
            self.m_width.set_value("—", "en attente de mesures")
            return
        pg, pd, pw = peak_to_peak(g_dev), peak_to_peak(d_dev), peak_to_peak(w)
        tol = self.settings.lat_tolerance_mm
        worst = max(pg, pd)
        self.m_sides.set_value(f"{theme.fr(pg)} / {theme.fr(pd)}", "écart sur le tour",
                               theme.TIGHTEN if worst <= tol else theme.WARN)
        sub = "variation sur le tour"
        ref = getattr(self, "live_ref_width", None) if self.live_mode and self.live_ref else None
        if ref is not None:
            dw = w - ref
            if np.isfinite(dw).sum() > len(dw) // 2:
                dw -= np.nanmean(dw)
                sub = f"±{theme.fr(float(np.nanmax(np.abs(dw))), 2)} depuis la réf."
        self.m_width.set_value(theme.fr(pw), sub, theme.TEXT_DIM if pw <= tol else theme.WARN)

    def _refresh_banner(self, phi: float) -> None:
        st = self.settings
        verdict, vcolor = self.speed.verdict()
        coach = ""
        countdown = "" if self.auto_at is None else \
            f"  (auto dans {max(0.0, self.auto_at - self._t):.0f} s)"
        btn_enabled = True

        if self.live_mode:
            title, sub, progress, btn = self._live_banner()
            coach = verdict
        elif self.phase == Phase.INIT:
            delta = float(wrap180(phi))
            title = "Alignez le repère ArUco face aux capteurs"
            sub = (f"Tournez doucement la roue jusqu'à 0°. Écart actuel : "
                   f"{theme.fr(delta, 1, signed=True)}°{countdown}")
            progress = max(0.0, 1 - abs(delta) / 90)
            btn = "Définir l'origine"
            btn_enabled = abs(delta) <= st.align_tolerance_deg * 1.5
        elif self.phase == Phase.ROTATION:
            title = "Faites tourner la roue régulièrement"
            if self.spokes_confirmed:
                sub = f"{self.geom.n_spokes} rayons · un tour complet pour prendre le rythme"
            else:
                est, conf = getattr(self.bench, "spoke_estimate", (None, 0.0))
                sub = ("Comptage des rayons en cours…" if est is None else
                       f"Rayons détectés : {est} (confiance {theme.fr(conf, 1)})")
            progress = self.rotation_turns
            btn = "Recommencer le tour"
            coach = verdict
        elif self.phase in (Phase.MAPPING, Phase.VERIFY):
            title = "Cartographie du voile en cours" if self.phase == Phase.MAPPING else \
                f"Vérification — itération {self.iteration}"
            u_lat, u_rad = self.map.uncertainty()
            p_lat, p_rad = st.precision_mm
            prec = ("précision en cours d'estimation" if not np.isfinite(u_lat) else
                    f"précision voile ±{theme.fr(u_lat, 2)} (visé {theme.fr(p_lat, 2)}) · "
                    f"saut ±{theme.fr(u_rad, 2)} (visé {theme.fr(p_rad, 2)}) mm")
            sub = (f"{theme.fr(self.map.turns, 1)} tours · couverture {self.map.coverage * 100:.0f} % · "
                   f"{prec} · continuez à tourner")
            if self.lost:
                sub += f" · {self.lost} sans angle (repère perdu)"
            # la précision s'améliore comme 1/√tours : (visé / actuel)² avance ~linéairement
            prec_prog = 0.0 if not np.isfinite(u_lat) else \
                min((p_lat / max(u_lat, 1e-9)) ** 2, (p_rad / max(u_rad, 1e-9)) ** 2)
            progress = min(self.map.coverage / st.min_coverage, self.map.turns / st.min_turns,
                           max(prec_prog, self.map.turns / st.max_turns), 1.0)
            if self._stable:
                sub += f" · consignes stables {self._stable}/{st.stable_checks}"
                progress = max(progress, min(self._stable / st.stable_checks, 0.99))
            btn = "Terminer maintenant" if self._can_stop_now() else "Reprendre la mesure"
            coach = verdict
        elif self.phase == Phase.CORRECTION:
            a = self._current_action()
            total = len(self.plan.actions) if self.plan else 0
            progress = len(self.done) / total if total else 1.0
            if a is not None:
                title = f"Rayon {self.geom.label(a.spoke)} ({a.side_name}) : {a.verb.lower()} {a.amount}"
                gap = float(wrap180(phi - a.angle_deg))
                where = "il est face aux capteurs" if abs(gap) < 1.5 else \
                    f"amenez-le sous les capteurs ({theme.fr(gap, 0, signed=True)}°)"
                sub = f"{a.effect} · {where} · {len(self.done)} / {total} corrections faites"
                btn = "Fait ✓"
            else:
                title = "Corrections terminées"
                sub = "Lancez la vérification : une nouvelle cartographie va être faite." + countdown
                btn = "Lancer la vérification"
        else:  # DONE
            lat_pp = self.plan.lat_pp_before if self.plan else 0
            rad_pp = self.plan.rad_pp_before if self.plan else 0
            title = "Roue dévoilée ✓"
            sub = (f"Voile {theme.fr(lat_pp)} mm · saut {theme.fr(rad_pp)} mm · "
                   f"{self.iteration} itération(s){countdown}")
            progress = 1.0
            btn = "Nouvelle roue"

        self.banner_title.setText(title)
        self.banner_sub.setText(sub)
        self.btn_primary.setText(btn)
        self.btn_primary.setEnabled(btn_enabled)
        self.ring.set_value(progress, theme.TIGHTEN if self.phase == Phase.DONE else theme.ACCENT)
        if coach:
            self.coach.setText("●  " + coach)
            self.coach.setStyleSheet(f"color: {vcolor}; padding: 6px 12px; border-radius: 10px;"
                                     f"background: {theme.SURFACE_2}; border: 1px solid {theme.BORDER};")
            self.coach.show()
        else:
            self.coach.hide()

    def _live_banner(self):
        """Bandeau du mode continu : (titre, sous-titre, progression, bouton)."""
        title = "Mode continu : serrez / desserrez en faisant tourner"
        btn = "Nouvelle référence"
        now, ref = self._live_now, self.live_ref
        if now is None:
            return (title, f"Faites un tour complet : couverture {self.live.coverage * 100:.0f} %",
                    self.live.coverage, btn)
        if ref is None:
            return title, "Prise de la référence…", 0.95, btn
        f = theme.fr
        lat_pp, rad_pp = peak_to_peak(now[0]), peak_to_peak(now[1])
        r_lat, r_rad = peak_to_peak(ref[0]), peak_to_peak(ref[1])
        d_lat, d_rad = now[0] - ref[0], now[1] - ref[1]
        sub = (f"voile {f(r_lat)} → {f(lat_pp)} mm · saut {f(r_rad)} → {f(rad_pp)} mm · "
               f"changement max voile {f(float(np.nanmax(np.abs(d_lat))))} / saut "
               f"{f(float(np.nanmax(np.abs(d_rad))))} mm")
        i = self.spoke_under_sensors()
        if i is not None:
            centers = self.geom.bin_centers_deg()
            a = self.geom.spoke_angles_deg()[i]
            ok = np.isfinite(d_lat)
            if ok.sum() > 2:
                dl = float(np.interp(a, centers[ok], d_lat[ok], period=360))
                dr = float(np.interp(a, centers[ok], d_rad[ok], period=360))
                sub += (f" · rayon {self.geom.label(i)} : voile {f(dl, 2, signed=True)}, "
                        f"saut {f(dr, 2, signed=True)} mm")
                ref_w = getattr(self, "live_ref_width", None)
                if ref_w is not None:
                    dw = self.live.side_profiles()[2] - ref_w
                    okw = np.isfinite(dw)
                    if okw.sum() > len(dw) // 2:
                        dw -= np.nanmean(dw)
                        here = float(np.interp(a, centers[okw], dw[okw], period=360))
                        sub += f", largeur {f(here, 2, signed=True)} mm"
                        if abs(here) >= WIDTH_CHANGE_MM:
                            sub += " ⚠ jante pincée ?"
        st = self.settings
        progress = 0.5 * min(1.0, st.lat_tolerance_mm / max(lat_pp, 1e-6)) + \
            0.5 * min(1.0, st.rad_tolerance_mm / max(rad_pp, 1e-6))   # 1 = dans les tolérances
        return title, sub, progress, btn

    def closeEvent(self, e):
        if self.mic is not None:
            self.mic.stop()
        self.bench.close()
        super().closeEvent(e)

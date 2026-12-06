"""Fenêtre principale et déroulé du dévoilage.

Déroulé (machine à états :class:`Phase`)
----------------------------------------
1. **Initialisation** — l'opérateur amène le marqueur ArUco face aux
   capteurs ; l'angle doit être ~0° pour définir l'origine.
2. **Rotation** — il fait tourner la roue ; on le coache sur la vitesse et
   on compte les rayons sur un tour (ce qui permettra de suivre l'angle
   même quand le marqueur est caché). La cartographie démarre déjà.
3. **Cartographie** — on continue jusqu'à ``min_turns`` tours et une
   couverture suffisante de toutes les cases angulaires.
4. **Correction** — le solveur propose les actions ; l'opérateur amène
   chaque rayon sous les capteurs et applique la consigne.
5. **Vérification** — nouvelle cartographie ; si hors tolérance on repart
   en correction (itération suivante), sinon la roue est terminée.

Dans la maquette, un opérateur virtuel (:mod:`devoileur.simulator`) joue
tout le scénario en boucle, et les étapes du fil d'Ariane sont cliquables.
"""

from __future__ import annotations

import time
from collections import deque
from enum import IntEnum

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                             QPushButton, QVBoxLayout, QWidget, QButtonGroup)

from . import theme
from .config import Settings
from .mapping import RevolutionMap, peak_to_peak
from .model import InfluenceModel, WheelGeometry, wrap180
from .simulator import WheelSimulator
from .solver import CorrectionPlan, compute_plan
from .vision import (MARKER_ID, ArucoTracker, CameraSource, SyntheticCamera, bgr_to_qimage,
                     qimage_to_gray)
from .widgets.actions import ActionsList
from .widgets.camera_view import CameraView
from .widgets.charts import ProfileChart, SensorTile
from .widgets.common import Card, Logo, MetricTile, ProgressRing, StatusPill, hbox
from .widgets.dial import AngleDial, SpeedGauge
from .widgets.stepper import Stepper
from .widgets.wheel3d import Wheel3DView

SAMPLE_DT = 0.02        # 50 Hz, cadence des capteurs
UI_DT = 1 / 30          # 30 Hz, rafraîchissement écran et caméra
AUTO_DELAY_S = 2.5      # délai des enchaînements automatiques de la démo
DWELL_S = 1.3           # temps passé sur un rayon avant de le considérer corrigé


class Phase(IntEnum):
    INIT = 0
    ROTATION = 1
    MAPPING = 2
    CORRECTION = 3
    VERIFY = 4
    DONE = 5


STEP_LABELS = ["Initialisation", "Rotation", "Cartographie", "Correction", "Vérification"]


class MainWindow(QMainWindow):
    def __init__(self, camera_index: int | None = None, seed: int = 7):
        super().__init__()
        self.setWindowTitle("Dévoileur — maquette")
        self.settings = Settings()
        self.geom = WheelGeometry()
        self.model = InfluenceModel(self.geom)
        self.seed = seed
        self.sim = WheelSimulator(self.geom, seed)
        self.map = RevolutionMap(self.geom, self.settings.min_samples_per_bin)
        self.synth = SyntheticCamera(self.geom.n_spokes, self.geom.sensor_angle_deg)
        self.tracker = ArucoTracker()
        self.camera = CameraSource(camera_index) if camera_index is not None else None

        self.phase = Phase.INIT
        self.plan: CorrectionPlan | None = None
        self.iteration = 1
        self.done: set[int] = set()
        self.dwell = 0.0
        self.auto_at: float | None = None      # échéance d'un enchaînement automatique
        self.rotation_turns = 0.0
        self.rejected = 0
        self.reading = (0.0, 0.0, 0.0)
        self.marker_angle: float | None = None
        self.detections = []
        self._t = 0.0
        self._sim_acc = self._ui_acc = 0.0
        self._fps = 0.0
        self._log = deque(maxlen=5)
        self._frame = 0

        self._build_ui()
        self.set_phase(Phase.INIT)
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
        self.camera_view.setMinimumHeight(300)
        cam_card.body.addWidget(self.camera_view)
        left.addWidget(cam_card)

        ref_card = Card("Repère & vitesse")
        self.dial = AngleDial(self.geom, self.settings)
        self.dial.setFixedSize(224, 224)
        self.speed = SpeedGauge(self.settings)
        self.lbl_spokes = MetricTile("Rayons")
        self.lbl_turns = MetricTile("Tours")
        side = QVBoxLayout()
        side.setSpacing(10)
        side.addWidget(self.speed)
        side.addLayout(hbox(self.lbl_spokes, self.lbl_turns, spacing=10))
        ref_card.body.addLayout(hbox(self.dial, side, spacing=14))
        left.addWidget(ref_card)

        log_card = Card("Journal")
        self.log_label = QLabel()
        self.log_label.setTextFormat(Qt.RichText)
        self.log_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.log_label.setWordWrap(True)
        log_card.body.addWidget(self.log_label, 1)
        left.addWidget(log_card, 1)
        lw = QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(470)
        left.setContentsMargins(0, 0, 0, 0)
        body.addWidget(lw)

        # colonne centrale : 3D + profil
        center = QVBoxLayout()
        center.setSpacing(14)
        card3d = Card("Voile & saut — vue 3D temps réel")
        self.view3d = Wheel3DView(self.geom)
        card3d.header.addWidget(QLabel("Exagération"))
        group = QButtonGroup(self)
        for k in (20, 50, 100):
            b = QPushButton(f"×{k}")
            b.setObjectName("Seg")
            b.setCheckable(True)
            b.setChecked(k == 50)
            b.clicked.connect(lambda _, v=k: self.view3d.set_exaggeration(v))
            group.addButton(b)
            card3d.header.addWidget(b)
        card3d.body.addWidget(self.view3d)
        center.addWidget(card3d, 3)
        prof = Card("Profil déroulé — repère ArUco = 0°")
        legend = QLabel("<span style='color:#fff'>┄</span> prévu après corrections   "
                        f"<span style='color:{theme.TIGHTEN}'>▲</span> serrer   "
                        f"<span style='color:{theme.LOOSEN}'>▼</span> desserrer")
        legend.setStyleSheet(f"color: {theme.TEXT_FAINT}; font-size: 12px;")
        prof.header.addWidget(legend)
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
        for i, m in enumerate((self.m_lat, self.m_rad, self.m_cov, self.m_iter)):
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
            Phase.INIT: ("Nouvelle roue — alignez le repère", theme.TEXT_DIM),
            Phase.ROTATION: ("Origine définie sur le rayon 01", theme.ACCENT),
            Phase.MAPPING: ("Cartographie démarrée", theme.TEXT_DIM),
            Phase.VERIFY: (f"Vérification — itération {self.iteration}", theme.TEXT_DIM),
        }
        if phase in messages:
            self.log(*messages[phase])
        self.phase = phase
        self.auto_at = None
        if phase == Phase.INIT:
            self.map.reset()
            self.plan = None
        elif phase == Phase.ROTATION:
            self.rotation_turns = 0.0
            self.map.reset()
        elif phase in (Phase.MAPPING, Phase.VERIFY):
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
        self.stepper.set_current(min(int(phase), 4), finished=phase == Phase.DONE)

    def jump_to(self, step: int) -> None:
        """Clic sur le fil d'Ariane (maquette) : saute directement à une étape."""
        target = Phase(step)
        if target in (Phase.CORRECTION, Phase.VERIFY) and self.plan is None:
            self._fast_forward_mapping()          # se termine en CORRECTION (ou DONE)
            if target == Phase.CORRECTION:
                return
        self.set_phase(target)

    def restart(self) -> None:
        """Nouvelle roue (nouveau tirage de voile dans la simulation)."""
        self.seed += 1
        self.sim = WheelSimulator(self.geom, self.seed)
        self.iteration = 1
        self.set_phase(Phase.INIT)

    def _primary_clicked(self) -> None:
        if self.phase == Phase.INIT:
            self.set_phase(Phase.ROTATION)
        elif self.phase == Phase.CORRECTION:
            cur = self._current_action()
            if cur is None:
                self.set_phase(Phase.VERIFY)
            else:
                self._apply(cur)
        elif self.phase == Phase.DONE:
            self.restart()
        elif self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            self.map.reset()
            self.rotation_turns = 0.0

    def _fast_forward_mapping(self) -> None:
        """Cartographie instantanée (2,2 tours à 40 °/s) pour explorer la maquette."""
        self.set_phase(Phase.MAPPING)
        for _ in range(int(2.2 * 360 / (40 * SAMPLE_DT))):
            self.sim.rot_deg = (self.sim.rot_deg + 40 * SAMPLE_DT) % 360
            g, d, s = self.sim.read()
            self.map.add(self.sim.phi_under_sensor(), (g - d) / 2, -s)
        self._finish_mapping()

    def _finish_mapping(self) -> None:
        lat, rad = self.map.profiles()
        plan = compute_plan(self.geom, self.model, lat, rad, self.settings.turn_quantum,
                            self.settings.max_turns_per_spoke)
        ok = (plan.lat_pp_before <= self.settings.lat_tolerance_mm and
              plan.rad_pp_before <= self.settings.rad_tolerance_mm)
        was_verify = self.phase == Phase.VERIFY
        self.plan = plan
        self.log(f"Mesure : voile {theme.fr(plan.lat_pp_before)} mm · saut "
                 f"{theme.fr(plan.rad_pp_before)} mm", theme.TEXT)
        if ok or not plan.actions:
            self.log("Roue dans les tolérances ✓", theme.TIGHTEN)
            self.set_phase(Phase.DONE)
        else:
            if was_verify:
                self.iteration += 1
            self.log(f"{len(plan.actions)} corrections proposées (prévu "
                     f"{theme.fr(plan.lat_pp_after)} mm)", theme.WARN)
            self.set_phase(Phase.CORRECTION)

    def _current_action(self):
        if not self.plan:
            return None
        for a in self.plan.actions:
            if a.spoke not in self.done:
                return a
        return None

    def _apply(self, action) -> None:
        self.sim.apply(action.spoke, action.turns)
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
        self._sim_acc += dt
        while self._sim_acc >= SAMPLE_DT:
            self._sim_acc -= SAMPLE_DT
            self._sample(SAMPLE_DT)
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
        if self.phase == Phase.INIT:
            return "align", None
        if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            return "spin", None
        if self.phase == Phase.CORRECTION:
            a = self._current_action()
            if a is not None:
                return "goto", self.geom.sensor_angle_deg - a.angle_deg
        return "still", None

    def _sample(self, dt: float) -> None:
        """Une mesure capteurs (50 Hz) et la logique de phase associée."""
        mode, target = self._operator()
        self.sim.step(dt, mode, target)
        g, d, s = self.sim.read()
        self.reading = (g, d, s)
        phi = self.sim.phi_under_sensor()
        speed = abs(self.sim.speed)
        st = self.settings

        if self.phase == Phase.INIT:
            aligned = abs(float(wrap180(phi))) <= st.align_tolerance_deg and speed < 3
            if aligned and self.auto_at is None:
                self.auto_at = self._t + AUTO_DELAY_S
            elif not aligned:
                self.auto_at = None

        elif self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            if 2 < speed <= st.speed_reject:
                self.map.add(phi, (g - d) / 2, -s)
            elif speed > st.speed_reject:
                self.rejected += 1
            if self.phase == Phase.ROTATION:
                self.rotation_turns += speed * dt / 360
                if self.rotation_turns >= 1.0:
                    self.log(f"{self.geom.n_spokes} rayons comptés", theme.ACCENT)
                    self.phase = Phase.MAPPING
                    self.stepper.set_current(int(Phase.MAPPING))
            elif self.map.is_complete(st.min_turns, st.min_coverage):
                self._finish_mapping()

        elif self.phase == Phase.CORRECTION:
            a = self._current_action()
            if a is None:
                if self.auto_at is None:
                    self.auto_at = self._t + AUTO_DELAY_S
            elif abs(float(wrap180(phi - a.angle_deg))) < 1.5 and speed < 4:
                self.dwell += dt
                if self.dwell >= DWELL_S:
                    self._apply(a)
            else:
                self.dwell = 0.0

        elif self.phase == Phase.DONE and self.auto_at is None:
            self.auto_at = self._t + 8.0

    def _update_camera(self) -> None:
        """Image caméra + détection ArUco → angle monde du marqueur."""
        if self.camera is not None:
            frame = self.camera.read()
            if frame is None:
                return
            img = bgr_to_qimage(frame)
            gray = frame.mean(axis=2).astype(np.uint8)
            source = "WEBCAM"
        else:
            img = self.synth.render(self.sim.rot_deg)
            gray = qimage_to_gray(img)
            source = "SIMULATION"
        if self._frame % 2 == 0 or not self.detections:   # détection à 15 Hz suffit
            self.detections = self.tracker.detect(gray)
        calib = self.synth.calib
        marker = [c for i, c in self.detections if i == MARKER_ID]
        if marker:
            cx, cy = marker[0].mean(axis=0)
            self.marker_angle = calib.angle_of(cx, cy)
            self._tracked = True
        else:
            # repli : suivi par comptage des rayons (ici : vérité du simulateur)
            self.marker_angle = self.sim.rot_deg
            self._tracked = False
        self.camera_view.set_frame(img, self.detections, calib, self.geom.sensor_angle_deg,
                                   self.marker_angle, self._fps, source)

    # ======================================================================
    # Rafraîchissement de l'affichage
    # ======================================================================
    def _profiles_for_display(self):
        """(voile, saut, prévu voile, prévu saut) selon la phase."""
        n = self.geom.n_bins
        empty = np.full(n, np.nan)
        if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            lat, rad = self.map.profiles()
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
        phi = self.sim.phi_under_sensor()
        lat, rad, plat, prad = self._profiles_for_display()
        in_correction = self.phase == Phase.CORRECTION and self.plan is not None
        actions = {a.spoke: a.turns for a in self.plan.actions} if in_correction else {}
        cur = self._current_action() if in_correction else None

        # vue 3D, profil, cadran
        self.view3d.set_state(self.sim.rot_deg, lat, rad, actions, self.done,
                              cur.spoke if cur else None)
        if self._frame % 2 == 0:  # le profil évolue lentement : 15 Hz
            self.chart.set_data(lat, rad, plat, prad, phi, actions)
        self.dial.set_state(self.marker_angle if self.marker_angle is not None else self.sim.rot_deg,
                            getattr(self, "_tracked", True))
        self.speed.set_speed(self.sim.speed, self.phase in (Phase.ROTATION, Phase.MAPPING,
                                                            Phase.VERIFY))
        gl, dr, sa = self.reading
        self.tile_l.push(gl)
        self.tile_r.push(dr)
        self.tile_s.push(sa)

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
        cov = self.map.coverage
        self.m_cov.set_value(f"{cov * 100:.0f}", f"{theme.fr(self.map.turns, 1)} tour(s) mesuré(s)",
                             theme.TIGHTEN if cov >= st.min_coverage else theme.TEXT_DIM)
        self.m_iter.set_value(str(self.iteration), "jusqu'à tolérance", theme.TEXT_DIM)
        counted = min(g.n_spokes, int(self.rotation_turns * g.n_spokes)) \
            if self.phase == Phase.ROTATION else g.n_spokes
        if self.phase == Phase.INIT:
            counted = 0
        self.lbl_spokes.set_value(f"{counted}", f"sur {g.n_spokes}" if counted < g.n_spokes
                                  else "suivi actif", theme.TIGHTEN if counted == g.n_spokes
                                  else theme.TEXT_DIM)
        self.lbl_turns.set_value(theme.fr(self.map.turns, 1),
                                 f"objectif {theme.fr(st.min_turns, 0)}", theme.TEXT_DIM)

        # actions
        if self.plan is not None and in_correction:
            self.actions.set_progress(self.done, cur.spoke if cur else None)
            self.act_summary.setText(
                f"{len(self.done)}/{len(self.plan.actions)}  ·  voile "
                f"{theme.fr(self.plan.lat_pp_before)} → {theme.fr(self.plan.lat_pp_after)} mm")
        else:
            self.act_summary.setText("")

        # pastilles
        self.pill_sensors.set_state("simulés · 50 Hz", theme.TIGHTEN)
        self.pill_camera.set_state(("webcam" if self.camera else "synthétique") +
                                   f" · {self._fps:.0f} ips",
                                   theme.TIGHTEN if self.detections else theme.WARN)
        self.pill_mode.set_state("maquette", theme.ACCENT)
        self.cam_info.setText(f"ArUco 4x4 · ID {MARKER_ID}  ·  " +
                              ("repère détecté" if self.detections else "repère masqué"))
        self._refresh_banner(phi)

    def _refresh_banner(self, phi: float) -> None:
        st = self.settings
        verdict, vcolor = self.speed.verdict()
        coach = ""
        countdown = "" if self.auto_at is None else \
            f"  (auto dans {max(0.0, self.auto_at - self._t):.0f} s)"
        btn_enabled = True

        if self.phase == Phase.INIT:
            delta = float(wrap180(phi))
            title = "Alignez le repère ArUco face aux capteurs"
            sub = (f"Tournez doucement la roue jusqu'à 0°. Écart actuel : "
                   f"{theme.fr(delta, 1, signed=True)}°{countdown}")
            progress = max(0.0, 1 - abs(delta) / 90)
            btn = "Définir l'origine"
            btn_enabled = abs(delta) <= st.align_tolerance_deg * 1.5
        elif self.phase == Phase.ROTATION:
            n = min(self.geom.n_spokes, int(self.rotation_turns * self.geom.n_spokes))
            title = "Faites tourner la roue régulièrement"
            sub = f"Comptage des rayons : {n} / {self.geom.n_spokes} — un tour complet est nécessaire"
            progress = self.rotation_turns
            btn = "Recommencer le tour"
            coach = verdict
        elif self.phase in (Phase.MAPPING, Phase.VERIFY):
            title = "Cartographie du voile en cours" if self.phase == Phase.MAPPING else \
                f"Vérification — itération {self.iteration}"
            sub = (f"Couverture {self.map.coverage * 100:.0f} % · "
                   f"{theme.fr(self.map.turns, 1)} / {theme.fr(st.min_turns, 0)} tours · "
                   "continuez à tourner sans à-coups")
            if self.rejected:
                sub += f" · {self.rejected} mesures ignorées (trop vite)"
            progress = min(self.map.coverage / st.min_coverage, self.map.turns / st.min_turns)
            btn = "Reprendre la mesure"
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
                sub = f"{where} · {len(self.done)} / {total} corrections faites"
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

    def closeEvent(self, e):
        if self.camera is not None:
            self.camera.release()
        super().closeEvent(e)

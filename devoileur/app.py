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
from .config import update_bench_file
from .mechanics import MATERIALS, RimModel
from .model import WheelGeometry, wrap180
from .bench import Sample, SimBench
from .solver import CorrectionPlan, compute_plan
from .vision import MARKER_ID
from .widgets.actions import ActionsList
from .widgets.camera_view import CameraView
from .widgets.charts import ProfileChart, SensorTile
from .widgets.common import Card, Logo, MetricTile, ProgressRing, StatusPill, hbox
from .widgets.dial import AngleDial, SpeedGauge
from .widgets.stepper import Stepper
from .widgets.wheel3d import Wheel3DView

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
        # en réel : nombre de rayons compté par la caméra, sauf s'il est imposé (--rayons)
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
        self.camera_view.clicked.connect(self._camera_clicked)
        cam_card.body.addWidget(self.camera_view)
        left.addWidget(cam_card)

        ref_card = Card("Repère & vitesse")
        self.dial = AngleDial(self.geom, self.settings)
        self.dial.setFixedSize(224, 224)
        self.speed = SpeedGauge(self.settings)
        self.lbl_spokes = MetricTile("Rayons")
        self.lbl_turns = MetricTile("Tours")
        self.btn_side = QPushButton()
        self.btn_side.setObjectName("Ghost")
        self.btn_side.setToolTip("Côté (bride) vers lequel part le rayon qui porte l'ID 0.\n"
                                 "Décide de toutes les consignes gauche / droite : à vérifier !")
        self.btn_side.clicked.connect(self._toggle_side)
        self._update_side_button()
        side = QVBoxLayout()
        side.setSpacing(10)
        side.addWidget(self.speed)
        side.addLayout(hbox(self.lbl_spokes, self.lbl_turns, spacing=10))
        side.addWidget(self.btn_side)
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
        self.spokes_confirmed = self._spokes_forced
        self.geom.count_known = self._spokes_forced
        self.iteration = 1
        self.log("Nouvelle roue — faites-la tourner", theme.TEXT_DIM)
        self.set_phase(Phase.ROTATION)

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
            self.bench.reset_sensors()
            self.map.reset()
            self.rotation_turns = 0.0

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
        return compute_plan(self.geom, self.model, lat, rad, st.turn_quantum,
                            st.max_turns_per_spoke, tol_lat=st.lat_tolerance_mm,
                            tol_rad=st.rad_tolerance_mm,
                            prudence=1.0 if self.gains_measured else st.first_prudence)

    def _finish_mapping(self) -> None:
        st = self.settings
        raw_lat, raw_rad = self.map.profiles()
        # filtrage physique : ne garder que ce que des tensions de rayons peuvent produire
        lat, rad = self.model.fit(raw_lat, raw_rad)
        self.raw = (raw_lat, raw_rad)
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
            # raideur réelle de la jante : effet mesuré des corrections / effet prévu
            f_lat, f_rad = self.model.identify((self.plan.lat_before, self.plan.rad_before),
                                               (lat, rad), turns)
            self.gains_measured = True
            self.log(f"Raideur de la jante ajustée (voile ×{theme.fr(1 / f_lat, 2)}, saut "
                     f"×{theme.fr(1 / f_rad, 2)}) : 1 tour ≈ {theme.fr(self.model.lat_mm_per_turn, 2)} mm "
                     f"de voile, {theme.fr(self.model.rad_mm_per_turn, 2)} mm de saut", theme.ACCENT)
        plan = self._compute_plan(lat, rad)
        ok = (plan.lat_pp_before <= st.lat_tolerance_mm and
              plan.rad_pp_before <= st.rad_tolerance_mm)
        self.plan = plan
        self.log(f"Mesure (filtrée) : voile {theme.fr(plan.lat_pp_before)} mm · saut "
                 f"{theme.fr(plan.rad_pp_before)} mm", theme.TEXT)
        if ok or not plan.actions:
            self.log("Roue dans les tolérances ✓", theme.TIGHTEN)
            self.set_phase(Phase.DONE)
        else:
            if was_verify:
                self.iteration += 1
            n_l = sum(1 for a in plan.actions if a.side_name == "gauche")
            self.log(f"{len(plan.actions)} corrections ({n_l} à gauche, {len(plan.actions) - n_l} à droite) "
                     f"· prévu voile {theme.fr(plan.lat_pp_after)} / saut {theme.fr(plan.rad_pp_after)} mm"
                     + ("" if self.gains_measured else " (prudence 70 % : raideur à mesurer)"),
                     theme.WARN)
            self.set_phase(Phase.CORRECTION)

    def _current_action(self):
        if not self.plan:
            return None
        for a in self.plan.actions:
            if a.spoke not in self.done:
                return a
        return None

    def _apply(self, action) -> None:
        self.bench.apply(action.spoke, action.turns)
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
        if self.phase == Phase.INIT:
            return "align", None
        if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            return "spin", None
        if self.phase == Phase.CORRECTION:
            a = self._current_action()
            if a is not None:
                return "goto", self.geom.sensor_angle_deg - a.angle_deg
        return "still", None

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
            self.plan = self._compute_plan(self.plan.lat_before, self.plan.rad_before)
            self.done = set()
            self.actions.set_actions(self.plan.actions, "Aucune correction nécessaire.")
            self.log("Corrections recalculées", theme.WARN)

    def _camera_clicked(self, x: float, y: float) -> None:
        self.bench.set_center(x, y)
        self.log("Centre du moyeu placé à la main", theme.ACCENT)

    def _on_sample(self, smp: Sample) -> None:
        """Une mesure capteurs et la logique de phase associée."""
        dt, speed, st = smp.dt, smp.speed, self.settings
        if smp.phi is None:
            self.lost += 1
            if self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
                return        # sans angle, la mesure ne peut pas être placée sur la roue
            phi = self._phi
        else:
            phi = self._phi = smp.phi

        if self.phase == Phase.INIT:
            aligned = (smp.phi is not None and speed < 3 and
                       abs(float(wrap180(phi))) <= st.align_tolerance_deg)
            if aligned and self.auto_at is None:
                self.auto_at = self._t + AUTO_DELAY_S
            elif not aligned:
                self.auto_at = None

        elif self.phase in (Phase.ROTATION, Phase.MAPPING, Phase.VERIFY):
            if speed > 2:     # angle connu (repères suivis) : la mesure est bonne
                self.map.add(phi, smp.lat_raw, smp.rad_raw)
            if self.phase == Phase.ROTATION:
                self.rotation_turns += speed * dt / 360
                if self.rotation_turns >= 1.0 and self._confirm_spokes():
                    self.log(f"{self.geom.n_spokes} rayons comptés", theme.ACCENT)
                    self.phase = Phase.MAPPING
                    self.stepper.set_current(int(Phase.MAPPING) - FIRST_STEP)
            elif self.map.is_complete(st.min_turns, st.min_coverage, st.precision_mm):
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
        self.view3d.set_state(self.bench.rot_deg, lat, rad, actions, self.done,
                              cur.spoke if cur else None, markers)
        if self._frame % 2 == 0:  # le profil évolue lentement : 15 Hz
            self.chart.set_data(lat, rad, plat, prad, phi, actions, markers, self.raw)
        self.dial.set_state(self.bench.marker_angle, self.bench.tracked, markers)
        self.speed.set_speed(self.bench.speed, self.phase in (Phase.ROTATION, Phase.MAPPING,
                                                              Phase.VERIFY), self.bench.tracking)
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
        cov = self.map.coverage
        self.m_cov.set_value(f"{cov * 100:.0f}", f"{theme.fr(self.map.turns, 1)} tour(s) mesuré(s)",
                             theme.TIGHTEN if cov >= st.min_coverage else theme.TEXT_DIM)
        self.m_iter.set_value(str(self.iteration), "jusqu'à tolérance", theme.TEXT_DIM)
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
        self.bench.close()
        super().closeEvent(e)

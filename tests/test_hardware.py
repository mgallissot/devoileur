"""Tests du banc réel sans matériel : lecture série et suivi d'angle."""

import unittest

import numpy as np

from devoileur.hardware import INVALID, AngleTracker, ClockSync, MarkerSet, parse_line
from devoileur.model import wrap180


class ParseTests(unittest.TestCase):
    def test_current_firmware(self):
        lat, rad, tiles, t = parse_line("saut:-0.13 voile:0.06 sautPP:0.13 voilePP:0.06")
        self.assertIsNone(t)
        self.assertAlmostEqual(lat, 0.06)
        self.assertAlmostEqual(rad, 0.13)      # rad = −saut
        self.assertEqual(len(tiles), 3)

    def test_raw_format(self):
        lat, rad, _, t = parse_line("t:1653 g:14.2 d:9.0 s:11.5")
        self.assertAlmostEqual(lat, 2.6)
        self.assertAlmostEqual(rad, -11.5)
        self.assertAlmostEqual(t, 1.653)

    def test_invalid_reading(self):
        self.assertEqual(parse_line("t:10 g:-1 d:20 s:27"), INVALID)

    def test_clock_sync_ignores_usb_bursts(self):
        clk = ClockSync()
        # mesures toutes les 10 ms, arrivées par paquets de 5 (latence 2 à 42 ms)
        out = [clk.to_pc(k * 0.010, 100 + (k // 5) * 0.050 + 0.002) for k in range(50)]
        steps = [b - a for a, b in zip(out[5:], out[6:])]   # après le 1er paquet (mise en route)
        self.assertTrue(all(abs(s - 0.010) < 1e-6 for s in steps))

    def test_messages_are_ignored(self):
        self.assertIsNone(parse_line("--- ZERO ---"))
        self.assertIsNone(parse_line("Capteur saut OK (adresse 0x30)"))


class TrackerTests(unittest.TestCase):
    def test_interpolates_across_360(self):
        tr = AngleTracker()
        tr.add(0.0, 350.0)
        tr.add(0.4, 10.0)                       # +20° en passant par 0°
        self.assertAlmostEqual(tr.angle_at(0.2), 0.0, places=6)
        self.assertAlmostEqual(tr.speed_at(0.4), 50.0, places=6)

    def test_extrapolates_briefly_then_gives_up(self):
        tr = AngleTracker()
        for k in range(5):
            tr.add(k * 0.1, 30.0 * k * 0.1)     # 30 °/s
        self.assertAlmostEqual(tr.angle_at(0.5), 15.0, places=4)
        self.assertIsNone(tr.angle_at(2.0))

    def test_no_interpolation_across_long_gap(self):
        tr = AngleTracker()
        tr.add(0.0, 10.0)
        tr.add(3.0, 20.0)                       # 3 s sans rien : la roue a pu faire 2 tours
        self.assertIsNone(tr.angle_at(1.5))

    def test_dead_reckoning_corrected_when_marker_returns(self):
        tr = AngleTracker()
        tr.add(0.0, 0.0)                        # marqueur
        for k in range(1, 10):                  # estime : dérive de +0,5° par image
            tr.add(k * 0.1, 10.0 * k * 0.1 + 0.5 * k, anchored=False)
        self.assertTrue(tr.dead_reckoning)
        tr.add(1.0, 10.0, anchored=True, correction=-5.0)   # vrai : 10°, estimé : 15°
        self.assertFalse(tr.dead_reckoning)
        for k in range(1, 10):                  # tout le passage masqué est rattrapé
            self.assertAlmostEqual(tr.angle_at(k * 0.1), k * 1.0, places=6)


class SensorLockTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        self.tmp = Path(tempfile.mkdtemp()) / "banc.json"

    def test_locks_when_stable_then_ignores_id1(self):
        from devoileur.hardware import SensorLock
        from devoileur.vision import CameraCalibration
        c = CameraCalibration(1000, 550, 370, 1.0)
        lock = SensorLock(self.tmp)
        for k in range(SensorLock.N):
            lock.add(271.0 + 0.2 * (k % 3 - 1), c)
        self.assertTrue(lock.locked)
        self.assertAlmostEqual(lock.angle, 271.0, places=1)
        lock.add(200.0, c)                       # ID 1 masqué / faux : ignoré
        self.assertAlmostEqual(lock.angle, 271.0, places=1)
        # séance suivante, caméra immobile : reprise sans voir l'ID 1
        again = SensorLock(self.tmp)
        again.calibrated(CameraCalibration(1003, 551, 371, 1.0))
        self.assertTrue(again.locked)
        self.assertAlmostEqual(again.angle, 271.0, places=1)
        # caméra déplacée : on réapprend
        moved = SensorLock(self.tmp)
        moved.calibrated(CameraCalibration(1100, 500, 370, 1.0))
        self.assertFalse(moved.locked)

    def test_does_not_lock_while_moving(self):
        from devoileur.hardware import SensorLock
        from devoileur.vision import CameraCalibration
        c = CameraCalibration(1000, 550, 370, 1.0)
        lock = SensorLock(self.tmp)
        for k in range(SensorLock.N):
            lock.add(260.0 + k * 0.5, c)         # support en cours de réglage
        self.assertFalse(lock.locked)


class SpokeLayoutTests(unittest.TestCase):
    def test_snap_nearest_spoke(self):
        sp = 360 / 28
        self.assertEqual(MarkerSet.snap(7.4 * sp, 28)[0], 7)
        self.assertEqual(MarkerSet.snap(8.6 * sp, 28)[0], 9)
        self.assertEqual(MarkerSet.snap(-0.3 * sp, 28)[0], 0)
        self.assertEqual(MarkerSet.snap(-0.6 * sp, 28)[0], 27)   # juste avant le rayon 01
        self.assertAlmostEqual(MarkerSet.snap(-0.6 * sp, 28)[1], 0.4)

    def test_label_and_index_are_inverse(self):
        from devoileur.model import WheelGeometry
        g = WheelGeometry(n_spokes=32)
        for i in range(32):
            self.assertEqual(g.index_of_label(int(g.label(i))), i)
        self.assertEqual(g.index_of_label(1), 0)
        self.assertEqual(g.index_of_label(2), 31)     # n° 02 = premier rayon dans le sens horaire

    def test_grid_offset_finds_spoke_01_axis(self):
        from PyQt5.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        from devoileur.hardware import SpokeCounter
        from devoileur.vision import SyntheticCamera, qimage_to_gray
        cam = SyntheticCamera(28, 270.0)
        sc = SpokeCounter()
        for k in range(30):
            rot = 10.0 + 12.0 * k
            # marqueur ID 0 collé 4° avant l'axe de son rayon
            sc.add(qimage_to_gray(cam.render(rot)), cam.calib, rot - 4.0)
        delta, strength = sc.grid_offset(28)
        self.assertAlmostEqual(delta, 4.0, delta=0.6)
        self.assertGreater(strength, 4.0)


class OdometryTests(unittest.TestCase):
    """Rotation mesurée sur les rayons, sur des images de synthèse."""

    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_follows_rotation_and_stops(self):
        from devoileur.hardware import RingOdometry
        from devoileur.vision import SyntheticCamera, qimage_to_gray
        cam = SyntheticCamera(32, 270.0)
        rng = np.random.default_rng(1)
        # décor fixe très texturé (étagères...) + bruit de capteur
        decor = np.repeat(rng.normal(0, 35, (1, cam.W)), cam.H, axis=0)
        odo = RingOdometry()
        odo.n_spokes = 32
        fps, rot, est = 18.0, 10.0, 10.0
        speeds = [30.0] * 25 + [0.0] * 25 + [30.0] * 15 + [4.0] * 15   # roule, arrêt, repart, lent
        for k, v in enumerate(speeds):
            rot += v / fps
            img = qimage_to_gray(cam.render(rot)).astype(float) + decor + rng.normal(0, 3, decor.shape)
            step = odo.update(np.clip(img, 0, 255).astype(np.uint8), cam.calib)
            est += v / fps if step is None else step    # amorçage : 2 premières images
            if 25 <= k < 50 and k > 26:
                self.assertEqual(step, 0.0)             # arrêt : aucune rotation inventée
        self.assertLess(abs(float(wrap180(est - rot))), 4.0)   # ~4,4 s, dont 1,4 s à l'arrêt


class MarkerSetTests(unittest.TestCase):
    def test_learns_offsets_then_uses_any_marker(self):
        ms = MarkerSet()
        for rot in range(0, 100, 10):          # ID 0 et ID 3 vus ensemble ; ID 3 à +95°
            ms.wheel_angle({0: rot, 3: (rot + 95) % 360})
        self.assertAlmostEqual(ms.offset(3), 95.0, places=6)
        self.assertAlmostEqual(ms.wheel_angle({3: 15.0}), 280.0, places=6)   # ID 0 masqué

    def test_learns_from_other_markers_when_id0_hidden(self):
        """ID 4 n'est jamais vu avec l'ID 0 : il s'apprend par l'ID 3, déjà connu."""
        ms = MarkerSet()
        for rot in range(0, 100, 10):          # ID 0 + ID 3 (à +95°)
            ms.wheel_angle({0: rot, 3: (rot + 95) % 360})
        self.assertIsNone(ms.offset(4))
        for rot in range(200, 300, 10):        # ID 0 masqué : ID 3 + ID 4 (à +170°)
            self.assertAlmostEqual(ms.wheel_angle({3: (rot + 95) % 360, 4: (rot + 170) % 360}),
                                   rot, places=6)
        self.assertAlmostEqual(ms.offset(4), 170.0, places=6)
        self.assertAlmostEqual(ms.wheel_angle({4: 10.0}), 200.0, places=6)   # ID 4 seul

    def test_remembered_offsets_until_relearned(self):
        """Décalages de la séance précédente : utilisables dès la première image,
        puis remplacés par ceux réappris ; oubliés pour une nouvelle roue."""
        ms = MarkerSet()
        ms.load({"3": 95.0, "0": 12.0})            # l'ID 0 reste l'origine
        self.assertEqual(ms.offset(0), 0.0)
        self.assertAlmostEqual(ms.wheel_angle({3: 15.0}), 280.0, places=6)
        self.assertEqual(ms.learned(), {})
        for rot in range(0, 100, 10):              # marqueur recollé : vraiment à +97°
            ms.wheel_angle({0: rot, 3: (rot + 97) % 360})
        self.assertAlmostEqual(ms.offset(3), 97.0, places=6)
        self.assertAlmostEqual(ms.learned()[3], 97.0, places=6)
        ms.reset()
        self.assertIsNone(ms.offset(3))

    def test_rejects_inconsistent_detection(self):
        ms = MarkerSet()
        for rot in range(0, 100, 10):
            ms.wheel_angle({0: rot, 2: rot + 180, 4: rot + 90})
        # fausse détection de l'ID 4 à 40° de sa place : ignorée
        self.assertAlmostEqual(ms.wheel_angle({2: 200.0, 4: 150.0, 0: 20.0}), 20.0, places=4)


if __name__ == "__main__":
    unittest.main()

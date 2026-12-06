"""Tests du banc réel sans matériel : lecture série et suivi d'angle."""

import unittest

from devoileur.hardware import INVALID, AngleTracker, ClockSync, MarkerSet, parse_line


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
        tr.add(1.0, 10.0)                       # +20° en passant par 0°
        self.assertAlmostEqual(tr.angle_at(0.5), 0.0, places=6)
        self.assertAlmostEqual(tr.speed_at(1.0), 20.0, places=6)

    def test_extrapolates_briefly_then_gives_up(self):
        tr = AngleTracker()
        for k in range(5):
            tr.add(k * 0.1, 30.0 * k * 0.1)     # 30 °/s
        self.assertAlmostEqual(tr.angle_at(0.5), 15.0, places=4)
        self.assertIsNone(tr.angle_at(2.0))


class MarkerSetTests(unittest.TestCase):
    def test_learns_offsets_then_uses_any_marker(self):
        ms = MarkerSet()
        for rot in range(0, 100, 10):          # ID 0 et ID 3 vus ensemble ; ID 3 à +95°
            ms.wheel_angle({0: rot, 3: (rot + 95) % 360})
        self.assertAlmostEqual(ms.offset(3), 95.0, places=6)
        self.assertAlmostEqual(ms.wheel_angle({3: 15.0}), 280.0, places=6)   # ID 0 masqué

    def test_rejects_inconsistent_detection(self):
        ms = MarkerSet()
        for rot in range(0, 100, 10):
            ms.wheel_angle({0: rot, 2: rot + 180, 4: rot + 90})
        # fausse détection de l'ID 4 à 40° de sa place : ignorée
        self.assertAlmostEqual(ms.wheel_angle({2: 200.0, 4: 150.0, 0: 20.0}), 20.0, places=4)


if __name__ == "__main__":
    unittest.main()

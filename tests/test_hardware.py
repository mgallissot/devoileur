"""Tests du banc réel sans matériel : lecture série et suivi d'angle."""

import unittest

from devoileur.hardware import AngleTracker, parse_line


class ParseTests(unittest.TestCase):
    def test_current_firmware(self):
        lat, rad, tiles = parse_line("saut:-0.13 voile:0.06 sautPP:0.13 voilePP:0.06")
        self.assertAlmostEqual(lat, 0.06)
        self.assertAlmostEqual(rad, 0.13)      # rad = −saut
        self.assertEqual(len(tiles), 3)

    def test_raw_format(self):
        lat, rad, _ = parse_line("g:14.2 d:9.0 s:11.5")
        self.assertAlmostEqual(lat, 2.6)
        self.assertAlmostEqual(rad, -11.5)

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


if __name__ == "__main__":
    unittest.main()

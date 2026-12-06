"""Tests du cœur de calcul (sans interface) : ``python -m unittest``."""

import unittest

import numpy as np

from devoileur.mapping import RevolutionMap, peak_to_peak
from devoileur.model import InfluenceModel, WheelGeometry, wrap180
from devoileur.simulator import WheelSimulator
from devoileur.solver import compute_plan, format_turns


def _map_wheel(sim: WheelSimulator, geom: WheelGeometry) -> RevolutionMap:
    m = RevolutionMap(geom)
    for _ in range(int(2.2 * 360 / 0.8)):
        sim.rot_deg = (sim.rot_deg + 0.8) % 360
        g, d, s = sim.read()
        m.add(sim.phi_under_sensor(), (g - d) / 2, -s)
    return m


class ModelTests(unittest.TestCase):
    def test_wrap180(self):
        self.assertAlmostEqual(float(wrap180(190)), -170)
        self.assertAlmostEqual(float(wrap180(-190)), 170)

    def test_influence_is_balanced(self):
        """Colonnes centrées : on équilibre la jante, on ne la recentre pas."""
        a_lat, a_rad = InfluenceModel(WheelGeometry()).matrices()
        self.assertTrue(np.allclose(a_lat.mean(axis=0), 0))
        self.assertTrue(np.allclose(a_rad.mean(axis=0), 0))

    def test_tightening_pulls_towards_spoke_side(self):
        geom = WheelGeometry()
        a_lat, _ = InfluenceModel(geom).matrices()
        b0 = geom.bin_index(0.0)                    # rayon 01 : côté gauche
        self.assertLess(a_lat[b0, 0], 0)
        b1 = geom.bin_index(geom.spoke_spacing_deg)  # rayon 02 : côté droit
        self.assertGreater(a_lat[b1, 1], 0)


class MappingTests(unittest.TestCase):
    def test_offsets_do_not_matter(self):
        """Des capteurs décentrés (offset constant) donnent le même profil."""
        geom = WheelGeometry()
        maps = []
        for offset in (0.0, 3.7):
            m = RevolutionMap(geom)
            for phi in np.arange(0, 720, 1.0):
                m.add(phi, offset + np.sin(np.radians(phi)), 0.0)
            maps.append(m.profiles()[0])
        self.assertTrue(np.allclose(maps[0], maps[1]))

    def test_coverage_and_turns(self):
        geom = WheelGeometry()
        m = RevolutionMap(geom)
        for phi in np.arange(0, 720, 1.0):
            m.add(phi, 0.0, 0.0)
        self.assertGreaterEqual(m.turns, 1.99)
        self.assertEqual(m.coverage, 1.0)


class SolverTests(unittest.TestCase):
    def test_uncertainty_shrinks_with_turns(self):
        geom = WheelGeometry()
        rng = np.random.default_rng(3)
        m = RevolutionMap(geom)
        self.assertEqual(m.uncertainty()[0], float("inf"))
        res = []
        for turn in range(16):
            for phi in np.arange(0, 360, 0.5):            # 720 mesures par tour
                m.add(phi, np.sin(np.radians(phi)) + rng.normal(0, 1.0),
                      rng.normal(0, 2.0))
            res.append(m.uncertainty())
        noise_lat, noise_rad = m.noise()
        self.assertAlmostEqual(noise_lat, 1.0, delta=0.1)   # écart-type des capteurs retrouvé
        self.assertAlmostEqual(noise_rad, 2.0, delta=0.2)
        # 1/√tours : 4× plus de tours → 2× plus précis
        self.assertAlmostEqual(res[3][0] / res[15][0], 2.0, delta=0.2)
        self.assertTrue(m.is_complete(3, 0.97, (0.1, 0.2)))
        self.assertFalse(m.is_complete(3, 0.97, (0.01, 0.2)))

    def test_format_turns(self):
        self.assertEqual(format_turns(0.25), "¼ tour")
        self.assertEqual(format_turns(-1.125), "1 ⅛ tour")

    def test_converges_on_simulated_wheels(self):
        """Toutes les roues simulées passent sous tolérance en ≤ 5 itérations."""
        geom = WheelGeometry()
        model = InfluenceModel(geom)
        for seed in range(7, 12):
            sim = WheelSimulator(geom, seed)
            for _ in range(5):
                lat, rad = _map_wheel(sim, geom).profiles()
                plan = compute_plan(geom, model, lat, rad)
                self.assertLessEqual(len(plan.actions), 10)
                if peak_to_peak(lat) <= 0.5 and peak_to_peak(rad) <= 0.6:
                    break
                for a in plan.actions:
                    sim.apply(a.spoke, a.turns)
            else:
                self.fail(f"roue {seed} non dévoilée")


if __name__ == "__main__":
    unittest.main()

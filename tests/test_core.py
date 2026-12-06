"""Tests du cœur de calcul (sans interface) : ``python -m unittest``."""

import unittest

import numpy as np

from devoileur.mapping import RevolutionMap, peak_to_peak
from devoileur.mechanics import RimModel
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
        """Boucle complète (filtrage, prudence, identification) : sous tolérance en ≤ 5 itérations."""
        for seed in range(7, 12):
            geom = WheelGeometry(n_spokes=28, flange_left_mm=-35, flange_right_mm=35)
            model, sim = RimModel(geom), WheelSimulator(geom, seed)
            plan, measured = None, False
            for _ in range(5):
                lat, rad = model.fit(*_map_wheel(sim, geom).profiles())
                if plan is not None:
                    x = np.zeros(geom.n_spokes)
                    for a in plan.actions:
                        x[a.spoke] += a.turns
                    model.identify((plan.lat_before, plan.rad_before), (lat, rad), x)
                    measured = True
                if peak_to_peak(lat) <= 0.5 and peak_to_peak(rad) <= 0.6:
                    break
                plan = compute_plan(geom, model, lat, rad, prudence=1.0 if measured else 0.7)
                self.assertLessEqual(len(plan.actions), 10)
                for a in plan.actions:
                    sim.apply(a.spoke, a.turns)
            else:
                self.fail(f"roue {seed} non dévoilée")


class MechanicsTests(unittest.TestCase):
    def setUp(self):
        self.geom = WheelGeometry(n_spokes=28, flange_left_mm=-35, flange_right_mm=35)
        self.model = RimModel(self.geom)

    def test_tightening_pulls_towards_flange_and_hub(self):
        a_lat, a_rad = self.model.matrices(np.array([0.0, 360 / 28]))
        self.assertLess(a_lat[0, 0], 0)          # rayon 0 = gauche : la jante part à gauche
        self.assertGreater(a_lat[1, 1], 0)       # rayon 1 = droite : à droite
        self.assertLess(a_rad[0, 0], 0)          # et vers le moyeu (saut négatif)

    def test_steel_rim_orders_of_magnitude(self):
        self.assertTrue(0.1 < self.model.lat_mm_per_turn < 1.5)
        self.assertTrue(0.05 < self.model.rad_mm_per_turn < 0.5)
        self.assertGreater(self.model.width_deg, 2 * self.geom.spoke_spacing_deg)   # effet latéral étalé

    def test_pair_gives_pure_radial(self):
        """Serrer une paire gauche + droite voisine : saut sans voile notable."""
        a_lat, a_rad = self.model.matrices()
        one, pair = np.zeros(28), np.zeros(28)
        one[0] = 1.0
        pair[0] = pair[1] = 1.0
        self.assertLess(np.ptp(a_lat @ pair), 0.4 * np.ptp(a_lat @ one))   # voile en grande partie annulé
        self.assertGreater(np.ptp(a_rad @ pair), 1.3 * np.ptp(a_rad @ one))  # saut renforcé

    def test_fit_keeps_tension_shapes_and_rejects_a_seam(self):
        a_lat, a_rad = self.model.matrices()
        x = np.random.default_rng(0).normal(0, 1, 28)
        true_rad = a_rad @ x
        seam = np.zeros_like(true_rad)
        seam[40] = 1.0                           # bosse de soudure sur une seule case (2°)
        _, rad = self.model.fit(a_lat @ x, true_rad + seam)
        self.assertLess(np.max(np.abs(rad - true_rad)), 0.35)   # la soudure n'est pas suivie
        self.assertLess(np.std(rad - true_rad), 0.05)


if __name__ == "__main__":
    unittest.main()

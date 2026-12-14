"""Tests du cœur de calcul (sans interface) : ``python -m unittest``."""

import unittest

import numpy as np

from devoileur.mapping import LiveMap, RevolutionMap, WidthFilter, peak_to_peak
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


class LiveMapTests(unittest.TestCase):
    def test_follows_a_change_within_a_turn_or_two(self):
        """Mode continu : un changement de la jante apparaît en un ou deux tours,
        et rien ne vieillit roue arrêtée."""
        g = WheelGeometry(n_spokes=28)
        m = LiveMap(g)
        rng = np.random.default_rng(0)
        dt, speed = 0.02, 97.0                        # 50 Hz, un tour en ~4 s
        phi = 0.0

        def spin(turns, bump):
            nonlocal phi
            for _ in range(int(turns * 360 / (speed * dt))):
                phi = (phi + speed * dt) % 360
                lat = bump * np.exp(-((wrap180(phi - 90)) / 15) ** 2) + rng.normal(0, 0.3)
                m.add(dt, phi, lat, rng.normal(0, 0.3))

        spin(3, 0.0)
        self.assertGreater(m.coverage, 0.97)
        lat = m.profiles()[0]

        def bump():                                   # moyenne sur ±6° (le bruit s'efface)
            return float(np.mean(lat[42:48]) - np.mean(lat[132:138]))
        self.assertLess(abs(bump()), 0.3)
        spin(2, 1.0)                                  # écrou tourné : bosse de 1 mm à 90°
        lat = m.profiles()[0]
        self.assertGreater(bump(), 0.7)
        m.add(30.0, phi, 0.0, 0.0)                    # 30 s à l'arrêt : le profil reste
        self.assertGreater(m.coverage, 0.97)


class SideProfileTests(unittest.TestCase):
    def test_width_variation_stays_out_of_the_voile(self):
        """Jante plus large sur 20° (jonction) : chaque capteur la voit, la largeur aussi,
        mais pas le voile (g − d)/2."""
        g = WheelGeometry(n_spokes=28)
        m = RevolutionMap(g)
        wf = WidthFilter()
        for turn in range(3):
            for phi in np.arange(0, 360, 0.5):
                wider = 1.0 if 100 <= phi < 120 else 0.0          # +1 mm de large
                left, right = 20 - wider / 2, 20 - wider / 2
                wf.accept(left, right)
                m.add(phi, wf.lateral(left, right), 0.0, left, right)
        lat, _ = m.profiles()
        g_dev, d_dev, w = m.side_profiles(smooth_bins=1)
        self.assertLess(peak_to_peak(lat), 1e-6)
        self.assertAlmostEqual(peak_to_peak(w), 1.0, places=6)
        self.assertAlmostEqual(peak_to_peak(g_dev), 0.5, places=6)
        self.assertGreater(w[g.bin_index(110)], 0)                 # + = plus large


class WidthFilterTests(unittest.TestCase):
    def _feed(self, f, n, rng, width=23.0):
        for _ in range(n):
            x = rng.normal(0, 2)                          # voile quelconque
            f.accept(round(10 + x + rng.normal(0, 1.5)), round(width - 10 - x + rng.normal(0, 1.5)))

    def test_rejects_single_sensor_glitch(self):
        rng = np.random.default_rng(0)
        f = WidthFilter()
        self._feed(f, 300, rng)
        self.assertAlmostEqual(f.width, 23.0, delta=1.0)
        self.assertFalse(f.accept(10 + 15, 13))          # un capteur a sauté de 15 mm
        self.assertTrue(f.accept(14, 9))                  # voile de 4 mm : largeur inchangée

    def test_follows_a_real_width_change(self):
        rng = np.random.default_rng(1)
        f = WidthFilter()
        self._feed(f, 300, rng)
        self._feed(f, 200, rng, width=35.0)               # capteurs relancés / banc déplacé
        self.assertAlmostEqual(f.width, 35.0, delta=1.0)

    def test_equal_weights_give_plain_difference(self):
        f = WidthFilter()
        for _ in range(60):
            f.accept(10.0, 13.0)
        self.assertAlmostEqual(f.lateral(12.0, 11.0) - f.lateral(10.0, 13.0), (12 - 11) / 2 - (10 - 13) / 2)

    def test_noisier_sensor_gets_less_weight(self):
        g = WheelGeometry()
        m = RevolutionMap(g)
        rng = np.random.default_rng(2)
        for k in range(20000):
            phi = (k * 0.37) % 360
            l, r = 10 + rng.normal(0, 1.0), 13 + rng.normal(0, 2.5)
            m.add(phi, (l - r) / 2, 0.0, l, r)
        sl, sr = m.side_noise()
        self.assertAlmostEqual(sl, 1.0, delta=0.1)
        self.assertAlmostEqual(sr, 2.5, delta=0.2)
        self.assertGreater(m.left_weight(), 0.75)


class TensionTests(unittest.TestCase):
    def test_pluck_detection_on_synthetic_sound(self):
        from devoileur.audio import PluckDetector
        fs = 44100
        rng = np.random.default_rng(0)
        parts, truth = [rng.normal(0, 0.003, fs)], [312.4, 455.0, 287.3]
        # bruit d'atelier : grondement grave et raie à 120 Hz, plus forts que les pincements
        def shop(n):
            t = np.arange(n) / fs
            return (0.05 * np.sin(2 * np.pi * 120 * t) + 0.08 * np.sin(2 * np.pi * 47 * t)
                    + rng.normal(0, 0.003, n))
        parts = [parts[0] + shop(fs)]
        t = np.arange(int(0.8 * fs)) / fs
        for f0 in truth:
            weak = f0 == 287.3                    # fondamentale plus faible que l'harmonique 2
            s = sum(a * (0.15 if weak and k == 0 else 1) * np.sin(2 * np.pi * f0 * (k + 1) * t)
                    * np.exp(-t * (4 + 3 * k)) for k, a in enumerate((1, .7, .5)))
            parts += [0.03 * s + shop(t.size), shop(int(0.3 * fs))]
        x = np.concatenate(parts)
        d = PluckDetector(fs)
        out = []
        for k in range(0, x.size, 2048):
            out += d.feed(x[k:k + 2048])
        self.assertEqual(len(out), 3)
        for p, f0 in zip(out, truth):
            self.assertAlmostEqual(p.freq, f0, delta=0.5)

    def test_deviation_per_side(self):
        from devoileur.tension import TensionMap
        g = WheelGeometry(n_spokes=8)
        t = TensionMap(g)
        for i in range(8):
            t.add(i, 400.0 if g.side_of(i) < 0 else 300.0)   # côtés différents : normal
        self.assertTrue(np.allclose(t.deviation(), 0.0))

    def test_most_plausible_of_ten(self):
        from devoileur.tension import TensionMap
        t = TensionMap(WheelGeometry(n_spokes=8))
        # 6 notes vraies vers 525 Hz, 4 parasites (bip à 1762 Hz, choc, voisin)
        for f in (524.3, 1762.0, 525.2, 525.1, 1761.5, 522.0, 812.0, 525.4, 525.5, 380.0):
            t.add(0, f, 50.0)
        s = t.stats(0)
        self.assertEqual(s.n, 10)
        self.assertAlmostEqual(s.freq, 525.1, delta=0.5)
        self.assertEqual(s.agree, 6)
        self.assertTrue(s.validated)
        t.add(1, 400.0)                       # pas encore 10 notes : pas validé
        t.add(1, 401.0)
        self.assertFalse(t.stats(1).validated)

    def test_solver_evens_out_tensions(self):
        g = WheelGeometry(n_spokes=32)
        model = RimModel(g)
        rel = model.tension_rel_per_turn(1000.0)
        dev = np.zeros(32)
        dev[[4, 12]] = 0.30                    # deux rayons trop tendus
        dev[[6, 20]] = -0.30                   # deux trop mous (même côté que 4 et 12)
        for s in (-1, 1):
            m = g.spoke_sides() == s
            dev[m] -= dev[m].mean()
        flat = np.zeros(g.n_bins)
        plan = compute_plan(g, model, flat, flat, tension_dev=dev, tension_rel=rel, tol_tension=0.15)
        self.assertLess(plan.tension_spread_after, plan.tension_spread_before * 0.7)
        x = {a.spoke: a.turns for a in plan.actions}
        self.assertLess(x.get(4, 0), 0)        # trop tendu : desserrer
        self.assertGreater(x.get(6, 0), 0)     # trop mou : serrer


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

    def test_local_wobble_uses_three_spokes(self):
        """Un voile local se corrige sur les trois rayons qui l'entourent (+¼, −⅛, −⅛),
        pas sur un rayon isolé."""
        g = WheelGeometry(n_spokes=32)
        model = RimModel(g)
        a_lat, a_rad = model.matrices()
        v = np.zeros(32)
        v[[9, 10, 11]] = 0.25, -0.5, 0.25             # voile créé autour du rayon 10
        plan = compute_plan(g, model, a_lat @ v, a_rad @ v)
        x = {a.spoke: a.turns for a in plan.actions}
        self.assertGreater(x[10], 0)                   # centre : serrer…
        self.assertAlmostEqual(x[9], -x[10] / 2)       # … voisins : desserrer de moitié
        self.assertAlmostEqual(x[11], -x[10] / 2)
        self.assertEqual(sorted(x), [9, 10, 11])
        self.assertLess(plan.lat_pp_after, plan.lat_pp_before * 0.3)

    def test_wide_wobble_uses_five_spokes(self):
        """Un voile large (étalé sur cinq rayons) se reprend sur cinq rayons."""
        g = WheelGeometry(n_spokes=32)
        model = RimModel(g)
        a_lat, a_rad = model.matrices()
        v = np.zeros(32)
        v[8:13] = -0.25, 0.5, -0.5, 0.5, -0.25        # voile large autour du rayon 10
        plan = compute_plan(g, model, a_lat @ v, a_rad @ v)
        _check_groups(self, plan)
        x = {a.spoke: a.turns for a in plan.actions}
        self.assertEqual(sorted(x), [8, 9, 10, 11, 12])
        self.assertLess(plan.lat_pp_after, plan.lat_pp_before * 0.3)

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
                self.assertLessEqual(len(plan.actions), 12)
                _check_groups(self, plan)
                for a in plan.actions:
                    sim.apply(a.spoke, a.turns)
            else:
                self.fail(f"roue {seed} non dévoilée")


def _check_groups(tc, plan):
    """Groupes de 3 ou 5 rayons consécutifs, symétriques : voisins à la moitié du
    centre (3), ou ±centre puis moitié (5)."""
    by = {}
    for a in plan.actions:
        by.setdefault(a.group_center, []).append(a.turns)
    tc.assertEqual(sum(len(v) for v in by.values()), len(plan.actions))
    for t in by.values():
        tc.assertIn(len(t), (3, 5))
        tc.assertEqual(t, t[::-1])                         # symétrique
        mid = abs(t[len(t) // 2])
        tc.assertEqual(abs(t[0]), mid / 2)                 # bouts à la moitié
        if len(t) == 5:
            tc.assertEqual(abs(t[1]), mid)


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


class DiagnoseTests(unittest.TestCase):
    """Le contrôle des corrections reconnaît côtés inversés et roue en miroir."""

    def setUp(self):
        self.g = WheelGeometry(n_spokes=32)
        self.m = RimModel(self.g)
        self.t = np.zeros(32)
        self.t[[3, 4, 10, 17, 22, 29]] = [0.5, -0.25, 0.75, -0.5, 0.375, 0.25]
        rng = np.random.default_rng(1)
        self.before = (rng.normal(0, .3, 180), rng.normal(0, .3, 180))
        self.rng = rng

    def _after(self, lat_sign=1, mirror=False):
        a_lat, a_rad = self.m.matrices()
        k = np.arange(180)
        if mirror:
            k = 179 - k
        n = lambda: self.rng.normal(0, .03, 180)  # noqa: E731
        return (self.before[0] + lat_sign * (a_lat @ self.t)[k] + n(),
                self.before[1] + (a_rad @ self.t)[k] + n())

    def test_consistent(self):
        r = self.m.diagnose(self.before, self._after(), self.t)
        self.assertGreater(r["nominal"]["gain_lat"], 0.8)
        self.assertGreater(r["nominal"]["explained"], 0.8)

    def test_sides_swapped(self):
        r = self.m.diagnose(self.before, self._after(lat_sign=-1), self.t)
        self.assertLess(r["nominal"]["gain_lat"], -0.8)
        self.assertGreater(r["nominal"]["gain_rad"], 0.5)

    def test_mirror(self):
        r = self.m.diagnose(self.before, self._after(mirror=True), self.t)
        self.assertTrue(r["best"]["mirror"])
        self.assertGreater(r["best"]["explained"], r["nominal"]["explained"] + 0.08)

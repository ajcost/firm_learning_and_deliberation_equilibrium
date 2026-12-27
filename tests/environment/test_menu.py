r"""The menu as a quadrature rule: node placement, cell measures, and feasibility."""

import numpy as np
import pytest

from firm_learning_reasoning.environment import (
    CRRA,
    CapitalCobbDouglas,
    ConstantHazard,
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    GridQuadrature,
    Menu,
    MidpointQuadrature,
    PermanentProductivity,
)


def make_env(nk=60, nb=60, quadrature=None):
    p = EntrepreneurParameters(
        utility=CRRA(1.0),
        production=CapitalCobbDouglas(0.33),
        productivity=PermanentProductivity([1.0]),
        death=ConstantHazard(0.01),
    )
    k_max = 1.5 * float(EntrepreneurEnvironment(p).k_star(z=1.0))
    kg = np.linspace(1e-3, k_max, nk)
    b_cap = float(
        np.ravel(p.collateral.max_debt(kp=k_max, R=p.interest_rate, depreciation=p.depreciation))[0]
    )
    bg = np.linspace(-k_max, b_cap, nb)
    wg = np.linspace(0.5, 20.0, 12)
    return EntrepreneurEnvironment(p, wealth_grid=wg, k_grid=kg, b_grid=bg, quadrature=quadrature)


def k_bounds(env, wealth):
    lo, hi = env.action_bounds(0, z=1.0, x=float(wealth))
    return float(lo), float(hi)


def b_bounds(env, wealth, k, k_hi):
    lo, hi = env.action_bounds(1, z=1.0, x=float(wealth), prior=(float(k),))
    return float(lo), float(hi)


class TestMenuContainer:
    def test_lengths_agree(self):
        menu = make_env().menu((1.0, 6.0))
        assert len(menu) == len(menu.actions) == len(menu.measures) == len(menu.points)

    def test_points_are_the_state_broadcast_next_to_the_actions(self):
        env = make_env()
        state = (1.0, 6.0)
        menu = env.menu(state)
        assert menu.state == state
        assert np.allclose(menu.points[:, :2], np.tile(state, (len(menu), 1)))
        assert np.allclose(menu.points[:, 2:], menu.actions)

    def test_measure_is_the_total(self):
        menu = Menu(
            state=(1.0, 2.0),
            actions=np.zeros((3, 2)),
            measures=np.array([1.0, 2.0, 4.0]),
            points=np.zeros((3, 4)),
        )
        assert len(menu) == 3 and menu.measure == pytest.approx(7.0)

    def test_menu_is_frozen(self):
        menu = make_env().menu((1.0, 6.0))
        with pytest.raises(Exception):
            menu.measures = np.zeros(len(menu))


class TestMidpointLayout:
    def test_nodes_sit_at_cell_centres(self):
        env = make_env()
        wealth = 6.0
        actions, measures = MidpointQuadrature(2, 2)(env, (1.0, wealth))

        k_lo, k_hi = k_bounds(env, wealth)
        dk = (k_hi - k_lo) / 2
        want_k = [k_lo + dk / 2, k_lo + 3 * dk / 2]
        assert np.unique(actions[:, 0]) == pytest.approx(want_k)

        for k in want_k:
            b_lo, b_hi = b_bounds(env, wealth, k, k_hi)
            db = (b_hi - b_lo) / 2
            got = np.sort(actions[np.isclose(actions[:, 0], k), 1])
            assert got == pytest.approx([b_lo + db / 2, b_lo + 3 * db / 2])
            assert measures[np.isclose(actions[:, 0], k)] == pytest.approx(dk * db)

    def test_no_node_lands_on_a_boundary(self):
        env = make_env()
        actions, _ = MidpointQuadrature(5, 5)(env, (1.0, 6.0))
        cap = np.ravel(env.collateral_cap(actions[:, 0]))
        assert np.all(actions[:, 1] < cap)


class TestAdaptiveMeasures:
    def test_measure_identity_is_exact(self):
        env = make_env()
        wealth = 6.0
        nk, nb = 35, 30
        actions, measures = MidpointQuadrature(nk, nb)(env, (1.0, wealth))

        k_lo, k_hi = k_bounds(env, wealth)
        dk = (k_hi - k_lo) / nk
        want = 0.0
        for k in k_lo + dk * (np.arange(nk) + 0.5):
            b_lo, b_hi = b_bounds(env, wealth, k, k_hi)
            if b_hi > b_lo:
                want += dk * (b_hi - b_lo)
        assert float(measures.sum()) == pytest.approx(want, abs=1e-12)
        assert len(actions) == len(measures)

    def test_menu_measure_matches_the_identity(self):
        quad = MidpointQuadrature(35, 30)
        env = make_env(quadrature=quad)
        wealth = 6.0
        _, measures = quad(env, (1.0, wealth))
        assert env.menu((1.0, wealth)).measure == pytest.approx(float(measures.sum()), abs=1e-12)

    def test_measures_vary_across_slices_and_are_constant_within_one(self):
        env = make_env(quadrature=MidpointQuadrature(35, 30))
        menu = env.menu((1.0, 6.0))
        assert menu.measures.std() > 0.0
        k = menu.actions[:, 0]
        for k_val in np.unique(k)[:5]:
            rows = k == k_val
            assert np.allclose(menu.measures[rows], menu.measures[rows][0])

    def test_measure_ratio_across_slices_is_the_b_span_ratio(self):
        env = make_env()
        wealth = 6.0
        _, k_hi = k_bounds(env, wealth)
        actions, measures = MidpointQuadrature(35, 30)(env, (1.0, wealth))
        k = actions[:, 0]
        lo_k, hi_k = np.unique(k)[0], np.unique(k)[-1]

        def span(k_val):
            b_lo, b_hi = b_bounds(env, wealth, k_val, k_hi)
            return b_hi - b_lo

        got = measures[k == hi_k][0] / measures[k == lo_k][0]
        assert got == pytest.approx(span(hi_k) / span(lo_k))

    def test_infeasible_slices_are_dropped(self):
        env = make_env()
        wealth = 0.0025
        nk, nb = 35, 30
        actions, measures = MidpointQuadrature(nk, nb)(env, (1.0, wealth))
        k_lo, k_hi = k_bounds(env, wealth)
        kept = [
            k
            for k in k_lo + ((k_hi - k_lo) / nk) * (np.arange(nk) + 0.5)
            if b_bounds(env, wealth, k, k_hi)[1] > b_bounds(env, wealth, k, k_hi)[0]
        ]
        assert 0 < len(kept) < nk
        assert len(actions) == len(measures) == len(kept) * nb
        assert np.unique(actions[:, 0]) == pytest.approx(np.array(kept))

    def test_degenerate_state_still_yields_one_cell(self):
        env = make_env()
        actions, measures = MidpointQuadrature(35, 30)(env, (1.0, 1e-4))
        assert actions.shape == (1, 2) and measures == pytest.approx([1.0])


class TestFixedGridMeasures:
    def test_measures_are_equal_and_equal_to_dk_db(self):
        env = make_env(nk=40, nb=50)
        menu = env.menu((1.0, 6.0))
        dk = (env.k_grid[-1] - env.k_grid[0]) / (len(env.k_grid) - 1)
        db = (env.b_grid[-1] - env.b_grid[0]) / (len(env.b_grid) - 1)
        assert np.allclose(menu.measures, menu.measures[0])
        assert menu.measures[0] == pytest.approx(dk * db)
        assert menu.measure == pytest.approx(len(menu) * dk * db)


class TestFeasibility:
    @pytest.mark.parametrize(
        "quad",
        [GridQuadrature(), MidpointQuadrature(35, 30)],
    )
    def test_every_action_is_feasible(self, quad):
        env = make_env(quadrature=quad)
        wealth = 6.0
        menu = env.menu((1.0, wealth))
        kp, bp = menu.actions[:, 0], menu.actions[:, 1]
        assert np.all(wealth + bp - kp > env.p.consumption_floor)
        assert np.all(bp <= np.ravel(env.collateral_cap(kp)) + 1e-10)
        assert np.all(menu.measures > 0.0)

r"""The menu as a midpoint quadrature rule: where the nodes sit and what they measure.

A menu row is a CELL of the continuous (k', b') space, not a point on its edge, so `measures`
are the Lebesgue weights Delta_j that make sums over the menu approximate integrals over the
feasible set. The adaptive menu therefore cuts each span into n equal cells and puts the node
at the centre of each,

    dk    = (k_hi - k_lo) / nk          k_i  = k_lo + dk (i + 1/2)
    db(k) = (b_hi(k) - b_lo(k)) / nb    b_ij = b_lo(k_i) + db(k_i) (j + 1/2)
    Delta_ij = dk db(k_i)

with b_hi(k) = pledgeability (1 - depreciation) k / (1 + R) the collateral cap and b_lo(k) the binding
lower bound (the consumption floor k - wealth + consumption_floor, or the lending floor -3 k_hi). Summing
the measures then gives sum_i dk (b_hi(k_i) - b_lo(k_i)) EXACTLY — the half-cell that edge
nodes leave hanging off each end is gone, which is the point of the midpoint rule.

The fixed product grid keeps its own nodes; each simply carries the mesh's constant dk*db.
"""

import numpy as np
import pytest

from firm_learning_reasoning.environment.elements import (
    CRRA,
    CapitalCobbDouglas,
    ConstantHazard,
    PermanentProductivity,
)
from firm_learning_reasoning.environment.entrepreneur import (
    EntrepreneurEnvironment,
    EntrepreneurParameters,
)
from firm_learning_reasoning.environment.menu import Menu


def make_env(nk=60, nb=60):
    p = EntrepreneurParameters(
        n_capital=nk,
        n_debt=nb,
        n_wealth=12,
        wealth_min=0.5,
        wealth_max=20.0,
        utility=CRRA(1.0),
        production=CapitalCobbDouglas(0.33),
        productivity=PermanentProductivity([1.0]),
        death=ConstantHazard(0.01),
    )
    return EntrepreneurEnvironment(p)


def k_bounds(env, wealth):
    """The k' span the adaptive menu spreads its cells over, exactly as the method builds it."""
    k_hi = min((wealth - env.p.consumption_floor) / env.downpayment * 0.999, env.k_grid[-1])
    return 0.01, max(k_hi, 0.02)


def b_bounds(env, wealth, k, k_hi):
    """The b' span inside one k'-slice: consumption / lending floor up to the collateral cap."""
    b_hi = float(np.ravel(env.collateral_cap(kp=k))[0])
    b_lo = max(k - wealth + env.p.consumption_floor + 1e-9, -3.0 * k_hi)
    return b_lo, b_hi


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
        with pytest.raises(Exception):  # noqa: B017 - dataclasses raise FrozenInstanceError
            menu.measures = np.zeros(len(menu))


class TestMidpointLayout:
    def test_nodes_sit_at_cell_centres(self):
        """nk = nb = 2: the k' nodes are k_lo + dk/2 and k_lo + 3dk/2, and inside each slice
        the b' nodes are b_lo + db/2 and b_lo + 3db/2."""
        env = make_env()
        wealth = 6.0
        actions, measures = env.candidate_actions_adaptive(z=1.0, wealth=wealth, nk=2, nb=2)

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
        """Midpoints are strictly interior, so no row sits exactly on the collateral cap."""
        env = make_env()
        actions, _ = env.candidate_actions_adaptive(z=1.0, wealth=6.0, nk=5, nb=5)
        cap = np.ravel(env.collateral_cap(kp=actions[:, 0]))
        assert np.all(actions[:, 1] < cap)


class TestAdaptiveMeasures:
    def test_measure_identity_is_exact(self):
        """sum_j Delta_j == sum over kept slices of dk (b_hi - b_lo), to machine precision."""
        env = make_env()
        wealth = 6.0
        nk, nb = 35, 30
        actions, measures = env.candidate_actions_adaptive(z=1.0, wealth=wealth, nk=nk, nb=nb)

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
        env = make_env()
        env.set_adaptive_menu(True)
        wealth = 6.0
        _, measures = env.candidate_actions_adaptive(z=1.0, wealth=wealth)
        assert env.menu((1.0, wealth)).measure == pytest.approx(float(measures.sum()), abs=1e-12)

    def test_measures_vary_across_slices_and_are_constant_within_one(self):
        """dk is shared; db(k') is not, because the b' span widens with k'."""
        env = make_env()
        env.set_adaptive_menu(True)
        menu = env.menu((1.0, 6.0))
        assert menu.measures.std() > 0.0  # genuinely non-uniform
        k = menu.actions[:, 0]
        for k_val in np.unique(k)[:5]:
            rows = k == k_val
            assert np.allclose(menu.measures[rows], menu.measures[rows][0])  # one db per slice

    def test_measure_ratio_across_slices_is_the_b_span_ratio(self):
        """Delta_j = dk * db(k'), so two slices' measures are in the ratio of their b' spans."""
        env = make_env()
        wealth = 6.0
        _, k_hi = k_bounds(env, wealth)
        actions, measures = env.candidate_actions_adaptive(z=1.0, wealth=wealth)
        k = actions[:, 0]
        lo_k, hi_k = np.unique(k)[0], np.unique(k)[-1]

        def span(k_val):
            b_lo, b_hi = b_bounds(env, wealth, k_val, k_hi)
            return b_hi - b_lo

        got = measures[k == hi_k][0] / measures[k == lo_k][0]
        assert got == pytest.approx(span(hi_k) / span(lo_k))

    def test_infeasible_slices_are_dropped(self):
        """When the consumption floor rises above the collateral cap the slice is absent.

        The 0.999 affordability factor normally keeps every cell feasible, so this needs the
        corner where the `max(k_hi, 0.02)` floor binds and pushes the top cells past the k'
        at which floor and cap cross."""
        env = make_env()
        wealth = 0.0025
        nk, nb = 35, 30
        actions, measures = env.candidate_actions_adaptive(z=1.0, wealth=wealth, nk=nk, nb=nb)
        k_lo, k_hi = k_bounds(env, wealth)
        kept = [
            k
            for k in k_lo + ((k_hi - k_lo) / nk) * (np.arange(nk) + 0.5)
            if b_bounds(env, wealth, k, k_hi)[1] > b_bounds(env, wealth, k, k_hi)[0]
        ]
        assert 0 < len(kept) < nk  # some slices really were dropped
        assert len(actions) == len(measures) == len(kept) * nb
        assert np.unique(actions[:, 0]) == pytest.approx(np.array(kept))

    def test_degenerate_state_still_yields_one_cell(self):
        """Too poor for any feasible (k', b'): a single fallback row of nominal measure."""
        env = make_env()
        actions, measures = env.candidate_actions_adaptive(z=1.0, wealth=1e-4)
        assert actions.shape == (1, 2) and measures == pytest.approx([1.0])


class TestFixedGridMeasures:
    def test_measures_are_equal_and_equal_to_dk_db(self):
        """One rectangle size for the whole product mesh."""
        env = make_env(nk=40, nb=50)
        menu = env.menu((1.0, 6.0))
        dk = (env.k_grid[-1] - env.k_grid[0]) / (len(env.k_grid) - 1)
        db = (env.b_grid[-1] - env.b_grid[0]) / (len(env.b_grid) - 1)
        assert np.allclose(menu.measures, menu.measures[0])
        assert menu.measures[0] == pytest.approx(dk * db)
        assert menu.measure == pytest.approx(len(menu) * dk * db)

    def test_action_query_grid_returns_features_actions_and_measures(self):
        env = make_env()
        X, actions, measures = env.action_query_grid(wealth=6.0, z=1.0)
        assert X.shape == (len(actions), 4)
        assert np.allclose(X[:, 2:4], actions)
        assert np.allclose(X[:, 0], 1.0) and np.allclose(X[:, 1], 6.0)
        assert measures.shape == (len(actions),)


class TestFeasibility:
    @pytest.mark.parametrize("adaptive", [False, True])
    def test_every_action_is_feasible(self, adaptive):
        """c > consumption_floor and b' <= cap(k') + 1e-10, on both menus."""
        env = make_env()
        env.set_adaptive_menu(adaptive)
        wealth = 6.0
        menu = env.menu((1.0, wealth))
        kp, bp = menu.actions[:, 0], menu.actions[:, 1]
        assert np.all(wealth + bp - kp > env.p.consumption_floor)
        assert np.all(bp <= np.ravel(env.collateral_cap(kp=kp)) + 1e-10)
        assert np.all(menu.measures > 0.0)

    @pytest.mark.parametrize("adaptive", [False, True])
    def test_candidate_actions_is_the_menus_actions(self, adaptive):
        env = make_env()
        env.set_adaptive_menu(adaptive)
        state = (1.0, 6.0)
        assert np.allclose(env.candidate_actions(state=state), env.menu(state).actions)

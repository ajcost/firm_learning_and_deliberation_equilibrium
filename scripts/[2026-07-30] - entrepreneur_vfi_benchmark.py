"""Rational (VFI) benchmark for the entrepreneur problem with three permanent types.

Figures:
    phase_diagrams: Transition map, policies, velocity, MPK wedge, capital-debt locus, and
        a simulated path.
    wealth_distribution_lorenz: Stationary wealth density by type and the wealth Lorenz curve.

Run: ``python "scripts/[2026-07-30] - entrepreneur_vfi_benchmark.py"``
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from firm_learning_reasoning.agents import VFIAgent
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
from visualization.entrepreneur import (
    apply_style,
    plot_phase_diagrams,
    plot_wealth_hist_lorenz,
)

SCRIPT = Path(__file__).stem
FIG_DIR = Path(__file__).parent / "figures" / SCRIPT
PRODUCT = 0.999


def fig_path(name):
    return FIG_DIR / f"{SCRIPT} - {name}.pdf"


def build_env():
    """Three permanent types, CRRA(2), with disc*(1+R) = PRODUCT."""
    p = EntrepreneurParameters(
        n_capital=400,
        n_debt=400,
        n_wealth=200,
        discount_factor=1.0,
        pledgeability=0.5,
        initial_wealth=5.0,
        utility=CRRA(2.0),
        production=CapitalCobbDouglas(0.6),
        productivity=PermanentProductivity([0.79, 1.00, 1.26], probs=[1 / 3, 1 / 3, 1 / 3]),
        death=ConstantHazard(0.05),
    )
    p.set_interest_rate_knife_edge()
    p.discount_factor = PRODUCT
    env = EntrepreneurEnvironment(p)
    env.setup_grids(calibrate=True)
    env.reset_grids(step_size=0.2, ignore_b_grid=True)
    return env


def main():
    apply_style(latex=False, base_size=10)
    env = build_env()
    print(f"disc*(1+R) = {env.p.effective_discount * (1 + env.p.interest_rate):.6f}")
    vfi = VFIAgent(env).fit()

    _, rest_points = plot_phase_diagrams(vfi, path=fig_path("phase_diagrams"))
    pop = vfi.simulate_panel(
        n_agents=5_000, T=1_000, initial_wealth=env.p.initial_wealth, z_seed=0, death_seed=1
    )
    _, gini = plot_wealth_hist_lorenz(pop, env, burn=300, path=fig_path("wealth_distribution_lorenz"))
    print(f"rest points: {rest_points}  gini: {gini:.3f}")


if __name__ == "__main__":
    main()

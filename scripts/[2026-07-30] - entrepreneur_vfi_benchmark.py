"""Rational (VFI) benchmark for the entrepreneur problem with three permanent types.

Figures:
    phase_diagrams: Transition map, policies, velocity, MPK wedge, capital-debt locus, and
        a simulated path.
    wealth_distribution_lorenz: Stationary wealth density by type and the wealth Lorenz curve.

Run: ``python "scripts/[2026-07-30] - entrepreneur_vfi_benchmark.py"``
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from firm_learning_reasoning.economic_agents import VFIAgent
from firm_learning_reasoning.driver import simulate_panel
from firm_learning_reasoning.environment import (
    CRRA,
    CapitalCobbDouglas,
    ConstantHazard,
    DiscountedCollateral,
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    PermanentProductivity,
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
        discount_factor=1.0,
        initial_wealth=5.0,
        utility=CRRA(2.0),
        production=CapitalCobbDouglas(0.6),
        collateral=DiscountedCollateral(0.5),
        productivity=PermanentProductivity([0.79, 1.00, 1.26], probs=[1 / 3, 1 / 3, 1 / 3]),
        death=ConstantHazard(0.05),
    ).with_knife_edge_interest_rate()
    p = replace(p, discount_factor=PRODUCT)
    return EntrepreneurEnvironment.calibrated(
        p, n_capital=400, n_debt=400, n_wealth=200, step_size=0.2
    )


def main():
    apply_style(latex=False, base_size=10)
    env = build_env()
    print(f"disc*(1+R) = {env.p.effective_discount * (1 + env.p.interest_rate):.6f}")
    vfi = VFIAgent(env).fit()

    _, rest_points = plot_phase_diagrams(vfi, path=fig_path("phase_diagrams"))
    pop = simulate_panel(
        env, vfi, n_agents=5_000, T=1_000, x0=env.p.initial_wealth, z_seed=0, death_seed=1
    )
    _, gini = plot_wealth_hist_lorenz(pop, env, burn=300, path=fig_path("wealth_distribution_lorenz"))
    print(f"rest points: {rest_points}  gini: {gini:.3f}")


if __name__ == "__main__":
    main()

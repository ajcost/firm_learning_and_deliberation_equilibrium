"""Experience-reasoning agents with disc*(1+R) = PRODUCT < 1, against the VFI benchmark.

Each type (low, middle, high z) gets ``N_AGENTS`` independent agents. All agents start at
``initial_wealth`` with the VFI Q of type ``PRIOR_IZ`` as the GP prior mean, buy signals from the
VFI oracle, and learn for ``T`` periods.

Figures:
    phase_diagrams_agents_vs_vfi: Transition map, k' policy, velocity, MPK wedge,
        capital-debt locus, and net-worth paths. Thin lines are agents' greedy policies after
        learning; thick lines are VFI.
    reasoning_and_policy_distribution: Signals bought and temperature per period, and the
        distribution across agents of k' at the rest point.

Run: ``python "scripts/[2026-12-06] - entrepreneur_knife_edge_reasoning.py"``
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from firm_learning_reasoning.agents import ExperienceReasoningAgent, VFIAgent
from firm_learning_reasoning.belief import GPBelief, GPBeliefParameters, RBFKernel, make_vfi_prior
from firm_learning_reasoning.driver import run_panel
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
from firm_learning_reasoning.reasoning import Planner, VFIOracle
from visualization.entrepreneur import (
    ECON,
    TYPE_COLORS,
    TYPE_LABELS,
    apply_style,
    landmarks,
    save_fig,
)

SCRIPT = Path(__file__).stem
FIG_DIR = Path(__file__).parent / "figures" / SCRIPT
PRODUCT = 0.95
N_AGENTS = 5
T = 30
PRIOR_IZ = 1
KAPPA = 0.01
H = 1.0
N_OMEGA_EVAL = 40
DARK, GRY = ECON["dark"], ECON["grey"]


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
    env.reset_grids(step_size=0.15, ignore_b_grid=True)
    return env


def make_agent(env, vfi, seed):
    gp = GPBelief(
        env.p.effective_discount,
        GPBeliefParameters(kernel=RBFKernel(5.0, [0.5, 34, 40, 120]), sigma_n=0.025),
        input_dim=4,
        prior_mean_fn=make_vfi_prior(vfi, prior_z_index=PRIOR_IZ),
    )
    return ExperienceReasoningAgent(env, gp, Planner(kappa=KAPPA, h=H), VFIOracle(vfi, env), seed=seed)


def greedy_curve(agent, z, Wg):
    """Greedy ``(k', b')`` over ``Wg``, each shape ``(len(Wg),)``."""
    kp, bp = np.array([agent.greedy((z, float(w))) for w in Wg]).T
    return kp, bp


def vfi_path(vfi, z, initial_wealth):
    om = np.empty(T)
    om[0] = initial_wealth
    for t in range(T - 1):
        om[t + 1] = vfi.omega_next((z, om[t]))
    return om


def plot_phase_diagrams(env, vfi, curves, panels, Wg):
    p = env.p
    Z, KS, WB = landmarks(env)
    mp = env.production.marginal_product
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    ax[0, 0].plot(Wg, Wg, color=DARK, ls="--", lw=0.8, label="45°")
    ax[0, 2].axhline(0, color=DARK, lw=0.6)
    ax[1, 0].axhline(0, color=DARK, lw=0.6)

    for iz, (z, color, label) in enumerate(zip(Z, TYPE_COLORS, TYPE_LABELS)):
        kp_v = np.interp(Wg, env.wealth_grid, vfi.kp_pol[iz])
        bp_v = np.interp(Wg, env.wealth_grid, vfi.bp_pol[iz])
        wn_v = np.ravel(env.next_wealth(kp=kp_v, bp=bp_v, z=z))
        series = [(kp_v, bp_v, wn_v, 2.2, 1.0, f"{label} VFI")]
        for kp, bp in curves[iz]:
            series.append((kp, bp, np.ravel(env.next_wealth(kp=kp, bp=bp, z=z)), 0.8, 0.45, None))
        for kp, bp, wn, lw, alpha, lab in series:
            ls = "-" if lab else "--"
            ax[0, 0].plot(Wg, wn, color=color, lw=lw, alpha=alpha, ls=ls, label=lab)
            ax[0, 1].plot(Wg, kp, color=color, lw=lw, alpha=alpha, ls=ls, label=lab)
            ax[0, 2].plot(Wg, wn - Wg, color=color, lw=lw, alpha=alpha, ls=ls, label=lab)
            ax[1, 0].plot(Wg, mp(z=z, k=np.maximum(kp, 1e-9)) - (p.interest_rate + p.depreciation), color=color, lw=lw, alpha=alpha, ls=ls, label=lab)
            ax[1, 1].plot(bp, kp, color=color, lw=lw, alpha=alpha, ls=ls, label=lab)
        ax[1, 2].plot(panels[iz]["wealth"], color=color, lw=0.8, alpha=0.45, ls="--")
        ax[1, 2].plot(vfi_path(vfi, z, p.initial_wealth), color=color, lw=2.2, label=f"{label} VFI")
        for a in (ax[0, 0], ax[0, 2], ax[1, 0]):
            a.axvline(WB[iz], color=color, ls=":", lw=0.8)
        ax[0, 1].axhline(KS[iz], color=color, ls=":", lw=0.6)
        ax[1, 2].axhline(WB[iz], color=color, ls=":", lw=0.8)

    titles = [
        ("Transition map ω' = Φ(ω; z)", "ω", "ω'"),
        ("Capital policy k'", "ω", "k'"),
        ("Velocity ω' − ω", "ω", "ω' − ω"),
        ("MPK wedge zf'(k') − (r + δ)", "ω", "wedge"),
        ("Capital–debt locus", "b'", "k'"),
        (f"Net-worth paths from ω0 = {p.initial_wealth:g}", "t", "ω"),
    ]
    for a, (title, xl, yl) in zip(ax.flat, titles):
        a.set(title=title, xlabel=xl, ylabel=yl)
        a.legend(fontsize=7)
    ax[1, 0].set_ylim(-0.05, 0.8)
    fig.suptitle(
        f"Reasoning agents (dashed, after T = {T}) vs VFI (solid); disc(1+R) = {PRODUCT:g}, "
        f"prior type z = {Z[PRIOR_IZ]:.2f}, κ = {KAPPA:g}, h = {H:g}"
    )
    fig.tight_layout()
    save_fig(fig, fig_path("phase_diagrams_agents_vs_vfi"))
    plt.close(fig)


def plot_reasoning_and_policy_distribution(env, vfi, agents, panels):
    Z, _, WB = landmarks(env)
    t = np.arange(T)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for iz, (color, label) in enumerate(zip(TYPE_COLORS, TYPE_LABELS)):
        ax[0].plot(t, panels[iz]["n_signals"].mean(axis=1), color=color, lw=2, label=label)
        ax[1].plot(t, panels[iz]["delta"].mean(axis=1), color=color, lw=2, label=label)
        kp_rest = [agent.greedy((Z[iz], WB[iz]))[0] for agent in agents[iz]]
        ax[2].scatter(np.full(len(kp_rest), iz), kp_rest, color=color, alpha=0.7, label=f"{label} agents")
        ax[2].hlines(np.interp(WB[iz], env.wealth_grid, vfi.kp_pol[iz]), iz - 0.3, iz + 0.3, color=color, lw=2.2)
    ax[0].set(title="Signals bought per period (mean)", xlabel="t", ylabel="signals")
    ax[1].set(title="Temperature δ per period (mean)", xlabel="t", ylabel="δ")
    ax[2].set(title="k' at ω = ω̄(z): agents (dots), VFI (bar)", xticks=range(len(Z)), xticklabels=TYPE_LABELS, ylabel="k'")
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, fig_path("reasoning_and_policy_distribution"))
    plt.close(fig)


def main():
    apply_style(latex=False, base_size=10)
    t0 = time.time()
    env = build_env()
    print(f"disc*(1+R) = {env.p.effective_discount * (1 + env.p.interest_rate):.6f}")
    vfi = VFIAgent(env).fit()
    env.set_adaptive_menu(True)
    print(f"VFI solved in {time.time() - t0:.0f}s")

    Z, _, WB = landmarks(env)
    Wg = np.linspace(1.0, 1.2 * max(WB), N_OMEGA_EVAL)
    rng = np.random.default_rng(0)
    agents, panels, curves = [], [], []
    for iz, z in enumerate(Z):
        group = [make_agent(env, vfi, seed=100 * iz + j) for j in range(N_AGENTS)]
        states = [(z, env.p.initial_wealth)] * N_AGENTS
        panels.append(run_panel(env, group, T, rng, states=states))
        curves.append([greedy_curve(a, z, Wg) for a in group])
        agents.append(group)
        print(
            f"z = {z:.2f}: mean signals/period = {panels[-1]['n_signals'].mean():.2f}, "
            f"final ω = {np.round(panels[-1]['wealth'][-1], 1)}, ω̄ = {WB[iz]:.1f} ({time.time() - t0:.0f}s)"
        )

    plot_phase_diagrams(env, vfi, curves, panels, Wg)
    plot_reasoning_and_policy_distribution(env, vfi, agents, panels)


if __name__ == "__main__":
    main()

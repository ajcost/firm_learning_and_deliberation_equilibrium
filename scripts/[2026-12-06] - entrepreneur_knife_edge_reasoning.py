"""Experience-reasoning agents with disc*(1+R) = PRODUCT < 1, against the VFI benchmark.

Each type (low, middle, high z) gets ``N_AGENTS`` independent agents. All agents start at
``initial_wealth`` with the VFI Q of type ``PRIOR_IZ`` as the GP prior mean, buy signals from the
VFI oracle, and learn for ``T`` periods.

Figures:
    phase_diagrams_agents_vs_vfi: Transition map, k' policy, velocity, MPK wedge,
        capital-debt locus, and net-worth paths. Thin lines are the greedy policies after
        learning of ``N_EXAMPLES`` randomly selected agents per type; thick lines are VFI.
    reasoning_and_policy_distribution: Signals bought and temperature per period (population
        mean), and the distribution across all agents of k' at the rest point.
    calibration_moment_distributions: Distribution of k'/ω, b'/k', the MPK wedge, and c/ω by
        type, pooled over all agent-periods after the first ``BURN_IN``; the VFI path from the
        same initial wealth, over the same periods, is the outline.

Run: ``python "scripts/[2026-12-06] - entrepreneur_knife_edge_reasoning.py"``
"""

import os

# TODO: comment potentially needed here
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from firm_learning_reasoning.agents import ExperienceReasoningAgent, VFIAgent
from firm_learning_reasoning.belief import GPBelief, GPBeliefParameters, RBFKernel, make_vfi_prior
from firm_learning_reasoning.driver import run_episode
from firm_learning_reasoning.environment import (
    CRRA,
    CapitalCobbDouglas,
    ConstantHazard,
    DiscountedCollateral,
    EntrepreneurEnvironment,
    EntrepreneurParameters,
    MidpointQuadrature,
    PermanentProductivity,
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
N_AGENTS = 200
N_EXAMPLES = 5
T = 100
BURN_IN = 50
PRIOR_IZ = 1
KAPPA = 0.01
H = 1.0
N_WEALTH_EVAL = 40
DARK, GRY = ECON["dark"], ECON["grey"]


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
        p,
        n_capital=400,
        n_debt=400,
        n_wealth=200,
        step_size=0.15,
        quadrature=MidpointQuadrature(35, 30),
    )


def make_agent(env, vfi, seed):
    gp = GPBelief(
        env.p.effective_discount,
        GPBeliefParameters(kernel=RBFKernel(5.0, [0.5, 34, 40, 120]), sigma_n=0.025),
        input_dim=env.feature_dim,
        prior_mean_fn=make_vfi_prior(vfi, prior_z_index=PRIOR_IZ),
    )
    return ExperienceReasoningAgent(env, gp, Planner(kappa=KAPPA, h=H), VFIOracle(vfi, env), seed=seed)


def greedy_curve(agent, z, Wg):
    """Greedy ``(k', b')`` over ``Wg``, each shape ``(len(Wg),)``."""
    kp, bp = np.array([agent.greedy((z, float(w))) for w in Wg]).T
    return kp, bp


def vfi_path(vfi, z, initial_wealth):
    """VFI wealth, k', and b' for ``T`` periods from ``initial_wealth``."""
    wealth, kp, bp = np.empty(T), np.empty(T), np.empty(T)
    wealth[0] = initial_wealth
    for t in range(T):
        kp[t], bp[t] = vfi.policy((z, wealth[t]))
        if t < T - 1:
            wealth[t + 1] = float(
                np.ravel(vfi.env.next_wealth(kp=kp[t], bp=bp[t], z=z))[0]
            )
    return wealth, kp, bp


def moments(env, z, wealth, kp, bp):
    """Calibration moments for each agent-period, flattened."""
    p = env.p
    wealth, kp, bp = (np.ravel(v) for v in (wealth, kp, bp))
    return {
        "k'/ω": kp / wealth,
        "b'/k'": bp / kp,
        "MPK wedge zf'(k') − (r + δ)": env.production.marginal_product(z=z, k=kp)
        - (p.interest_rate + p.depreciation),
        "c/ω": (wealth + bp - kp) / wealth,
    }


def plot_phase_diagrams(env, vfi, curves, panels, examples, Wg):
    p = env.p
    Z, KS, WB = landmarks(env)
    mp = env.production.marginal_product
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    ax[0, 0].plot(Wg, Wg, color=DARK, ls="--", lw=0.8, label="45°")
    ax[0, 2].axhline(0, color=DARK, lw=0.6)
    ax[1, 0].axhline(0, color=DARK, lw=0.6)

    for iz, (z, color, label) in enumerate(zip(Z, TYPE_COLORS, TYPE_LABELS)):
        kp_v = np.interp(Wg, env.wealth_grid, vfi.pol[iz, :, 0])
        bp_v = np.interp(Wg, env.wealth_grid, vfi.pol[iz, :, 1])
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
        ax[1, 2].plot(panels[iz]["wealth"][:, examples[iz]], color=color, lw=0.8, alpha=0.45, ls="--")
        ax[1, 2].plot(vfi_path(vfi, z, p.initial_wealth)[0], color=color, lw=2.2, label=f"{label} VFI")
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
        f"{N_EXAMPLES} random of {N_AGENTS} reasoning agents per type (dashed, after T = {T}) vs VFI "
        f"(solid); disc(1+R) = {PRODUCT:g}, "
        f"prior type z = {Z[PRIOR_IZ]:.2f}, κ = {KAPPA:g}, h = {H:g}"
    )
    fig.tight_layout()
    save_fig(fig, fig_path("phase_diagrams_agents_vs_vfi"))
    plt.close(fig)


def plot_reasoning_and_policy_distribution(env, vfi, kp_rests, panels):
    Z, _, WB = landmarks(env)
    t = np.arange(T)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for iz, (color, label) in enumerate(zip(TYPE_COLORS, TYPE_LABELS)):
        ax[0].plot(t, panels[iz]["n_signals"].mean(axis=1), color=color, lw=2, label=label)
        ax[1].plot(t, panels[iz]["delta"].mean(axis=1), color=color, lw=2, label=label)
        kp_rest = kp_rests[iz]
        jitter = np.random.default_rng(iz).uniform(-0.25, 0.25, len(kp_rest))
        ax[2].scatter(iz + jitter, kp_rest, color=color, alpha=0.4, s=12, label=f"{label} agents")
        ax[2].hlines(np.interp(WB[iz], env.wealth_grid, vfi.pol[iz, :, 0]), iz - 0.3, iz + 0.3, color=color, lw=2.2)
    ax[0].set(title="Signals bought per period (mean)", xlabel="t", ylabel="signals")
    ax[1].set(title="Temperature δ per period (mean)", xlabel="t", ylabel="δ")
    ax[2].set(title="k' at ω = ω̄(z): agents (dots), VFI (bar)", xticks=range(len(Z)), xticklabels=TYPE_LABELS, ylabel="k'")
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout()
    save_fig(fig, fig_path("reasoning_and_policy_distribution"))
    plt.close(fig)


def plot_moment_distributions(env, vfi, panels):
    Z, _, _ = landmarks(env)
    agent_m = [
        moments(env, z, *(pn[k][BURN_IN:] for k in ("wealth", "kp", "bp"))) for z, pn in zip(Z, panels)
    ]
    vfi_m = [
        moments(env, z, *(v[BURN_IN:] for v in vfi_path(vfi, z, env.p.initial_wealth))) for z in Z
    ]
    names = list(agent_m[0])
    fig, ax = plt.subplots(len(Z), len(names), figsize=(16, 3.2 * len(Z)), squeeze=False)
    for j, name in enumerate(names):
        pooled = np.concatenate([m[name] for m in agent_m + vfi_m])
        bins = np.linspace(*np.percentile(pooled, [1, 99]), 30)
        for iz, (color, label) in enumerate(zip(TYPE_COLORS, TYPE_LABELS)):
            a = ax[iz, j]
            x, xv = agent_m[iz][name], vfi_m[iz][name]
            a.hist(np.clip(x, bins[0], bins[-1]), bins=bins, density=True, color=color, alpha=0.35, label="agents")
            a.hist(np.clip(xv, bins[0], bins[-1]), bins=bins, density=True, histtype="step", color=DARK, lw=1.4, label="VFI path")
            a.axvline(np.median(x), color=color, lw=1.8, label=f"agents median {np.median(x):.2f}")
            a.axvline(np.median(xv), color=DARK, lw=1.2, ls="--", label=f"VFI median {np.median(xv):.2f}")
            a.set(title=f"{name}, {label} z = {Z[iz]:.2f}", xlabel=name, ylabel="density")
            a.legend(fontsize=6)
    fig.suptitle(
        f"Calibration moments, {N_AGENTS} agents × periods {BURN_IN}–{T - 1} per type (first "
        f"{BURN_IN} dropped as burn-in; tails clipped at 1st/99th percentile); disc(1+R) = {PRODUCT:g}"
    )
    fig.tight_layout()
    save_fig(fig, fig_path("calibration_moment_distributions"))
    plt.close(fig)


_WORKER = {}


def init_worker(env, vfi):
    _WORKER["env"], _WORKER["vfi"] = env, vfi


def simulate_agent(iz, j, Wg):
    """Train agent ``j`` of type ``iz`` for ``T`` periods.

    Returns:
        tuple: ``iz``, ``j``, the episode path, k' at the rest point, and the greedy curve
        over ``Wg`` (``None`` if ``Wg`` is ``None``).
    """
    env, vfi = _WORKER["env"], _WORKER["vfi"]
    z = float(env.z_grid[iz])
    agent = make_agent(env, vfi, seed=1000 * iz + j)
    rng = np.random.default_rng(1000 * iz + j)
    path = run_episode(env, agent, T, rng, state=(z, env.p.initial_wealth))
    kp_rest = agent.greedy((z, landmarks(env)[2][iz]))[0]
    return iz, j, path, kp_rest, None if Wg is None else greedy_curve(agent, z, Wg)


def main():
    apply_style(latex=False, base_size=10)
    t0 = time.time()
    env = build_env()
    print(f"disc*(1+R) = {env.p.effective_discount * (1 + env.p.interest_rate):.6f}")
    vfi = VFIAgent(env).fit()
    print(f"VFI solved in {time.time() - t0:.0f}s")

    Z, _, WB = landmarks(env)
    Wg = np.linspace(1.0, 1.2 * max(WB), N_WEALTH_EVAL)
    rng_examples = np.random.default_rng(1)
    examples = [np.sort(rng_examples.choice(N_AGENTS, N_EXAMPLES, replace=False)) for _ in Z]
    # TODO: comment potentially needed here
    vfi._cache = None
    results = [[None] * N_AGENTS for _ in Z]
    with ProcessPoolExecutor(os.cpu_count(), initializer=init_worker, initargs=(env, vfi)) as pool:
        jobs = [
            pool.submit(simulate_agent, iz, j, Wg if j in examples[iz] else None)
            for iz in range(len(Z))
            for j in range(N_AGENTS)
        ]
        for n, job in enumerate(as_completed(jobs), 1):
            iz, j, *rest = job.result()
            results[iz][j] = rest
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} agents done ({time.time() - t0:.0f}s)")

    panels = [
        {
            "z": np.column_stack([r[0]["states"][:, 0] for r in res]),
            "wealth": np.column_stack([r[0]["states"][:, 1] for r in res]),
            "kp": np.column_stack([r[0]["actions"][:, 0] for r in res]),
            "bp": np.column_stack([r[0]["actions"][:, 1] for r in res]),
            **{k: np.column_stack([r[0][k] for r in res]) for k in ("reward", "delta", "n_signals")},
        }
        for res in results
    ]
    kp_rests = [np.array([r[1] for r in res]) for res in results]
    curves = [[res[j][2] for j in examples[iz]] for iz, res in enumerate(results)]
    for iz, panel in enumerate(panels):
        print(
            f"z = {Z[iz]:.2f}: mean signals/period = {panel['n_signals'].mean():.2f}, "
            f"final ω p10/p50/p90 = {np.round(np.percentile(panel['wealth'][-1], [10, 50, 90]), 1)}, "
            f"ω̄ = {WB[iz]:.1f}"
        )

    plot_phase_diagrams(env, vfi, curves, panels, examples, Wg)
    plot_reasoning_and_policy_distribution(env, vfi, kp_rests, panels)
    plot_moment_distributions(env, vfi, panels)


if __name__ == "__main__":
    main()

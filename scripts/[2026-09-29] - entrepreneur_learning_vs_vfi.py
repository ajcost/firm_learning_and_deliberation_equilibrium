"""Does the experience-only GP agent learn the rational (VFI) entrepreneur policy?

Figures:
    learned_vs_vfi_z1.00: Phase-diagram comparison at z = 1 of the VFI policy and the
        trained agent's greedy and expected policies.
    belief_anatomy_matched_z1.00: Belief V(wealth) and choice distribution P(k') every 5
        periods; prior and living type are both z = 1.00.
    belief_anatomy_biased_live1.26_prior1.00: Same, for an agent with a z = 1.00 prior that
        lives as a z = 1.26 type.

Run: ``python "scripts/[2026-09-29] - entrepreneur_learning_vs_vfi.py"``
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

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
from firm_learning_reasoning.reasoning import Planner
from visualization.entrepreneur import ECON, apply_style, landmarks, save_fig

SCRIPT = Path(__file__).stem
FIG_DIR = Path(__file__).parent / "figures" / SCRIPT
PRODUCT = 0.999
KAPPA = 1.0
H = 0.01
B, O, G, R, GRY, DARK = (ECON[k] for k in ("blue", "purple", "green", "red", "grey", "dark"))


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
        step_size=0.2,
        quadrature=MidpointQuadrature(35, 30),
    )


def make_agent(env, vfi, prior_iz, *, seed=7):
    """Experience-only agent whose GP prior mean is the VFI Q of type ``prior_iz``."""
    gp = GPBelief(
        env.p.effective_discount,
        GPBeliefParameters(kernel=RBFKernel(5.0, [0.5, 34, 40, 120]), sigma_n=0.025),
        input_dim=env.feature_dim,
        prior_mean_fn=make_vfi_prior(vfi, prior_z_index=prior_iz),
    )
    return ExperienceReasoningAgent(env, gp, Planner(kappa=KAPPA, h=H), oracle=None, seed=seed)


def train_agent(env, agent, z_live, *, n_episodes=30, T=20, wealth_span=(2.0, 38.0), seed=0):
    """Run ``n_episodes`` episodes of ``T`` periods from random initial net worth."""
    rng = np.random.default_rng(seed)
    for _ in range(n_episodes):
        run_episode(env, agent, T, rng, state=(float(z_live), float(rng.uniform(*wealth_span))))
    return agent


def belief_curves(env, agent, z, Wg):
    """Greedy policy, belief V = max_a Q, and the belief std at the greedy action, over ``Wg``."""
    kp, bp, V, sd = (np.empty(len(Wg)) for _ in range(4))
    for i, w in enumerate(Wg):
        menu = env.menu((z, float(w)))
        mu, s = agent.belief.predict(menu.points, return_std=True)
        j = int(np.argmax(mu))
        kp[i], bp[i] = menu.actions[j]
        V[i], sd[i] = mu[j], s[j]
    return kp, bp, V, sd


def plot_learned_vs_vfi(env, vfi, agent, z):
    p = env.p
    iz = int(np.argmin(np.abs(env.z_grid - z)))
    _, KS, WB = landmarks(env)
    ks, wb = KS[iz], WB[iz]
    Wg = np.linspace(2.0, min(env.wealth_grid[-1], 1.35 * wb), 220)
    kp_g, bp_g, _, sd_g = belief_curves(env, agent, z, Wg)
    kp_e = np.array([agent.expected((z, float(w)))[0] for w in Wg])
    kp_v = np.interp(Wg, env.wealth_grid, vfi.pol[iz, :, 0])
    bp_v = np.interp(Wg, env.wealth_grid, vfi.pol[iz, :, 1])
    wn_g = env.next_wealth(kp=kp_g, bp=bp_g, z=z)
    wn_v = env.next_wealth(kp=kp_v, bp=bp_v, z=z)
    mp = env.production.marginal_product

    fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.6))
    a = ax[0, 0]
    a.plot(Wg, Wg, ls="--", lw=0.8, color=DARK, label="45°")
    a.plot(Wg, wn_v, color=DARK, lw=2, label="VFI ω'")
    a.plot(Wg, wn_g, color=B, lw=2, ls="--", label="learned ω'")
    a.set_title("Transition map ω' = Φ(ω)")
    a.set_ylabel("ω'")

    a = ax[0, 1]
    a.plot(Wg, kp_v, color=DARK, lw=2, label="VFI k'")
    a.plot(Wg, kp_g, color=B, lw=2, ls="--", label="learned k' (greedy)")
    a.plot(Wg, kp_e, color=B, lw=1.1, ls=":", label="learned k' (expected)")
    a.plot(Wg, bp_v, color=DARK, lw=1.4, alpha=0.6, label="VFI b'")
    a.plot(Wg, bp_g, color=O, lw=2, ls="--", label="learned b'")
    a.axhline(ks, color=GRY, ls=":", lw=0.7)
    a.set_title("Capital and debt policy")
    a.set_ylabel("k', b'")

    a = ax[0, 2]
    a.plot(Wg, wn_v - Wg, color=DARK, lw=2, label="VFI")
    a.plot(Wg, wn_g - Wg, color=B, lw=2, ls="--", label="learned")
    a.axhline(0, color=DARK, lw=0.6)
    a.set_title("Velocity ω' − ω")
    a.set_ylabel("ω' − ω")

    a = ax[1, 0]
    a.plot(Wg, mp(z=z, k=np.maximum(kp_v, 1e-9)) - (p.interest_rate + p.depreciation), color=DARK, lw=2, label="VFI")
    a.plot(Wg, mp(z=z, k=np.maximum(kp_g, 1e-9)) - (p.interest_rate + p.depreciation), color=B, lw=2, ls="--", label="learned")
    a.axhline(0, color=DARK, lw=0.6)
    a.set_title("MPK wedge zf'(k') − (r + δ)")
    a.set_ylabel("wedge")

    a = ax[1, 1]
    a.plot(bp_v, kp_v, color=DARK, lw=2, label="VFI")
    a.plot(bp_g, kp_g, color=B, lw=2, ls="--", label="learned")
    a.axhline(ks, color=GRY, ls=":", lw=0.7)
    a.axvline(0, color=DARK, lw=0.6)
    a.set_title("Capital–debt locus")
    a.set_xlabel("b'")
    a.set_ylabel("k'")

    a = ax[1, 2]
    a.plot(Wg, kp_g - kp_v, color=B, lw=2, label="greedy − VFI (k')")
    a.axhline(0, color=DARK, lw=0.6)
    a2 = a.twinx()
    a2.fill_between(Wg, sd_g, color=GRY, alpha=0.25)
    a2.set_ylabel("belief std at greedy", color=GRY)
    a.set_title("Policy error (shade = belief std)")
    a.set_ylabel("Δk'")

    for a in ax.flat:
        if a is not ax[1, 1]:
            a.axvline(wb, color=GRY, ls=":", lw=0.8)
            a.set_xlabel("ω")
        a.legend(fontsize=7)

    mae = float(np.mean(np.abs(kp_g - kp_v)))
    fig.suptitle(f"Learned vs VFI policy, z = {z:.2f}, n = {len(agent.belief.r)} obs, mean|Δk'| = {mae:.3f}")
    fig.tight_layout()
    save_fig(fig, fig_path(f"learned_vs_vfi_z{z:.2f}"))
    plt.close(fig)
    return mae


def plot_belief_anatomy(env, vfi, prior_iz, z_live, *, name, n_steps=50, snap_every=5, seed=7):
    _, _, WB = landmarks(env)
    iz_live = int(np.argmin(np.abs(env.z_grid - z_live)))
    agent = make_agent(env, vfi, prior_iz, seed=seed)
    biased = iz_live != prior_iz
    Wg = np.linspace(2.0, min(env.wealth_grid[-1], 1.15 * max(WB[iz_live], WB[prior_iz])), 60)
    V_true = np.interp(Wg, env.wealth_grid, vfi.V[iz_live])
    V_prior = np.interp(Wg, env.wealth_grid, vfi.V[prior_iz])

    snaps = list(range(0, n_steps, snap_every))
    outer = gridspec.GridSpec(int(np.ceil(len(snaps) / 2)), 2, wspace=0.18, hspace=0.55)
    fig = plt.figure(figsize=(13, 3.1 * outer.nrows))
    rng = np.random.default_rng(0)
    state = env.initial_state(z0=z_live)

    for step in range(n_steps):
        menu, decision = agent.act(state)
        A, probs = menu.actions, decision.probs
        action = A[rng.choice(len(A), p=probs)]
        if step in snaps:
            mu = agent.belief.predict(menu.points)
            a_star = vfi.policy(state)
            _, _, Vm, Vs = belief_curves(env, agent, z_live, Wg)
            blk = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[snaps.index(step)], wspace=0.25)

            a1 = fig.add_subplot(blk[0])
            a1.plot(Wg, Vm, color=B, lw=1.6)
            a1.fill_between(Wg, Vm - 2 * Vs, Vm + 2 * Vs, color=B, alpha=0.2)
            a1.plot(Wg, V_true, "k--", lw=1.0)
            if biased:
                a1.plot(Wg, V_prior, color=GRY, ls=":", lw=1.0)
            a1.plot(state[1], float(np.interp(state[1], Wg, Vm)), "o", color=R, ms=7, zorder=5)
            a1.axvline(WB[iz_live], color=GRY, ls=":", lw=0.7)
            a1.set_title(f"t={step}: ω={state[1]:.1f} (n={len(agent.belief.r)})", fontsize=8)
            a1.set_xlabel("ω", fontsize=7)
            a1.set_ylabel("V", fontsize=7)
            a1.tick_params(labelsize=6)

            a2 = fig.add_subplot(blk[1])
            if 1.0 / np.sum(probs**2) > 3 and np.unique(A[:, 0]).size > 1:
                kde = gaussian_kde(A[:, 0], weights=probs)
                kr = np.linspace(A[:, 0].min(), A[:, 0].max(), 200)
                a2.plot(kr, kde(kr), color=B, lw=1.6)
                a2.fill_between(kr, kde(kr), color=B, alpha=0.2)
            else:
                kk = np.unique(A[:, 0])
                pk = np.array([probs[np.isclose(A[:, 0], k_)].sum() for k_ in kk])
                a2.bar(kk, pk, width=0.9 * np.diff(kk).mean() if len(kk) > 1 else 0.5, color=B, alpha=0.7)
            a2.axvline(action[0], color=R, lw=2)
            a2.axvline(A[int(np.argmax(mu)), 0], color="k", lw=1.2, ls="--")
            a2.axvline(a_star[0], color=G, lw=1.5, ls="-.")
            a2.set_title(f"a=({action[0]:.1f},{action[1]:.1f})  a*=({a_star[0]:.1f},{a_star[1]:.1f})", fontsize=8)
            a2.set_xlabel("k'", fontsize=7)
            a2.set_ylabel("P(k')", fontsize=7)
            a_fil = A[:, 0][probs > 1e-3]
            if a_fil.size > 1:
                a2.set_xlim(a_fil.min() - 0.25, a_fil.max() + 0.25)
            a2.tick_params(labelsize=6)
        reward = env.reward(state=state, action=action)
        state_next = env.step(state=state, action=action, rng=rng)
        agent.observe(state, action, reward, state_next)
        state = state_next

    handles = [
        Line2D([0], [0], color=B, lw=2, label="belief V(ω) / P(k')"),
        Line2D([0], [0], color="k", ls="--", lw=1.2, label=f"VFI V (z={z_live:.2f}) / greedy k'"),
        Line2D([0], [0], color=R, lw=2, label="agent ω / sampled k'"),
        Line2D([0], [0], color=G, ls="-.", lw=1.5, label="VFI k'"),
    ]
    if biased:
        handles.insert(2, Line2D([0], [0], color=GRY, ls=":", lw=1.2, label=f"prior V (z={float(env.z_grid[prior_iz]):.2f})"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8, bbox_to_anchor=(0.5, 1.0))
    tag = f"prior z={float(env.z_grid[prior_iz]):.2f}, living z={z_live:.2f}"
    fig.suptitle(f"Belief V and choice distribution every {snap_every} periods: {tag}", y=1.03)
    save_fig(fig, fig_path(name))
    plt.close(fig)


def main():
    apply_style(latex=False, base_size=10)
    env = build_env()
    vfi = VFIAgent(env).fit()

    agent = train_agent(env, make_agent(env, vfi, prior_iz=1), z_live=1.0)
    mae = plot_learned_vs_vfi(env, vfi, agent, z=1.0)
    print(f"learned mean|Δk'| vs VFI = {mae:.4f} (n = {len(agent.belief.r)} obs)")

    plot_belief_anatomy(env, vfi, prior_iz=1, z_live=1.0, name="belief_anatomy_matched_z1.00")
    plot_belief_anatomy(env, vfi, prior_iz=1, z_live=1.26, name="belief_anatomy_biased_live1.26_prior1.00")


if __name__ == "__main__":
    main()

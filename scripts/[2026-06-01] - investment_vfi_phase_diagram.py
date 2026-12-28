"""Rational (VFI) firm investment policy: k' against k and Tobin's q against k.

Figures:
    phase_diagram: (a) k' against k for low, middle, and high z; (b) Tobin's q against k.

Run: ``python "scripts/[2026-06-01] - investment_vfi_phase_diagram.py"``
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import UnivariateSpline

from firm_learning_reasoning.economic_agents import VFIAgent
from firm_learning_reasoning.environment.elements import MarkovAR1, QuadraticAdjustmentCosts
from firm_learning_reasoning.environment.investment import InvestmentEnvironment, InvestmentParameters
from visualization.entrepreneur import apply_style, save_fig

SCRIPT = Path(__file__).stem
FIG_DIR = Path(__file__).parent / "figures" / SCRIPT
HALF_WINDOW = 6.0


def fig_path(name):
    return FIG_DIR / f"{SCRIPT} - {name}.pdf"


def smooth(x, y, s_factor=0.001):
    """Cubic smoothing spline of ``y`` on ``x``."""
    return UnivariateSpline(x, y, k=3, s=s_factor * len(x) * np.var(y))(x)


def crossings(x, y):
    """Linear-interpolated zeros of ``y`` on ``x``."""
    idx = np.where(np.diff(np.sign(y)))[0]
    return x[idx] - y[idx] * (x[idx + 1] - x[idx]) / (y[idx + 1] - y[idx])


def main():
    apply_style(latex=False, base_size=10)
    p = InvestmentParameters(
        depreciation=0.04,
        interest_rate=0.01,
        discount_factor=0.97,
        adjustment_costs=QuadraticAdjustmentCosts(2.0),
        productivity=MarkovAR1(rho=0.9, sigma_eps=0.05, n_z=5),
    )
    env = InvestmentEnvironment(p, k_grid=np.linspace(0.01, 30.0, 200), seed=42)
    vfi = VFIAgent(env).fit()
    kg = env.k_grid
    nz = len(env.z_grid)
    rows = [(0, "Low z", "#B33030"), (nz // 2, "Middle z", "k"), (nz - 1, "High z", "#1A7A56")]

    kp_mid = smooth(kg, (1.0 - p.depreciation) * kg + vfi.pol[nz // 2, :, 0])
    k_ss = float(crossings(kg, kp_mid - kg)[-1])
    lo, hi = k_ss - HALF_WINDOW, k_ss + HALF_WINDOW

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    ax1.plot(kg, kg, color="0.45", ls="--", lw=0.8, label="45° line")
    for iz, label, color in rows:
        kp_z = (1.0 - p.depreciation) * kg + vfi.pol[iz, :, 0]
        ax1.plot(kg, smooth(kg, kp_z), color=color, lw=1.6, label=f"{label} (z={env.z_grid[iz]:.2f})")
    ax1.scatter([k_ss], [k_ss], color="k", s=50, zorder=7, label=f"steady state (k*={k_ss:.2f})")
    ax1.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="$k_t$", ylabel="$k_{t+1}$", title="(a) Policy: $k_{t+1}$ against $k_t$")
    ax1.legend(loc="upper left")

    ax2.axhline(1.0, color="0.3", ls="--", lw=0.8, label="q = 1")
    for iz, label, color in rows:
        q = smooth(kg, p.effective_discount * np.gradient(vfi.V[iz], kg), s_factor=0.01)
        ax2.plot(kg, q, color=color, lw=1.6, label=label)
        kc = crossings(kg, q - 1.0)
        kc = kc[(kc >= lo) & (kc <= hi)]
        ax2.scatter(kc, np.ones_like(kc), color=color, s=35, zorder=6, edgecolors="k", linewidths=0.4)
    ax2.set(xlim=(lo, hi), ylim=(0.5, 1.6), xlabel="$k_t$", ylabel="$q_t$", title="(b) Tobin's q against k")
    ax2.legend(loc="upper right")

    fig.tight_layout(w_pad=2.5)
    save_fig(fig, fig_path("phase_diagram"))
    print(f"steady state k* = {k_ss:.4f}")


if __name__ == "__main__":
    main()

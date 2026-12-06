from __future__ import annotations

import warnings

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq

from .base import Agent


class VFIAgent(Agent):
    r"""Value function iteration on any :class:`~firm_learning_reasoning.environment.base.Environment`.

    Solves

    .. math::
        V(z, x) = \max_{(k', b')} \; r(z, x, k', b') + \beta\, \mathbb{E}\big[V(z', x') \mid z\big]

    on ``env.z_grid`` :math:`\times` ``env.x_grid``, with :math:`V` linearly interpolated in
    :math:`x`. :meth:`fit` runs two stages:

    1. Discrete. Choose from the finite set ``env.vfi_actions(x)``: :meth:`_greedy_sweep`, then
       :meth:`_howard_sweeps`, until :math:`V` stops moving.
    2. Continuous. Move each action off the grid with :meth:`_refine_policy`, re-value it with
       :meth:`_evaluate_policy`, and repeat until the policy stops moving.
    """

    def __init__(self, env, name: str = "VFI"):
        super().__init__(env, name=name)
        nz, nx = env.actual_nz, len(env.x_grid)
        self.V = np.array(env.initial_value(), dtype=float)
        self.kp_pol = np.zeros((nz, nx))
        self.bp_pol = np.zeros((nz, nx))
        self._cache = None
        self._v_interp = None
        self._v_interp_for = None

    def fit(self, *, tol=1e-6, max_iter=1000, n_eval=40, n_howard=20, pol_tol=1e-5):
        r"""Solve for ``V``, ``kp_pol`` and ``bp_pol``.

        Args:
            tol (float): Sup-norm change in ``V`` that counts as converged.
            max_iter (int): Cap on discrete greedy sweeps.
            n_eval (int): Cap on Howard sweeps after each greedy sweep.
            n_howard (int): Cap on continuous refine-and-evaluate rounds. ``0`` keeps the
                discrete policy.
            pol_tol (float): Sup-norm change in the policy that ends the continuous stage.

        Returns:
            VFIAgent: ``self``.
        """
        if self._cache is None:
            self._build_cache()
        for _ in range(max_iter):
            gap, flow_star, xn_star = self._greedy_sweep()
            if gap < tol:
                break
            self._howard_sweeps(flow_star, xn_star, n_eval=n_eval, tol=tol)

        # continuous policy iteration: refine (k',b') off-grid, re-value, repeat until the
        # policy stops moving. Smooths V' (hence the b'/velocity sawtooth) and leaves V
        # consistent with the policy the agent actually plays.
        prev = None
        for _ in range(n_howard):
            self._refine_policy()
            self._evaluate_policy(tol=tol)
            cur = np.concatenate([self.kp_pol.ravel(), self.bp_pol.ravel()])
            if prev is not None and np.max(np.abs(cur - prev)) < pol_tol:
                break
            prev = cur
        self._check_grid()
        return self

    def _build_cache(self):
        r"""Pre-compute everything in the Bellman equation that does not depend on ``V``.

        The Bellman right-hand side at a node :math:`(z, x)` and an action :math:`a` is

        .. math::
            r(z, x, a) + \beta\, \mathbb{E}V(x'(z, x, a)).

        Only the last factor :math:`\mathbb{E}V` changes from sweep to sweep. The flow
        :math:`r` and the landing point :math:`x'` are fixed by the model. So compute them one
        time, for each node and each candidate action:

        1. Ask the environment for the candidate actions at ``x``: ``env.vfi_actions(x)``.
        2. For each ``z``, compute the flow ``env.flow`` and the landing point ``env.next_x``.
        3. Store ``(k', b', flow, x')`` under the key ``(iz, ix)``.

        Example:
            Investment with 100 capital nodes and one ``z``: 100 entries, each with the
            100 values of :math:`k'` on ``k_grid``. A greedy sweep then needs only one
            ``np.interp`` call for each node.
        """
        env = self.env
        self._cache = {}
        for ix, x in enumerate(env.x_grid):
            actions = env.vfi_actions(x)
            for iz, z in enumerate(env.z_grid):
                flow = np.asarray(env.flow(z=float(z), x=x, actions=actions), dtype=np.float64)
                xn = np.asarray(env.next_x(z=float(z), x=x, actions=actions), dtype=np.float64)
                self._cache[(iz, ix)] = (actions[:, 0], actions[:, 1], flow, xn)

    def _greedy_sweep(self):
        r"""One Bellman update: take the best cached action at every node.

        1. Average next period's value over shocks: :math:`\mathbb{E}V = P\,V`. Row ``iz``
           is the expected value for a firm that is at ``z_grid[iz]`` today.
        2. At each node, score every cached action:
           :math:`\text{flow} + \beta\, \mathbb{E}V(x')`. :math:`\mathbb{E}V(x')` comes from
           ``np.interp``, which is flat outside the grid.
        3. Keep the best action. A penalty of :math:`10^{-8} k'` breaks ties toward the
           smaller :math:`k'`.
        4. Store the new ``V`` and the policy.

        Returns:
            tuple: ``(gap, flow_star, xn_star)``. ``gap`` is the sup-norm change in ``V``.
            ``flow_star`` and ``xn_star`` are the flow and the landing point of the chosen
            action at each node, for :meth:`_howard_sweeps`.

        Example:
            Two cached actions with flows ``[1.0, 0.5]`` and continuation values
            ``[2.0, 3.0]``. With :math:`\beta = 0.9` the scores are ``[2.8, 3.2]``, so the
            second action wins and ``V`` at that node becomes 3.2.
        """
        env = self.env
        disc = env.p.effective_discount
        xg = env.x_grid
        nz, nx = env.actual_nz, len(xg)
        flow_star = np.empty((nz, nx))
        xn_star = np.empty((nz, nx))
        EV = env.P @ self.V
        Vn = np.empty_like(self.V)
        for iz in range(nz):
            evz = EV[iz]
            for ix in range(nx):
                kp, bp, flow, xn = self._cache[(iz, ix)]
                vals = flow + disc * np.interp(xn, xg, evz)  # flat clamp: contraction-safe
                j = int(np.argmax(vals - 1e-8 * kp))  # tie-break: never over-invest
                Vn[iz, ix] = vals[j]
                self.kp_pol[iz, ix] = kp[j]
                self.bp_pol[iz, ix] = bp[j]
                flow_star[iz, ix] = flow[j]
                xn_star[iz, ix] = xn[j]
        gap = np.max(np.abs(Vn - self.V))
        self.V = Vn
        return gap, flow_star, xn_star

    def _howard_sweeps(self, flow_star, xn_star, *, n_eval, tol):
        r"""Re-value the greedy policy several times before the next greedy sweep.

        A greedy sweep is expensive: it scores every cached action. But after a few sweeps
        the chosen action stops changing, and only ``V`` is still moving. Howard's
        improvement uses this:

        1. Keep the chosen action at each node fixed, so its flow and :math:`x'` are fixed.
        2. Apply :math:`V \leftarrow \text{flow} + \beta\, (P V)(x')`. This needs only one
           ``np.interp`` call for each ``z``.
        3. Repeat until ``V`` moves less than ``tol``, or ``n_eval`` times.

        Args:
            flow_star (np.ndarray): Flow of the chosen action, shape ``(nz, nx)``.
            xn_star (np.ndarray): Landing point of the chosen action, shape ``(nz, nx)``.
            n_eval (int): Cap on the number of sweeps.
            tol (float): Sup-norm change in ``V`` that stops the sweeps.

        Example:
            One node with flow 1, landing on itself, and :math:`\beta = 0.9`. Starting from
            ``V = 0``, the sweeps give 1, 1.9, 2.71, ... toward :math:`1 / (1 - 0.9) = 10`.
        """
        env = self.env
        disc = env.p.effective_discount
        xg = env.x_grid
        for _ in range(n_eval):
            EVp = env.P @ self.V
            Ve = np.empty_like(self.V)
            for iz in range(env.actual_nz):
                Ve[iz] = flow_star[iz] + disc * np.interp(xn_star[iz], xg, EVp[iz])
            gap = np.max(np.abs(Ve - self.V))
            self.V = Ve
            if gap < tol:
                break

    def _evaluate_policy(self, *, tol=1e-8, max_iter=2000):
        r"""Find the value of the current policy exactly, to ``tol``.

        This is :meth:`_howard_sweeps` run to convergence, for a policy that may be off the
        grid:

        1. Compute the flow and :math:`x'` of the policy ``(kp_pol, bp_pol)`` at every node.
        2. Iterate :math:`V \leftarrow \text{flow} + \beta\, (P V)(x')` until ``V`` moves
           less than ``tol``.

        After this step, ``V`` is the value of the actions that the agent plays, not of the
        grid actions.

        Example:
            If the refined policy at a node gives flow 1.02 instead of 1.00, ``V`` there
            rises by about :math:`0.02 / (1 - \beta)` once the policy is held forever.
        """
        env = self.env
        disc = env.p.effective_discount
        xg = env.x_grid
        flow = np.empty_like(self.V)
        xn = np.empty_like(self.V)
        for iz, z in enumerate(env.z_grid):
            actions = np.column_stack([self.kp_pol[iz], self.bp_pol[iz]])
            flow[iz] = env.flow(z=float(z), x=xg, actions=actions)
            xn[iz] = env.next_x(z=float(z), x=xg, actions=actions)
        for _ in range(max_iter):
            EV = env.P @ self.V
            Vn = np.empty_like(self.V)
            for iz in range(env.actual_nz):
                Vn[iz] = flow[iz] + disc * np.interp(xn[iz], xg, EV[iz])
            gap = np.max(np.abs(Vn - self.V))
            self.V = Vn
            if gap < tol:
                break

    def _q(self, z, x, kp, bp, EV):
        r"""Bellman score :math:`r(z, x, k', b') + \beta\, \mathbb{E}V(x')` for each row.

        Args:
            z (float): Today's shock.
            x (np.ndarray): Today's state, one value for each row.
            kp (np.ndarray): :math:`k'` for each row.
            bp (np.ndarray): :math:`b'` for each row.
            EV (np.ndarray): Expected value on ``x_grid`` given ``z``, shape ``(nx,)``.

        Returns:
            np.ndarray: One score for each row.

        Example:
            ``_q(1.0, np.array([2.0]), np.array([1.0]), np.array([0.5]), EV)`` is the score
            of the action :math:`(k', b') = (1, 0.5)` at :math:`(z, x) = (1, 2)`.
        """
        env = self.env
        actions = np.column_stack([kp, bp])
        xn = env.next_x(z=z, x=x, actions=actions)
        return env.flow(z=z, x=x, actions=actions) + env.p.effective_discount * np.interp(
            xn, env.x_grid, EV
        )

    def _golden_b(self, z, x, kp, lo, hi, EV, *, n_gold=60):
        r"""Best :math:`b'` in ``[lo, hi]`` for each row, by golden-section search.

        For a fixed :math:`k'`, the score as a function of :math:`b'` has one peak. Golden
        section finds the peak without derivatives:

        1. Start with the bracket :math:`[a, b] = [\text{lo}, \text{hi}]`.
        2. Put two probes inside it at the golden ratio:
           :math:`c_1 = b - \varphi^{-1}(b - a)` and :math:`c_2 = a + \varphi^{-1}(b - a)`,
           with :math:`\varphi^{-1} \approx 0.618`.
        3. If :math:`q(c_1) > q(c_2)`, the peak is left of :math:`c_2`: set :math:`b = c_2`.
           If not, set :math:`a = c_1`.
        4. Repeat ``n_gold`` times. Each step keeps 61.8% of the bracket, so 60 steps shrink
           it by a factor of about :math:`10^{-13}`.
        5. Return the midpoint of the final bracket.

        All rows run at the same time. A row with ``lo > hi`` has no feasible :math:`b'` and
        gets the score :math:`-10^{18}`. A row with ``lo == hi`` returns ``lo``.

        Args:
            z (float): Today's shock.
            x (np.ndarray): Today's state for each row.
            kp (np.ndarray): :math:`k'` for each row.
            lo (np.ndarray): Lower bound of :math:`b'` for each row.
            hi (np.ndarray): Upper bound of :math:`b'` for each row.
            EV (np.ndarray): Expected value on ``x_grid`` given ``z``.
            n_gold (int): Number of bracket steps.

        Returns:
            tuple: ``(bstar, vstar)``, the best :math:`b'` and its score for each row.

        Example:
            Score :math:`-(b' - 0.3)^2` on ``[0, 1]``. The probes are 0.382 and 0.618, and
            0.382 scores higher, so the bracket becomes ``[0, 0.618]``. The bracket keeps
            shrinking toward 0.3.
        """
        ok = hi >= lo

        def val(bv):
            return np.where(ok, self._q(z, x, kp, bv, EV), -1e18)

        invphi = (np.sqrt(5) - 1) / 2
        a, b = lo.copy(), hi.copy()
        c1 = b - invphi * (b - a)
        c2 = a + invphi * (b - a)
        f1, f2 = val(c1), val(c2)
        for _ in range(n_gold):
            m = f1 > f2
            b = np.where(m, c2, b)
            a = np.where(m, a, c1)
            c1 = b - invphi * (b - a)
            c2 = a + invphi * (b - a)
            f1, f2 = val(c1), val(c2)
        bstar = 0.5 * (a + b)
        return bstar, val(bstar)

    def _parabolic_k(self, z, j, vals, kp, bp, EV, *, n_gold=60):
        r"""Move each :math:`k'` from its grid point to the peak of a parabola.

        :meth:`_refine_policy` gives the best grid index ``j`` at each node. The true peak
        is usually between grid points. To estimate it:

        1. Take the three grid points :math:`k_{j-1}, k_j, k_{j+1}` and their scores
           :math:`y_0, y_1, y_2`.
        2. Fit the parabola through these three points. Its vertex is

           .. math::
               k_v = k_j - \frac{1}{2}
                     \frac{(k_j - k_{j-1})^2 (y_1 - y_2) - (k_j - k_{j+1})^2 (y_1 - y_0)}
                          {(k_j - k_{j-1})(y_1 - y_2) - (k_j - k_{j+1})(y_1 - y_0)}.

        3. Clip :math:`k_v` to :math:`[k_{j-1}, k_{j+1}]`.
        4. Find the best :math:`b'` at :math:`k_v` with :meth:`_golden_b`.
        5. Keep :math:`(k_v, b')` only if its score is at least :math:`y_1`. If not, keep
           the grid action.

        Nodes with ``j`` at either end of ``k_grid`` have no parabola and keep the grid action.

        Args:
            z (float): Today's shock.
            j (np.ndarray): Best grid index for each node, shape ``(nx,)``.
            vals (np.ndarray): Score of each grid :math:`k'` at each node, shape ``(nx, nk)``.
            kp (np.ndarray): Grid :math:`k'` for each node.
            bp (np.ndarray): Best :math:`b'` at that grid :math:`k'`.
            EV (np.ndarray): Expected value on ``x_grid`` given ``z``.
            n_gold (int): Bracket steps for :meth:`_golden_b`.

        Returns:
            tuple: ``(kp, bp)`` after refinement, each shape ``(nx,)``.

        Example:
            Grid points ``k = [1, 2, 3]`` with scores ``[0, 1, 0.5]``. The vertex is at
            ``k = 2 + 0.5 * 0.5 / 1.5 ≈ 2.17``, right of 2, because the score falls less to
            the right.
        """
        env = self.env
        xg, kg = env.x_grid, env.k_grid
        rows = np.arange(len(xg))
        jl = np.maximum(j - 1, 0)
        jr = np.minimum(j + 1, len(kg) - 1)
        x0, x1, x2 = kg[jl], kg[j], kg[jr]
        y0, y1, y2 = vals[rows, jl], vals[rows, j], vals[rows, jr]
        denom = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
        inner = (j > 0) & (j < len(kg) - 1) & (np.abs(denom) > 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            kv = x1 - 0.5 * ((x1 - x0) ** 2 * (y1 - y2) - (x1 - x2) ** 2 * (y1 - y0)) / denom
        kv = np.where(inner, np.clip(kv, x0, x2), x1)
        lo, hi = env.b_bounds(x=xg, kp=kv)
        bv, vv = self._golden_b(z, xg, kv, lo, hi, EV, n_gold=n_gold)
        take = inner & (vv >= y1)
        return np.where(take, kv, kp), np.where(take, bv, bp)

    def _refine_policy(self, *, n_gold=60, tie=1e-8):
        r"""Replace the discrete policy with a continuous one, for the current ``V``.

        The greedy sweep can only choose actions on the grid, so the policy moves in steps.
        This method removes the steps, for each ``z``:

        1. For every node ``x`` and every grid :math:`k'`, ask the environment for the
           feasible :math:`b'` interval: ``env.b_bounds``.
        2. Find the best :math:`b'` in each interval with :meth:`_golden_b`. Now :math:`b'`
           is continuous.
        3. At each node, choose the grid :math:`k'` with the highest score. A penalty of
           ``tie`` times :math:`k'` breaks ties toward the smaller :math:`k'`.
        4. Move that :math:`k'` off the grid with :meth:`_parabolic_k`.
        5. If a node has no feasible action, play the smallest :math:`k'` with the largest
           :math:`b'`.

        Example:
            Investment: :math:`b'` is fixed by :math:`k'` (``lo == hi``), so only step 4
            changes the policy. Entrepreneur: steps 2 and 4 both change it.
        """
        env = self.env
        xg, kg = env.x_grid, env.k_grid
        nx, nk = len(xg), len(kg)
        rows = np.arange(nx)
        X = np.repeat(xg, nk)
        KP = np.tile(kg, nx)
        lo, hi = env.b_bounds(x=X, kp=KP)
        none = ~np.any((hi >= lo).reshape(nx, nk), axis=1)
        EV_all = env.P @ self.V
        for iz, zz in enumerate(env.z_grid):
            z = float(zz)
            bstar, vals = self._golden_b(z, X, KP, lo, hi, EV_all[iz], n_gold=n_gold)
            bstar, vals = bstar.reshape(nx, nk), vals.reshape(nx, nk)
            j = np.argmax(vals - tie * kg, axis=1)
            kp, bp = self._parabolic_k(z, j, vals, kg[j], bstar[rows, j], EV_all[iz], n_gold=n_gold)
            kp[none] = kg[0]
            bp[none] = hi.reshape(nx, nk)[none, 0]
            self.kp_pol[iz], self.bp_pol[iz] = kp, bp

    def _check_grid(self):
        r"""Warn if the rest point of ``x`` is at or above the top of ``x_grid``.

        Below its rest point :math:`\bar x`, the state rises: :math:`x' > x`. So if the
        policy at the top node still gives :math:`x' \ge x_{\max}`, then
        :math:`\bar x \ge x_{\max}`. The ergodic region is then off the grid, and ``V`` and
        the policy are biased there. The case :math:`x' = x_{\max}` covers environments
        whose action grid caps :math:`x'` at :math:`x_{\max}`, as in investment.

        Example:
            Entrepreneur with ``wealth_max = 2`` and :math:`\bar\omega = 2.6`: at
            :math:`\omega = 2` the policy gives :math:`\omega' > 2`, so this warns.
            Investment with ``capital_max = 5`` and :math:`k^* = 9.9`: at :math:`k = 5` the policy
            stays at :math:`k' = 5`, so this warns.
        """
        env = self.env
        top = env.x_grid[-1]
        for iz, z in enumerate(env.z_grid):
            action = np.array([[self.kp_pol[iz, -1], self.bp_pol[iz, -1]]])
            xn = float(np.ravel(env.next_x(z=float(z), x=top, actions=action))[0])
            if xn >= top - 1e-9:
                warnings.warn(
                    f"[VFI] x_grid top ({top:.3g}) is at or below the rest point at "
                    f"z={float(z):.3g}: "
                    f"the ergodic region is off-grid and V/policy are biased there. Widen the "
                    f"grid (for the entrepreneur, calibrate_grids does this)."
                )
                return

    def policy(self, state):
        r"""Optimal ``(k', b')`` at ``state``, linearly interpolated in :math:`x`.

        Args:
            state (tuple): ``(z, x)``.

        Returns:
            Tuple[float, float]: ``(kp, bp)``.
        """
        z, x = state
        iz = self._z_index(z)
        xg = self.env.x_grid
        return float(np.interp(x, xg, self.kp_pol[iz])), float(np.interp(x, xg, self.bp_pol[iz]))

    def policy_vec(self, *, z, x):
        z = np.atleast_1d(np.asarray(z, float))
        x = np.atleast_1d(np.asarray(x, float))
        xg = self.env.x_grid
        iz = np.abs(self.env.z_grid[:, None] - z[None, :]).argmin(axis=0)
        kp = np.empty_like(x)
        bp = np.empty_like(x)
        for j in np.unique(iz):
            m = iz == j
            kp[m] = np.interp(x[m], xg, self.kp_pol[j])
            bp[m] = np.interp(x[m], xg, self.bp_pol[j])
        return kp, bp

    def value(self, *, z=1.0, x=None):
        x = self.env.initial_state(z0=z)[1] if x is None else x
        return float(np.interp(x, self.env.x_grid, self.V[self._z_index(z)]))

    def fixed_point(self, *, z=1.0):
        r"""Rest point of the state under the policy, :math:`x'(\bar x) = \bar x`, at ``z``."""
        env = self.env
        xg = env.x_grid

        def gap(x):
            action = np.array([self.policy((z, x))])
            return float(np.ravel(env.next_x(z=z, x=x, actions=action))[0]) - x

        return float(brentq(gap, xg[0], xg[-1]))

    def action_value(self, X, *, gamma=None, prior_z_index=None):
        r"""Action value :math:`Q^*` at the features ``X`` implied by the solved ``V``.

        Bellman decomposition with the stochastic continuation:

        .. math::
            Q^*(z, x, a) = r(z, x, a) + \gamma\, \mathbb{E}\big[V(z', x') \mid z\big]
                         = r(z, x, a) + \gamma \sum_j P_{iz(z), j}\, V_j(x').

        Args:
            X (np.ndarray): Query features, rows as ``env.featurize`` builds them.
            gamma (float, optional): Continuation discount. Defaults to the environment's
                ``effective_discount``.
            prior_z_index (int, optional): If set, the continuation conditions on
                ``z_grid[prior_z_index]`` instead of the query's ``z``: beliefs calibrated to
                that type while living at the real ``z`` (the flow and :math:`x'` still
                use the actual query ``z``). ``None`` (default) gives the correct value.

        Returns:
            np.ndarray: :math:`Q^*` at each row of ``X``, shape ``(n,)``.
        """
        env = self.env
        g = env.p.effective_discount if gamma is None else gamma
        z_grid, P = env.z_grid, env.P
        z, x, actions = env.split_features(X)
        flow = env.flow(z=z, x=x, actions=actions)
        x_next = env.next_x(z=z, x=x, actions=actions)

        if prior_z_index is None:
            iz = np.abs(z_grid[:, None] - z[None, :]).argmin(axis=0)
        else:
            iz = np.full(len(z), prior_z_index, dtype=int)

        # continuation: E[V(z', x') | z_iz] = sum_j P[iz, j] * V_j(x')
        Vmat = np.column_stack([f(x_next) for f in self._value_interpolators()])
        cont = np.sum(P[iz, :] * Vmat, axis=1)  # row-wise dot
        return flow + g * cont

    def _value_interpolators(self):
        r"""Per-z linear interpolants of ``V`` in :math:`x`."""
        if self._v_interp_for is not self.V:
            xg = self.env.x_grid
            self._v_interp = [
                interp1d(xg, self.V[iz], kind="linear", fill_value="extrapolate")
                for iz in range(len(self.env.z_grid))
            ]
            self._v_interp_for = self.V
        return self._v_interp

"""Cost-optimal management of a standalone microgrid by dynamic programming.

A house is supplied by solar panels, a battery and a fuel generator. There is no connection to
the power grid and the fuel tank is filled only once, at the start of the week. The residual
demand R(t) = mu(t) + Z(t) (demand minus solar power) is an Ornstein-Uhlenbeck process around a
daily cycle. Every hour we choose how to cover R. We minimize the expected discounted cost
over one week with the Bellman equation

    V(n, x) = min over a of  cost(n, x, a) + exp(-rho*dt) * E[ V(n+1, X_{n+1}) | X_n = x, a ]
    V(N, x) = terminal cost

where the state x = (r, q, g) is the residual demand, the battery level and the fuel level.

Run:  python microgrid_dp.py
Parts: 1. parameters   2. solver   3. plot results
Units: hours, kW, kWh, litres, EUR.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.special import ndtr

# ======================================================================================
# 1. PARAMETERS
# ======================================================================================

# time
DAYS = 7
DT = 1.0                      # one decision per hour

# residual demand R = mu(t) + Z(t),  dZ = -BETA * Z dt + SIGMA dW
BETA, SIGMA = 0.2, 0.45
L0, L1, L2 = 0.1, 0.1, 1.0    # mean level, yearly and daily amplitude of mu(t)

# battery
QC = 18.0                         # capacity [kWh]
ETA0 = -np.log(0.98) / (4 * 24)   # self-discharge rate [1/h]
EFF_CHARGE = (0.8, 1.32, 1, 2)    # efficiency c0 + c1 * q^m * (1-q)^l
EFF_DISCHARGE = (0.8, 1.32, 2, 1)

# fuel tank and generator
GC = 20.0                     # tank capacity [l]
C0, C1 = 0.5, 0.35            # fuel use [l/h] = C0 + C1 * power [kW]

# costs
RHO = 0.03                    # discount rate [1/h]
FUEL_PRICE = 1.5              # [EUR/l]
DEGRADATION = 0.05            # battery wear [EUR/kWh]
DISCOMFORT = 0.575            # cost of unserved demand [EUR/kWh^2]
TERMINAL_BATTERY = 0.8        # penalty for a missing battery charge at the end [EUR/kWh]
Q_TARGET = 0.8                # battery level that the penalty refers to
FUEL_RESALE = FUEL_PRICE - 0.25   # value of the fuel left at the end [EUR/l]
LIMIT = 1.4118                # power delivered by the "limited" modes [kW]

# state grids
NZ, NQ, NG = 17, 15, 10       # cells for demand, battery, fuel

# actions
SPILL, CHARGE, WAIT, BAT_LIMITED, BAT_FULL, FUEL_LIMITED, FUEL_FULL = range(-2, 5)
ACTIONS = list(range(-2, 5))
ACTION_NAMES = ["Spill surplus", "Charge battery", "Wait (accept shortage)", "Battery, limited",
                "Battery, full", "Generator, limited", "Generator, full"]
ACTION_COLORS = ["#bbbbbb", "#2a9d8f", "#f4d35e", "#a8c5e6", "#1d6fb8", "#f4a259", "#d1495b"]

# simulation
N_PATHS = 2000
START_Q, START_G = 0.8, 1.0   # battery at 80 %, full tank
SEED = 1

HERE = Path(__file__).resolve().parent


# ======================================================================================
# 2. SOLVER
# ======================================================================================

def efficiency(q, coeff):
    c0, c1, m, l = coeff
    return c0 + c1 * q ** m * (1 - q) ** l


def make_grids():
    """Time steps, demand cycle mu(t) and the three state grids."""
    n_steps = int(DAYS * 24 / DT) + 1
    t = DT * np.arange(n_steps)
    mu = L0 + L1 * np.cos(2 * np.pi * t / (365 * 24)) + L2 * np.cos(2 * np.pi * t / 24)

    spread = 3 * SIGMA / np.sqrt(2 * BETA)
    round_out = lambda x: np.sign(x) * np.floor(np.abs(x) + 0.5)
    lo, hi = round_out(mu.min() - spread), round_out(mu.max() + spread)
    dr = 6 / NZ
    r = lo + dr * np.arange(int(np.floor((hi - lo) / dr + 1e-10)) + 1)
    q = np.linspace(0, 1, NQ + 1)
    g = np.linspace(0, 1, NG + 1)
    return t, mu, r, q, g


def shortfall_integral():
    """Table of the integral of 1 / efficiency(s) from 0 to s, for s in [0, Q_TARGET]."""
    s = np.linspace(0, Q_TARGET, 2001)
    f = 1 / efficiency(s, EFF_CHARGE)
    return s, np.concatenate(([0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(s))))


def terminal_cost(q, g):
    """Penalty for a battery below Q_TARGET minus the resale value of the remaining fuel.

    q and g are arrays of the same shape (levels of every state or of every simulated path).
    """
    s, table = shortfall_integral()
    shortfall = table[-1] - np.interp(np.minimum(q, Q_TARGET), s, table)
    return TERMINAL_BATTERY * QC * shortfall - FUEL_RESALE * GC * g


def step_cost(a, z, mu):
    """Expected discounted cost of one hour with action a, for every demand level (z = r - mu).

    Closed forms of the integrals of exp(-rho*s) * (cost rate) with R(s) = mu + Z(s).
    """
    i1 = (1 - np.exp(-RHO * DT)) / RHO
    i2 = (1 - np.exp(-(RHO + BETA) * DT)) / (RHO + BETA)
    i3 = (1 - np.exp(-(RHO + 2 * BETA) * DT)) / (RHO + 2 * BETA)
    var = SIGMA ** 2 / (2 * BETA)
    mean_r = mu * i1 + z * i2                                  # integral of E[R]
    if a == SPILL:
        return np.zeros_like(z)
    if a == CHARGE:
        return -DEGRADATION * mean_r
    if a == BAT_FULL:
        return DEGRADATION * mean_r
    if a == WAIT:
        return DISCOMFORT * (i1 * (mu ** 2 + var) + 2 * z * mu * i2 + (z ** 2 - var) * i3)
    if a == FUEL_FULL:
        return FUEL_PRICE * ((C0 + C1 * mu) * i1 + C1 * z * i2)
    # limited modes: constant supply LIMIT, the rest of the demand is not served
    d = mu - LIMIT
    unserved = i1 * (d ** 2 + var) + 2 * z * d * i2 + (z ** 2 - var) * i3
    supply = (DEGRADATION * LIMIT if a == BAT_LIMITED else FUEL_PRICE * (C0 + C1 * LIMIT)) * i1
    return supply + DISCOMFORT * unserved


def next_levels(a, n, r, q, g, mu):
    """Mean battery level (array over r, q) and fuel level (array over r, g) after one hour."""
    xb, xe = np.exp(-BETA * DT), np.exp(-ETA0 * DT)
    z = (r - mu[n])[:, None]
    # integral of the demand that goes through the battery (self-discharge included)
    drawn = z / (ETA0 - BETA) * (xb - xe) + mu[n] / ETA0 * (1 - xe)
    qq, gg = q[None, :], g[None, :]
    q_new = qq * xe + 0 * z                                    # wait, spill and generator modes
    g_new = gg + 0 * z
    if a == CHARGE:
        q_new = qq * xe - efficiency(qq, EFF_CHARGE) / QC * drawn
    elif a == BAT_FULL:
        q_new = qq * xe - drawn / (efficiency(qq, EFF_DISCHARGE) * QC)
    elif a == BAT_LIMITED:
        q_new = qq * xe - LIMIT / (efficiency(qq, EFF_DISCHARGE) * QC) * (1 - xe) / ETA0 + 0 * z
    elif a == FUEL_FULL:
        g_new = gg - C0 / GC * DT - C1 / GC * (mu[n] * DT + z / BETA * (1 - xb))
    elif a == FUEL_LIMITED:
        g_new = gg - (C0 + C1 * LIMIT) / GC * DT + 0 * z
    return q_new, g_new


def admissible(a, r, q, g, q_new, g_new):
    """Boolean array over (r, q, g): is action a allowed? A storage may not run empty or overfill."""
    positive = (r >= 0)[:, None, None]
    shape = (r.size, q.size, g.size)
    if a == SPILL:
        ok = ~positive
    elif a == CHARGE:
        ok = (~positive) & (q[None, :, None] < 1) & (q_new[:, :, None] <= 1)
    elif a == WAIT:
        ok = positive
    elif a in (BAT_FULL, BAT_LIMITED):
        ok = positive & (q[None, :, None] > 0) & (q_new[:, :, None] >= 0)
    else:
        ok = positive & (g[None, None, :] > 0) & (g_new[:, None, :] >= 0)
    if a in (BAT_LIMITED, FUEL_LIMITED):
        ok = ok & (r >= LIMIT)[:, None, None]
    return np.broadcast_to(ok, shape)


def interpolation(x, size):
    """Lower grid index and weight of the upper neighbour for levels x in [0, 1]."""
    pos = np.clip(x, 0, 1) * (size - 1)
    i = np.minimum(np.floor(pos).astype(int), size - 2)
    return i, pos - i


def expected_value(V_next, P, q_new, g_new):
    """E[V(n+1, r', q', g')] for every (r, q, g).

    The next battery and fuel levels are the conditional means (q_new, g_new); V is interpolated
    linearly between grid points. The next demand r' is Gaussian with cell probabilities P.
    """
    iq, wq = interpolation(q_new, V_next.shape[1])             # shape (r, q)
    ig, wg = interpolation(g_new, V_next.shape[2])             # shape (r, g)
    iq, wq = iq[:, :, None], wq[:, :, None]
    ig, wg = ig[:, None, :], wg[:, None, :]
    W = 0
    for dq, w1 in ((0, 1 - wq), (1, wq)):
        for dg, w2 in ((0, 1 - wg), (1, wg)):
            W = W + w1 * w2 * V_next[:, iq + dq, ig + dg]      # shape (r', r, q, g)
    return np.einsum("ij,jiqg->iqg", P, W)


def solve():
    """Backward recursion in time. Returns the grids, the value function V and the optimal action U.

    V and U have shape (time, r, q, g).
    """
    t, mu, r, q, g = make_grids()
    N = t.size
    edges = np.concatenate(([-np.inf], (r[:-1] + r[1:]) / 2, [np.inf]))
    discount = np.exp(-RHO * DT)
    sd_next = SIGMA * np.sqrt((1 - np.exp(-2 * BETA * DT)) / (2 * BETA))

    V = np.zeros((N, r.size, q.size, g.size))
    U = np.zeros(V.shape, dtype=np.int8)
    V[-1] = terminal_cost(q[None, :, None], g[None, None, :])

    for n in range(N - 2, -1, -1):
        # probabilities of the next demand cell (the same for every action)
        mean_next = (r - mu[n]) * np.exp(-BETA * DT) + mu[n + 1]
        P = np.diff(ndtr((edges[None, :] - mean_next[:, None]) / sd_next), axis=1)

        best = np.full(V[n].shape, np.inf)
        for a in ACTIONS:
            q_new, g_new = next_levels(a, n, r, q, g, mu)
            ok = admissible(a, r, q, g, q_new, g_new)
            cost = step_cost(a, r - mu[n], mu[n])[:, None, None]
            total = np.where(ok, cost + discount * expected_value(V[n + 1], P, q_new, g_new), np.inf)
            better = total < best
            best[better], U[n][better] = total[better], a
        V[n] = best
    return t, mu, r, q, g, V, U


# ======================================================================================
# 3. PLOT RESULTS
# ======================================================================================

def simulate(t, mu, r, q, g, U, n_paths=N_PATHS, substeps=10, seed=SEED):
    """Simulate weeks under the optimal rule. The action is read from the grid once per hour."""
    rng = np.random.default_rng(seed)
    N = t.size
    h = DT / substeps
    keep = np.exp(-BETA * h)
    noise = SIGMA * np.sqrt((1 - np.exp(-2 * BETA * h)) / (2 * BETA))
    z = rng.normal(0, SIGMA / np.sqrt(2 * BETA), n_paths)
    qs, gs = np.full(n_paths, START_Q), np.full(n_paths, START_G)
    cost = np.zeros(n_paths)
    unserved, demand = 0.0, 0.0
    path = {k: np.zeros((N, n_paths)) for k in ("r", "q", "g", "a")}

    for n in range(N - 1):
        ir = np.abs((mu[n] + z)[:, None] - r[None, :]).argmin(1)
        iq = np.rint(qs * (q.size - 1)).astype(int)
        ig = np.rint(gs * (g.size - 1)).astype(int)
        a = U[n][ir, iq, ig]
        for key, value in zip(("r", "q", "g", "a"), (mu[n] + z, qs, gs, a)):
            path[key][n] = value

        for s in range(substeps):
            mu_s = mu[n] + (mu[n + 1] - mu[n]) * s / substeps
            R = mu_s + z                                       # demand now
            disc = np.exp(-RHO * (n * DT + s * h))
            eta_c, eta_d = efficiency(qs, EFF_CHARGE), efficiency(qs, EFF_DISCHARGE)
            dq, dg = -ETA0 * qs, np.zeros(n_paths)             # change of the levels per hour
            rate = np.zeros(n_paths)                           # cost per hour
            short = np.zeros(n_paths)                          # unserved power

            m = a == CHARGE
            dq[m] -= eta_c[m] * R[m] / QC
            rate[m] = -DEGRADATION * R[m]
            m = a == WAIT
            short[m] = np.maximum(R[m], 0)
            rate[m] = DISCOMFORT * R[m] ** 2
            m = a == BAT_FULL
            dq[m] -= R[m] / (eta_d[m] * QC)
            rate[m] = DEGRADATION * R[m]
            m = a == BAT_LIMITED
            dq[m] -= LIMIT / (eta_d[m] * QC)
            short[m] = np.maximum(R[m] - LIMIT, 0)
            rate[m] = DEGRADATION * LIMIT + DISCOMFORT * (R[m] - LIMIT) ** 2
            m = a == FUEL_FULL
            dg[m] = -(C0 + C1 * R[m]) / GC
            rate[m] = FUEL_PRICE * (C0 + C1 * R[m])
            m = a == FUEL_LIMITED
            dg[m] = -(C0 + C1 * LIMIT) / GC
            short[m] = np.maximum(R[m] - LIMIT, 0)
            rate[m] = FUEL_PRICE * (C0 + C1 * LIMIT) + DISCOMFORT * (R[m] - LIMIT) ** 2

            cost += disc * rate * h
            unserved += short.sum() * h
            demand += np.maximum(R, 0).sum() * h
            qs = np.clip(qs + dq * h, 0, 1)
            gs = np.clip(gs + dg * h, 0, 1)
            z = z * keep + noise * rng.normal(size=n_paths)

    path["r"][-1], path["q"][-1], path["g"][-1] = mu[-1] + z, qs, gs
    cost += np.exp(-RHO * (N - 1) * DT) * terminal_cost(qs, gs)
    return cost, 100 * unserved / demand, gs, path


def plot_rule(t, r, q, g, U, n, tank, ax):
    """Optimal action as a function of residual demand (x axis) and battery level (y axis)."""
    ig = int(round(tank * (g.size - 1)))
    ax.pcolormesh(r, q, U[n][:, :, ig].T, cmap=ListedColormap(ACTION_COLORS), vmin=-2.5, vmax=4.5,
                  shading="nearest")
    ax.set_xlabel("residual demand r [kW]")
    ax.set_title(f"hour {int(t[n])}, tank {int(100 * tank)} % full")


def make_figures(t, mu, r, q, g, U, out_dir):
    out_dir.mkdir(exist_ok=True)

    # optimal decision rule at three moments of the week
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (n, tank) in zip(axes, ((0, 1.0), (84, 0.5), (156, 0.2))):
        plot_rule(t, r, q, g, U, n, tank, ax)
    axes[0].set_ylabel("battery level q")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ACTION_COLORS]
    fig.legend(handles, ACTION_NAMES, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_dir / "decision_rule.png", dpi=150)
    plt.close(fig)

    # simulated weeks: cost statistics and one example path
    cost, unserved, gs, path = simulate(t, mu, r, q, g, U)
    k = 0
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(t, path["r"][:, k], color="#444", lw=1, label="residual demand R(t)")
    axes[0].plot(t, mu, color="#999", lw=1, ls="--", label="expected demand mu(t)")
    axes[0].set_ylabel("power [kW]")
    axes[0].legend(frameon=False, ncol=2)
    axes[1].plot(t, path["q"][:, k], color="#1d6fb8", label="battery level")
    axes[1].plot(t, path["g"][:, k], color="#d1495b", label="fuel level")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend(frameon=False, ncol=2)
    colors = [ACTION_COLORS[int(a) + 2] for a in path["a"][:-1, k]]
    axes[2].bar(t[:-1], np.ones(t.size - 1), width=1.0, color=colors, align="edge")
    axes[2].set_yticks([])
    axes[2].set_xlabel("time [h]")
    axes[2].set_title("action chosen each hour (colors as in the decision rule figure)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "simulated_week.png", dpi=150)
    plt.close(fig)
    return cost, unserved, gs


def main():
    start = time.time()
    t, mu, r, q, g, V, U = solve()
    print(f"Bellman equation solved in {time.time() - start:.1f} s "
          f"({t.size - 1} hourly steps, {r.size} x {q.size} x {g.size} states)")

    ir = np.abs(r - mu[0]).argmin()
    print(f"Optimal expected cost from the start state: "
          f"{V[0, ir, int(round(START_Q * NQ)), NG]:.2f} EUR")

    cost, unserved, gs = make_figures(t, mu, r, q, g, U, HERE / "figures")
    se = cost.std(ddof=1) / np.sqrt(cost.size)
    print(f"Simulation of {cost.size} weeks: cost {cost.mean():.2f} EUR (s.e. {se:.2f}), "
          f"unserved demand {unserved:.1f} %, fuel left {100 * gs.mean():.0f} %")
    print(f"Figures saved in {HERE / 'figures'}")


if __name__ == "__main__":
    main()

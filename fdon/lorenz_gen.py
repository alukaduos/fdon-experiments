"""Lorenz RK4 generator with tunable rho (for operator-generalization ablation).

Generates x(t) trajectories for different Lorenz rho values (fixed sigma=10,
beta=8/3, dt=0.03 sampling) so we can train on some rho and zero-shot test on
unseen rho. Adds 10% std Gaussian noise to match the paper's noisy setting.
"""
import numpy as np


def lorenz_deriv(state, sigma, rho, beta):
    x, y, z = state
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def lorenz_trajectory(rho, sigma=10.0, beta=8.0 / 3.0, dt=0.03, n_pts=20000,
                      x0=(0.1, 0.1, 0.1), discard=2000, h=None):
    """RK4-integrated x(t), sampled every dt. Returns np.ndarray of length n_pts."""
    if h is None:
        h = dt / 3.0
    steps_per_sample = int(round(dt / h))
    total_steps = (n_pts + discard) * steps_per_sample
    x, y, z = x0
    xs = np.empty(n_pts, dtype=np.float64)
    cnt = 0
    for i in range(total_steps):
        k1 = lorenz_deriv((x, y, z), sigma, rho, beta)
        k2 = lorenz_deriv((x + h / 2 * k1[0], y + h / 2 * k1[1], z + h / 2 * k1[2]), sigma, rho, beta)
        k3 = lorenz_deriv((x + h / 2 * k2[0], y + h / 2 * k2[1], z + h / 2 * k2[2]), sigma, rho, beta)
        k4 = lorenz_deriv((x + h * k3[0], y + h * k3[1], z + h * k3[2]), sigma, rho, beta)
        x += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z += h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        if i >= discard * steps_per_sample and (i - discard * steps_per_sample) % steps_per_sample == 0:
            xs[cnt] = x
            cnt += 1
            if cnt >= n_pts:
                break
    return xs


def add_noise(s, strength=0.1, seed=0):
    rng = np.random.RandomState(seed)
    return s + rng.normal(0.0, strength * np.std(s), size=s.shape)


if __name__ == "__main__":
    # quick sanity check: std should be near the paper's noisy-Lorenz std (~7.96)
    for rho in [26, 28, 30]:
        s = lorenz_trajectory(rho)
        print(f"rho={rho}: n={len(s)} mean={s.mean():.3f} std={s.std():.3f} "
              f"min={s.min():.3f} max={s.max():.3f}")

"""Reproduce the agent simulator's sampled right-arm tracking fit on committed reset data."""

from pathlib import Path

import numpy as np
import yaml
from scipy import optimize, signal

from dual_flexiv_control.real2sim import records


def predict(target, tau, dt=1/15):
    """Exact first-order lag with linear interpolation between sampled q_d commands."""
    a = np.exp(-dt / tau)
    increments = np.diff(target, prepend=target[:1])
    return target - signal.lfilter([(1 - a) * tau / dt], [1, -a], increments)


def main():
    config = yaml.safe_load(Path("src/dual_flexiv_control/conf/real2sim_jenga.yaml").read_text())
    train, test = [], []
    for entry, tracks, _ in records.discover(Path("datasets/dfc"), config):
        name, number = entry["id"].split("#")
        if name != "dfc/jenga_reset_eval_jenga_reset" or not 12 <= int(number) <= 32:
            continue
        split = test if int(number) == 32 else train
        split.extend(t for t in tracks if t.side == "right")

    def residual(tau, j, tracks):
        return np.concatenate([(predict(t.target[:, j], tau) - t.q[:, j])[6:] for t in tracks])

    def cost(tau, j):
        return np.mean(residual(tau, j, train)**2)

    taus = [optimize.minimize_scalar(cost, args=(j,), bounds=(.01, .4), method="bounded").x
            for j in range(7)]
    taus = np.round(taus, 4)
    tuned = np.column_stack([residual(tau, j, test) for j, tau in enumerate(taus)])
    direct = np.concatenate([(t.target - t.q)[6:] for t in test])
    print("Time constants (s)", taus.tolist())
    print("Episode 32 frames", len(direct))
    print("Command RMSE (rad)", np.sqrt(np.mean(direct**2)))
    print("Simulated RMSE (rad)", np.sqrt(np.mean(tuned**2)))


if __name__ == "__main__":
    main()

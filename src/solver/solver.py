from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.solver.physics import (
    dealiasing,
    derivative_fc,
    domain_grid,
    initial_condition,
    wavenumbers,
)


def time_step(c, k, dealias, dt, M, kappa):
    dfdc = derivative_fc(c)
    dfdc_hat = np.fft.fft(dfdc)
    dfdc_hat *= dealias  # zero aliased modes before applying the Laplacian

    c_hat = np.fft.fft(c)
    # Explicit update for nonlinear term; implicit solve for kNAB4 term
    c_hat_new = (c_hat - dt * M * k**2 * dfdc_hat) / (1 + dt * M * kappa * k**4)
    return np.fft.ifft(c_hat_new).real


def solve(config: dict) -> np.ndarray:
    save_path = Path(config["path"]["data"]) / "solver_data.npy"

    if save_path.exists():
        print(f"Loaded cached solver data from {save_path}")
        return np.load(save_path)

    physics = config["physics"]
    N = physics["N"]
    L = physics["L"]
    dt = physics["dt"]
    Nsteps = int(physics["T"] / dt)

    x = domain_grid(N, L)
    c = initial_condition(physics["c0"], physics["noise"], x, L)
    dx = L / N
    k = wavenumbers(N, dx)
    dealias = dealiasing(k)

    data = np.zeros((Nsteps, N))
    data[0] = c

    for i in tqdm(range(1, Nsteps)):
        c = time_step(c, k, dealias, dt, M=physics["M"], kappa=physics["kappa"])
        data[i] = c

    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(save_path, data)
    print(f"Saved solver data to {save_path}")
    return data

import numpy as np

from src.solver.physics import fc


def return_energies(data, conf):
    L = conf["L"]
    N = conf["N"]
    dx = L / N
    kappa = conf["kappa"]

    # compute energy
    energies = np.zeros(len(data))
    for i, c in enumerate(data):
        dcdx = np.gradient(c, dx)
        energies[i] = np.sum(fc(c) + 0.5 * kappa * dcdx**2) * dx

    return energies


def spinodal_region(data, config):
    physics_conf = config["physics"]
    dt = physics_conf["dt"]
    energies = return_energies(data, physics_conf)
    dE_dt = np.gradient(energies, dt)
    peak = np.min(dE_dt)
    threshold = config["experiments"]["threshold_spinodal"] * peak

    # onset -> first time dE/dt crosses below treshold
    onset_idx = np.argmax(dE_dt < threshold)

    # end -> first time dE/dt crosses back above the treshold after the peak
    peak_idx = np.argmin(dE_dt)
    end_idx = peak_idx + np.argmax(dE_dt[peak_idx:] > threshold)

    # return the "timezones"
    return {
        "pre_spinodal": (0, onset_idx),
        "decomposition": (onset_idx, end_idx),
        "coarsening": (end_idx, len(data)),
    }

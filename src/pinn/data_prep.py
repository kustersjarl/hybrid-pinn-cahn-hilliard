from pathlib import Path

import numpy as np
import torch

from src.solver.physics import domain_grid


def load_snapshots(data, device):
    # load data in individual tensors
    x = data["x"]
    t = data["t"]
    c = data["u"]
    # make a grid and flatten
    grid_x, grid_t = torch.meshgrid(x, t, indexing="ij")
    x_flat = grid_x.reshape(-1, 1)
    t_flat = grid_t.reshape(-1, 1)
    c_flat = c.T.reshape(-1, 1)
    return x_flat.to(device), t_flat.to(device), c_flat.to(device)


def interior_points(L, T, size, device):
    """we sample interior points at random in x:[0, L] and t:[0, T]"""
    x = (torch.rand(size, 1, device=device) * L).requires_grad_(True)
    t = (torch.rand(size, 1, device=device) * T).requires_grad_(True)
    return x, t


def bc_points(T, size, device):
    t = (torch.rand(size, 1, device=device) * T).requires_grad_(True)
    return t


def prep_training_data(config, snapshot_dir=None):
    # general
    device = config["general"]["device"]

    # determine snapshot path
    if snapshot_dir is not None:
        snapshot_path = Path(snapshot_dir) / f"snapshot_{config['general']['name']}.pt"
    else:
        snapshot_path = Path(config["path"]["data"]) / config["data"]["snapshot"]

    solver_data = np.load(Path(config["path"]["data"]) / "solver_data.npy")
    # construct initial condition from data
    x = domain_grid(config["physics"]["N"], config["physics"]["L"])
    x_ic = torch.tensor(x, dtype=torch.float32, device=device).reshape(-1, 1)
    c0_true = torch.tensor(solver_data[0], dtype=torch.float32, device=device).reshape(
        -1, 1
    )
    # if we have data snapshots
    if snapshot_path.exists():
        data = torch.load(snapshot_path)
        x_snapshots, t_snapshots, c_snapshots = load_snapshots(data, device)
        dct = {
            "x_data": x_snapshots,
            "t_data": t_snapshots,
            "c_data": c_snapshots,
            "x_ic": x_ic,
            "c0_true": c0_true,
        }
    # no data snapshots
    else:
        dct = {"x_ic": x_ic, "c0_true": c0_true}
    return dct

from pathlib import Path

import numpy as np
import torch

from src.solver.physics import domain_grid


def extract_snapshots(data, config, save_dir=None):
    """
    Extract snapshots at specified time indices and cache to disk.
    """
    if save_dir is not None:
        # sensitivity mode: per-config filename, no cache check
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"snapshot_{config['general']['name']}.pt"
    else:
        # default mode: fixed filename, cached
        save_path = Path(config["path"]["data"]) / "snapshot.pt"
        if save_path.exists():
            print(f"Loaded cached snapshot data from {save_path}")
            return torch.load(save_path)

    snapshot_indices = config["snapshots"]["times"]
    dt = config["physics"]["dt"]
    L = config["physics"]["L"]
    N = config["physics"]["N"]
    x = domain_grid(N, L)

    t = np.array([i * dt for i in snapshot_indices])
    u = data[snapshot_indices]  # (S, N)

    snapshot_data = {
        "x": torch.tensor(x, dtype=torch.float32),
        "t": torch.tensor(t, dtype=torch.float32),
        "u": torch.tensor(u, dtype=torch.float32),
    }

    torch.save(snapshot_data, save_path)
    return snapshot_data

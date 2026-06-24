import numpy as np
import torch

from src.experimentation.phase_detection import spinodal_region
from src.solver.physics import domain_grid


def predict(model, x_grid, timesteps, dt, device, batch_size=100):
    """
    Evaluate model at all spatial points for given timesteps.
    Returns predictions shape (len(timesteps), len(x_grid)).
    """
    x = torch.tensor(x_grid, dtype=torch.float32, device=device).reshape(-1, 1)
    predictions = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(timesteps), batch_size):
            batch_steps = timesteps[i : i + batch_size]
            batch_preds = []
            for step in batch_steps:
                t_val = step * dt
                t = torch.full_like(x, t_val)
                output = model(x, t)
                c_pred = output[:, 0].cpu().numpy()
                batch_preds.append(c_pred)
            predictions.extend(batch_preds)

    return np.array(predictions)


def rmse(predictions, reference):
    """RMSE between predictions and reference, shape (n_timesteps, N)."""
    return np.sqrt(np.mean((predictions - reference) ** 2))


def evaluate(model, solver_data, config):
    """
    Evaluate model against solver reference, return RMSE per phase.
    """
    device = config["general"]["device"]
    physics = config["physics"]
    x_grid = domain_grid(physics["N"], physics["L"])
    dt = physics["dt"]

    # get phase boundaries
    phases = spinodal_region(solver_data, config)

    results = {}
    for phase_name, (start, end) in phases.items():
        timesteps = np.arange(start, end)
        preds = predict(model, x_grid, timesteps, dt, device)
        ref = solver_data[start:end]
        results[phase_name] = rmse(preds, ref)

    results["overall"] = rmse(
        predict(model, x_grid, np.arange(len(solver_data)), dt, device),
        solver_data,
    )

    return results

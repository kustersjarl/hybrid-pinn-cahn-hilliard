import json
from pathlib import Path

import torch


def save_checkpoint(model, config):

    name = config["general"]["name"]
    config_path = Path(config["path"]["experiments"]) / f"{name}_config.json"
    save_path = Path(config["path"]["models"]) / f"{name}.pt"
    # maybe some extra save letters ?
    save_path.parent.mkdir(
        parents=True, exist_ok=True
    )  # should this be just for the final model, or for experiments - or refactor later into a experiments check
    config_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)


def load_checkpoint(model, config, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = Path(config["path"]["models"]) / f"{config['general']['name']}.pt"
    if save_path.exists():
        print(f"Loaded cached model from {save_path}")
        state_dict = torch.load(save_path, map_location=device)
        return model.load_state_dict(state_dict)

    return None  # no saved checkpoint exists

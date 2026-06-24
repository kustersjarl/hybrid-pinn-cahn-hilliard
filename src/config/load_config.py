### PLACEHOLDER TILL WE CAN TRAIN AND OPTIMIZE

import tomllib
from pathlib import Path

import numpy as np

REQUIRED_KEYS = {
    "general": ["seed", "name"],
    "physics": ["L_factor", "T", "kappa", "noise", "c0", "N", "M"],
    "architecture": ["hidden_layers", "k_features", "neurons", "output", "activation"],
    "training": ["epochs", "lr"],
    "loss_weights": ["data", "pde", "bc", "ic"],
    "snapshots": ["times"],
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override wins on conflicts."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _validate(config: dict):
    """Check that all required sections and keys are present."""
    missing = []
    for section, keys in REQUIRED_KEYS.items():
        if section not in config:
            missing.append(section)
            continue
        for key in keys:
            if key not in config[section]:
                missing.append(f"{section}.{key}")
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")


def _compute_derived(config: dict):
    """Compute values that are derived from config parameters."""
    physics = config["physics"]
    physics["L"] = physics["L_factor"] * np.pi  # is this exact ?


def load_config(
    config_path: str | Path = "config.toml",
    local_path: str | Path = "local.toml",
) -> dict:
    config_path = Path(config_path)
    local_path = Path(local_path)

    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    if local_path.exists():
        with open(local_path, "rb") as f:
            local = tomllib.load(f)
        config = _deep_merge(config, local)

    _validate(config)
    _compute_derived(config)

    return config

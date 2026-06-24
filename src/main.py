import time

import torch

from src.config.load_config import load_config
from src.pinn.checkpoint import load_checkpoint, save_checkpoint
from src.pinn.data_prep import prep_training_data
from src.pinn.model import PINN
from src.pinn.train import train
from src.solver.snapshots import extract_snapshots
from src.solver.solver import solve

# load config
config = load_config()
torch.manual_seed(config["general"]["seed"])
# load computing to gpu if possible
device = torch.device(
    config["general"]["device"] if torch.cuda.is_available() else "cpu"
)
print(f"Using device: {device}")

# generate solver data and extract snapshots
solver_data = solve(config)
extract_snapshots(solver_data, config)

# load model and move to device
model = PINN(config)
model.to(device)

# if we have a model no need to retrain
loaded = load_checkpoint(model, config)
print(f"---------- {config['general']['name']} model -----")
if loaded is None:
    print("No checkpoint found — training from scratch")
    data = prep_training_data(config)
    # train
    start = time.time()
    train(model, data, config)

    save_checkpoint(model, config)
    elapsed = time.time() - start
    print(f"Training completed in {elapsed:.1f}s")


else:
    print("Model loaded from checkpoint — skipping training")

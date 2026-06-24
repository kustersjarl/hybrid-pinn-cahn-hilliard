import torch

from src.pinn.data_prep import bc_points, interior_points
from src.pinn.early_stopping import EarlyStopping
from src.pinn.loss import loss


def train(model, data, config, experiment=False):
    """training loop for pinn model, only returns the history and stop info when we are running experiments"""
    train_config = config["training"]
    physics = config["physics"]
    collocation = config["collocation-points"]
    optimizer = torch.optim.Adam(model.parameters(), lr=train_config["lr"])
    device = config["general"]["device"]
    schedule_flag = train_config["scheduler"]
    stopping_flag = train_config["early_stopping"]

    if experiment:
        history = {
            "epoch": [],  # logged every N
            "loss_total": [],
            "loss_pde": [],
            "loss_ic": [],
            "loss_bc": [],
            "loss_data": [],
        }

        stop_info = {
            "stopped_epoch": None,
            "best_epoch": None,
            "hit_cap": True,
        }

    if schedule_flag:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, train_config["sch_step"], train_config["gamma"]
        )

    if stopping_flag:
        early_stopping = EarlyStopping(
            train_config["patience"], train_config["min_delta"]
        )

    for epoch in range(train_config["epochs"]):
        optimizer.zero_grad()

        # Resample collocation points each epoch (optional but helps generalisation)
        x_col, t_col = interior_points(
            physics["L"], physics["T"], collocation["interior_points"], device
        )
        t_bc = bc_points(physics["T"], collocation["boundary_condition"], device)

        # update data dict
        data["x_col"] = x_col
        data["t_bc"] = t_bc
        data["t_col"] = t_col

        total_loss, ls_pde, ls_ic, ls_bc, ls_data = loss(model, data, config)

        total_loss.backward()
        optimizer.step()

        if schedule_flag:
            scheduler.step()  # type: ignore

        if stopping_flag:
            early_stopping(total_loss, model, epoch)  # type: ignore
            if early_stopping.early_stop:  # type: ignore
                print(
                    f"Early stopping at epoch: {epoch + 1}, Loss: {early_stopping.best_score}"  # type: ignore
                )
                break

        if (epoch + 1) % 50 == 0:  # smaller for loss logging
            print(f"Epoch {epoch + 1}, Loss: {total_loss.item():.6f}")
            print(
                f"PDE: {ls_pde.item():.6f}, IC: {ls_ic.item():.6f}, BC: {ls_bc.item():.6f}, DATA: {ls_data.item():.6f}"
            )
            # let's store the data
            if experiment:
                history["epoch"].append(epoch)
                history["loss_total"].append(total_loss.item())
                history["loss_pde"].append(ls_pde.item())
                history["loss_ic"].append(ls_ic.item())
                history["loss_bc"].append(ls_bc.item())
                history["loss_data"].append(ls_data.item())

    # after loop ends (early stop or max epochs), restore best model
    if stopping_flag:
        early_stopping.load_best_model(model)  # type: ignore

    if experiment:
        if stopping_flag and early_stopping.early_stop:
            stop_info["hit_cap"] = False
            stop_info["best_epoch"] = early_stopping.best_epoch
        stop_info["stopped_epoch"] = epoch
        return history, stop_info  # type: ignore

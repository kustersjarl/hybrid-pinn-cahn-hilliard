import torch


def encoding(k, L, x):
    # k = 1, 2, ..., 20 -> 40 features (sin + cos for each k)
    k_modes = torch.arange(
        1,
        k + 1,
        device=x.device,
    ).float()  # shape (20,) hard coded for now
    arg = 2 * torch.pi * k_modes * x / L  # x broadcasts: (..., 1) * (20,) -> (..., 20)
    return torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1)  # (..., 40)

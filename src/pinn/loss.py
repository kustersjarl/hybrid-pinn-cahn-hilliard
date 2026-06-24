import torch


def gradients(u, x, order=1):
    """
    calculate partial differential with autograd, helper function to get higher order differentials"""
    grad = u
    for _ in range(order):
        grad = torch.autograd.grad(
            grad,
            x,
            grad_outputs=torch.ones_like(grad),
            create_graph=True,
            retain_graph=True,
        )[0]  # only report gradient
    return grad


def pde_residual(model, x, t, M, kappa):
    """
    x: (N, 1) spatial coordinate, requires_grad=True
    t: (N, 1) time coordinate, requires_grad=True
    """
    # Forward pass
    output = model(x, t)

    c = output[:, 0:1]
    mu = output[:, 1:2]

    # Derivatives of c
    dc_dt = gradients(c, t, order=1)
    # dc_dx = gradients(c, x, order=1)
    d2c_dx2 = gradients(c, x, order=2)

    # Derivatives of mu
    d2mu_dx2 = gradients(mu, x, order=2)

    # f'(c) for Cahn-Hilliard: f(c) = c^2(1-c)^2, so f'(c) = 2c(1-c)(1-2c)
    f_prime_c = 2 * c * (1 - c) * (1 - 2 * c)

    # Residuals
    r1 = dc_dt - M * d2mu_dx2
    r2 = mu - f_prime_c + kappa * d2c_dx2

    return r1, r2


def loss_pde(model, x_col, t_col, M, kappa):
    """PDE residual loss at interior collocation points."""
    r1, r2 = pde_residual(model, x_col, t_col, M, kappa)
    return torch.mean(r1**2) + torch.mean(r2**2)


def loss_ic(model, x_ic, c0_true):
    """
    Initial condition loss: c(x, 0) = c0(x).
    x_ic: (N, 1) spatial points, requires_grad not needed here
    c0_true: (N, 1) known initial profile
    """
    t_zero = torch.zeros_like(x_ic)
    output = model(x_ic, t_zero)
    c_pred = output[:, 0:1]
    return torch.mean((c_pred - c0_true) ** 2)


def loss_bc(model, t_bc, L):
    """
    Periodic BC loss: enforce periodicity on c, mu, and their x-derivatives.
    t_bc: (N, 1) time points, requires_grad=True
    """
    # Left boundary: x = 0
    x_left = torch.zeros_like(t_bc).requires_grad_(True)
    # Right boundary: x = L
    x_right = (L * torch.ones_like(t_bc)).requires_grad_(True)

    # Forward pass at both boundaries
    out_left = model(x_left, t_bc)
    out_right = model(x_right, t_bc)

    c_left, mu_left = out_left[:, 0:1], out_left[:, 1:2]
    c_right, mu_right = out_right[:, 0:1], out_right[:, 1:2]

    # c(0,t) = c(L,t) and mu(0,t) = mu(L,t)
    loss = torch.mean((c_left - c_right) ** 2)
    loss += torch.mean((mu_left - mu_right) ** 2)

    # dc/dx(0,t) = dc/dx(L,t)
    dc_dx_left = gradients(c_left, x_left, order=1)
    dc_dx_right = gradients(c_right, x_right, order=1)
    loss += torch.mean((dc_dx_left - dc_dx_right) ** 2)

    # dmu/dx(0,t) = dmu/dx(L,t)
    dmu_dx_left = gradients(mu_left, x_left, order=1)
    dmu_dx_right = gradients(mu_right, x_right, order=1)
    loss += torch.mean((dmu_dx_left - dmu_dx_right) ** 2)

    return loss


def loss_data(model, x_data, t_data, c_data):
    output = model(x_data, t_data)
    c_pred = output[:, 0:1]
    return torch.mean((c_pred - c_data) ** 2)


def loss(model, data, config):
    """Total weighted loss."""
    weights = config["loss_weights"]
    ls_pde = loss_pde(
        model,
        data["x_col"],
        data["t_col"],
        config["physics"]["M"],
        config["physics"]["kappa"],
    )
    ls_ic = loss_ic(model, data["x_ic"], data["c0_true"])
    ls_bc = loss_bc(model, data["t_bc"], config["physics"]["L"])  # need to resample ?
    total = weights["pde"] * ls_pde + weights["ic"] * ls_ic + weights["bc"] * ls_bc
    if "x_data" in data:
        ls_data = loss_data(model, data["x_data"], data["t_data"], data["c_data"])
        ls_data = weights["data"] * ls_data
        total += ls_data
    else:
        ls_data = torch.tensor(0.0)
    return (
        total,
        weights["pde"] * ls_pde,
        weights["ic"] * ls_ic,
        weights["bc"] * ls_bc,
        ls_data,
    )

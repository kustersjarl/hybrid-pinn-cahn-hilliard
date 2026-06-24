import torch
import torch.nn as nn

from src.pinn.fourier_features import encoding

ACTIVATIONS = {
    "tanh": torch.tanh,
    "sin": torch.sin,
    "relu": torch.relu,
    "sigmoid": torch.sigmoid,
    "gelu": torch.nn.functional.gelu,
}  # extendable


class PINN(nn.Module):
    def __init__(self, config):
        super(PINN, self).__init__()
        arch = config["architecture"]
        physics = config["physics"]
        self.activation = ACTIVATIONS[arch["activation"]]
        self.L = physics["L"]
        self.T = physics["T"]
        self.k = arch["k_features"]
        # self.input_dim = (
        #     2 * self.k + 1 if self.k > 0 else 2
        # )  # 2 for vanilla pinn, 2k+1 for hybrid
        # change to admit both fourier and raw x
        self.include_raw_x = arch.get("include_raw_x", False)
        if self.k > 0 and self.include_raw_x:
            self.input_dim = 2 * self.k + 2  # fourier + x_norm + t_norm
        elif self.k > 0:
            self.input_dim = 2 * self.k + 1  # fourier + t_norm
        else:
            self.input_dim = 2  # x_norm + t_norm

        # build network
        self.network = self.build_network(arch)

    def build_network(self, arch: dict):
        num_layers = arch["hidden_layers"]
        neurons = arch["neurons"]
        output = arch["output"]
        layers = []
        layers.append(nn.Linear(self.input_dim, neurons))  # input layer
        for _ in range(num_layers - 1):  # other hidden layers
            layers.append(nn.Linear(neurons, neurons))
        layers.append(nn.Linear(neurons, output))  # output layer
        return nn.ModuleList(layers)

    def normalize(self, x, t):
        x_normalized = 2 * x / self.L - 1
        t_normalized = 2 * t / self.T - 1
        return x_normalized, t_normalized

    def forward(self, x, t):
        x_norm, t_norm = self.normalize(x, t)
        if (
            self.input_dim > 2
        ):  # only if we have features, always more input dim then 2 in that case
            fourier = encoding(self.k, self.L, x)  # use raw x, not normalized
            if self.include_raw_x:
                inputs = torch.cat([fourier, x_norm, t_norm], dim=-1)
            else:
                inputs = torch.cat([fourier, t_norm], dim=-1)  # (..., 41)
        else:
            inputs = torch.cat([x_norm, t_norm], dim=-1)

        # pass through network
        h = self.activation(self.network[0](inputs))  # only input layer
        for layer in self.network[1:-1]:  # only hidden layers
            h = self.activation(layer(h))
        return self.network[-1](h)  # output layer

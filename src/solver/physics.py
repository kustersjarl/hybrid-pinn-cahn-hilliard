import numpy as np


def fc(c):
    """
    Bulk free energy density (double-well potential).
    """
    return c**2 * (1 - c) ** 2


def derivative_fc(c):
    """
    Derivative of the bulk free energy density with respect to c.
    """
    return 2 * c * (1 - c) * (1 - 2 * c)


def domain_grid(N, L):

    x = np.linspace(0, L, N, endpoint=False)
    return x


def wavenumbers(N, dx):
    """
    Compute the discrete wavenumber array for a periodic FFT grid.

    """
    k = np.fft.fftfreq(N, d=dx) * 2 * np.pi
    return k


def initial_condition(c0, noise, x, L):
    """
    Sinusoidal perturbation around mean concentration.

    """
    return c0 + noise * (np.sin(2 * np.pi * x / L))


def dealiasing(k):
    """
    Build a spectral dealiasing mask using the 2/3 rule.

    """
    # Retain only modes with |k| < (2/3) k_max to avoid aliasing
    cut = k.max() * 2 / 3
    return np.abs(k) < cut

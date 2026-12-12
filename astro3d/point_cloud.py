"""Particles (e.g. SPH) to a regular grid, which can then be sliced like grid data."""

import numpy as np

from ._fortran import fmodule

__all__ = ['particles_to_grid']


def particles_to_grid(x, y, z, h, fields=None, n=256, bounds=None, sigma_factor=0.5, n_sigma=3):
    """Deposit particles onto a regular grid: density and density-weighted fields.

    Each particle is spread out as a 3D Gaussian with width
    `sigma = sigma_factor * h` (at least one grid cell), normalized to 1.
    The density is the sum of all Gaussians (i.e. the number density of the
    particles; multiply a field by the particle masses to get a mass
    density). For each of the `fields` (e.g. a Mach number), the
    density-weighted mean is computed, which can be used to color the
    print (see `process(color_data=...)`).

    Parameters
    ----------
    x, y, z : array
        positions of the particles
    h : array
        smoothing lengths of the particles
    fields : dict, optional
        `{name: values}` of fields to average, each with one value per particle
    n : int, optional
        number of grid points along the longest side of `bounds`, by default
        256. The grid spacing is the same in all directions.
    bounds : list, optional
        `[(x0, x1), (y0, y1), (z0, z1)]`, by default the range of the particles
    sigma_factor : float, optional
        Gaussian width in units of `h`, by default 0.5
    n_sigma : int, optional
        the Gaussians are cut off after `n_sigma` widths, by default 3

    Returns
    -------
    grid : tuple
        the grid `(xg, yg, zg)`
    density : numpy.ndarray
        the density on the grid, shape `(len(xg), len(yg), len(zg))`, float32
    means : dict
        `{name: mean}` the density-weighted mean of each field on the grid.
        Empty cells get the mean over all particles (density-weighted), so
        that interpolating near the edges does not drift.
    """
    pos = [np.asarray(a, dtype=float) for a in (x, y, z)]
    h = np.asarray(h, dtype=float)
    fields = {} if fields is None else {k: np.asarray(v, dtype=float) for k, v in fields.items()}
    if bounds is None:
        bounds = [(a.min(), a.max()) for a in pos]

    dx = max(b1 - b0 for b0, b1 in bounds) / (n - 1)
    grid = tuple(np.linspace(b0, b1, int(round((b1 - b0) / dx)) + 1) for b0, b1 in bounds)

    sigma = np.maximum(sigma_factor * h, dx)
    # fmodule.point_cloud normalizes each Gaussian with 1 / (sqrt(2 pi) sigma),
    # times 1 / (2 pi sigma^2) gives the 3D normalization
    w = 1 / (2 * np.pi * sigma**2)
    weights = np.column_stack([w] + [w * v for v in fields.values()])

    image = fmodule.point_cloud(*grid, *pos, sigma, n_sigma, weights=weights, ncol=weights.shape[1])
    density = image[..., 0]

    means = {}
    filled = density > 0
    for i, (name, values) in enumerate(fields.items()):
        mean = np.full(density.shape, np.average(values, weights=w), dtype=np.float32)
        mean[filled] = image[..., i + 1][filled] / density[filled]
        means[name] = mean
    return grid, density.astype(np.float32), means

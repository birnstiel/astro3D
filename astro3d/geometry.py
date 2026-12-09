"""Helpers for coordinate ranges and print dimensions."""
from types import SimpleNamespace

import numpy as np


def get_cartesian_ranges(r, theta, phi):
    """
    get the ranges of the cartesian coordinates for a given spherical grid.

    Parameters
    ----------
    r : array
        radial grid
    theta : array
        theta grid
    phi : array
        phi grid

    Returns
    -------
    x_range, y_range, z_range
        the ranges of the grid in cartesian coordinates
    """
    X = (r[:, None, None] * np.cos(phi)[None, None, :]
         * np.sin(theta)[None, :, None])
    xmax = X.max()
    xmin = X.min()
    x_range = xmax - xmin
    del X

    Y = r[:, None, None] * \
        np.sin(phi)[None, None, :] * np.sin(theta)[None, :, None]
    ymax = Y.max()
    ymin = Y.min()
    y_range = ymax - ymin
    del Y

    Z = r[:, None, None] * np.cos(theta)[None, :, None]
    zmax = Z.max()
    zmin = Z.min()
    z_range = zmax - zmin
    del Z

    return SimpleNamespace(
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        zmin=zmin,
        zmax=zmax,
        x_range=x_range,
        y_range=y_range,
        z_range=z_range)


def get_width_depth_height(x_range, y_range, z_range, width=None, depth=None, height=None):
    """
    Calculate the width, depth, and height of a 3D object given one of the dimensions and the ranges in each direction.
    Parameters:
    x_range (float): The range in the x-direction.
    y_range (float): The range in the y-direction.
    z_range (float): The range in the z-direction.
    width (float, optional): The width of the object. Default is None.
    depth (float, optional): The depth of the object. Default is None.
    height (float, optional): The height of the object. Default is None.
    Returns:
    tuple: A tuple containing the width, depth, and height of the object.
    Raises:
    ValueError: If not exactly one of width, depth, or height is provided.
    """

    # this should be the total length of the printed cube in cm in x-direction.
    if np.sum(np.array([width, depth, height]) != None) != 1:
        raise ValueError(
            'exactly one of width, depth, or height needs to be given')

    if width is not None:
        depth = width / x_range * y_range
        height = width / x_range * z_range
    elif depth is not None:
        width = depth / y_range * x_range
        height = depth / y_range * z_range
    elif height is not None:
        width = height / z_range * x_range
        depth = height / z_range * y_range

    return width, depth, height

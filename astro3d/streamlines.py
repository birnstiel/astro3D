"""Computing streamlines (field lines) of a 3D vector field."""

import numpy as np
from scipy.interpolate import interpn


def rkstep(x, y, z, vel, p, ds):
    """takes a runge-kutta step

    Parameters
    ----------
    x : array
        regular x grid, shape=(nx)
    y : array
        regular y grid, shape=(ny)
    z : array
        regular z grid, shape=(nz)
    vel : array
        velocity/vector field, shape = (nx, ny, nz, 3)
    p : array
        starting point, shape = (3)
    ds : float
        length of the step

    Returns
    -------
    array
        next position, shape=(3)
    """
    pdot0 = interpn((x, y, z), vel, p, bounds_error=False, fill_value=0.0)[0]

    v = np.sqrt(sum(pdot0**2))
    if (v == 0.0):
        return p

    dt = ds / v

    pdot1 = interpn((x, y, z), vel, p + dt / 2.0 * pdot0,
                    bounds_error=False, fill_value=0.0)[0]

    v = np.sqrt(sum(pdot1**2))
    if (v == 0.0):
        return p

    # update the position
    dt = ds / v
    p = p + dt * pdot1
    return p


def streamline(x, y, z, vel, p, length=1.0, n_steps=50):
    """computed a streamline from point p

    Parameters
    ----------
    x : array
        regular x grid, shape = (nx)
    y : array
        regular y grid, shape = (ny)
    z : array
        regular z grid, shape = (nz)
    vel : array
        vector field, shape = (nx, ny, nz, 3)
    p : array
        initial position, shape (3)
    length : float, optional
        approximate path length, by default 1.0
    n_steps : int, optional
        number of steps along the path, by default 50

    Returns
    -------
    array
        the path strating at p, shape = (nsteps, 3)
    """
    path = p * np.ones([n_steps, 3])

    ds = length / n_steps

    # go forward one length

    for i in range(2, n_steps):
        path[i, :] = rkstep(x, y, z, vel, path[i - 1, :], ds)

    return path

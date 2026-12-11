"""Interactive 3D view of an image stack in the browser (WebGL2).

The stack is averaged into cells of about `cell` mm: each cell stores the mean
color of its filled (non-empty) voxels and its filling fraction. This volume is
embedded (gzip + base64) into a single HTML page, which renders it by ray
marching: front to back, every filled voxel emits its color and absorbs light,
like `IStack.show_view`, but with an absorption per length, so that the
different voxel sizes along x, y, and z do not matter.

Usually this is used via `IStack.show_3d` or the command line
(`astro3d view STACK_DIR`).
"""
import base64
import gzip
import html
import json
import os
import tempfile
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from .colors import pack_colors

__all__ = ['stack_volume', 'Viewer3D']


def stack_volume(imgs, voxel_size, empty_colors, cell=0.25):
    """Average an image stack into cells of about `cell` mm.

    Parameters
    ----------
    imgs : array
        the `(nx, ny, nz, 3)` uint8 image stack, e.g. `IStack.imgs`
    voxel_size : array
        size of a voxel `(dx, dy, dz)` in cm
    empty_colors : array
        the colors (RGB) of empty (transparent) voxels, shape `(n, 3)`
    cell : float, optional
        approximate size of the cells in mm, by default 0.25

    Returns
    -------
    vol : numpy.ndarray
        uint8 array of shape `(Nz, Ny, Nx, 4)` (x is the fastest axis, as for a
        3D texture): rgb = mean color of the filled voxels, alpha =
        sqrt(filling fraction) * 255. The square root keeps small filling
        fractions (sparse colors) accurate.
    size : numpy.ndarray
        size of the volume `(x, y, z)` in cm
    """
    voxel_size = np.asarray(voxel_size, dtype=float)
    shape = np.array(imgs.shape[:3])
    block = np.clip(np.round(cell / (10 * voxel_size)).astype(int), 1, shape)
    nx, ny, nz = shape // block
    bx, by, bz = block
    empty_codes = pack_colors(np.array(empty_colors, ndmin=2))

    fill = np.zeros((nx, ny, nz))
    rgb = np.zeros((nx, ny, nz, 3))

    # one cell layer per thread, numpy releases the GIL
    def average(k):
        chunk = imgs[:nx * bx, :ny * by, k * bz:(k + 1) * bz]
        filled = ~np.isin(pack_colors(chunk), empty_codes)
        f = filled.reshape(nx, bx, ny, by, bz).sum((1, 3, 4))
        c = (chunk * filled[..., None]).reshape(nx, bx, ny, by, bz, 3).sum((1, 3, 4))
        fill[:, :, k] = f / (bx * by * bz)
        rgb[:, :, k] = c / np.maximum(f, 1)[..., None]

    with ThreadPoolExecutor() as pool:
        list(pool.map(average, range(nz)))

    # empty cells get the mean color of their filled neighbors, so that the
    # (linear) interpolation in the browser does not darken the edges
    weight = uniform_filter(fill, 3)
    near = np.stack([uniform_filter(rgb[..., i] * fill, 3) for i in range(3)], -1)
    near /= np.maximum(weight, 1e-12)[..., None]
    rgb = np.where((fill == 0)[..., None], near, rgb)

    vol = np.empty((nz, ny, nx, 4), dtype=np.uint8)
    vol[..., :3] = np.clip(np.round(rgb), 0, 255).transpose(2, 1, 0, 3)
    vol[..., 3] = np.round(255 * np.sqrt(fill)).transpose(2, 1, 0)
    size = block * np.array([nx, ny, nz]) * voxel_size
    return vol, size


class Viewer3D:
    """An interactive 3D view of a stack: a self-contained HTML page.

    In Jupyter (and in the documentation), it is shown inline. Use `save` to
    write the page to a file, or `open` to open it in the web browser.

    Parameters
    ----------
    vol, size : numpy.ndarray
        the volume and its size in cm, see `stack_volume`
    voxel_size : array
        size of a voxel `(dx, dy, dz)` in cm: one optical depth (the opacity
        slider) is given in units of their geometric mean
    title : str, optional
        title of the page
    bg : array, optional
        initial background color (RGB), by default black
    height : int, optional
        height of the inline view in pixels, by default 500
    """

    def __init__(self, vol, size, voxel_size, title='astro3d stack', bg=(0, 0, 0), height=500):
        data = base64.b64encode(gzip.compress(vol.tobytes(), 6)).decode()
        meta = dict(shape=list(vol.shape[:3][::-1]), size=[float(s) for s in size], title=title,
                    bg=[int(v) for v in bg], voxel=float(np.cbrt(np.prod(voxel_size))))
        template = resources.files('astro3d').joinpath('viewer.html').read_text()
        self.html = (template.replace('__TITLE__', html.escape(title))
                     .replace('__META__', json.dumps(meta)).replace('__DATA__', data))
        self.height = height

    def save(self, path):
        """Write the viewer to the HTML file `path` and return its path."""
        path = Path(path)
        path.write_text(self.html)
        return path

    def open(self, path=None):
        """Open the viewer in the web browser (saved to `path`, or a temporary file)."""
        if path is None:
            fd, path = tempfile.mkstemp(suffix='.html', prefix='astro3d_')
            os.close(fd)
        path = self.save(path).resolve()
        webbrowser.open(path.as_uri())
        return path

    def _repr_html_(self):
        return (f'<iframe srcdoc="{html.escape(self.html, quote=True)}" width="100%" '
                f'height="{self.height}" style="border: none;"></iframe>')

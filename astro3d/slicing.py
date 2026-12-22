"""Slicing a 3D data set into dithered image layers for printing (`process` and its building blocks)."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import copy
import imageio
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker, gridspec
from matplotlib.colors import LogNorm, Normalize, to_rgb
from tqdm.auto import tqdm

from ._fortran import fmodule
from .geometry import printer_grid
from .colors import material_palette, material_recipe, printable_cmap, dither_to_materials, srgb_to_linear


def normalize(data, norm):
    """Apply `norm` to `data` and return a plain array in 0 ... 1, NaN is replaced by 0.

    For the common cases (`Normalize` and `LogNorm` with fixed limits and
    `clip=True`) this computes the result directly with numpy, which is
    faster than matplotlib's masked-array machinery and releases the GIL.
    Any other norm is applied by matplotlib, and the result is clipped to
    0 ... 1 (a norm without `clip=True` gives values outside, which the
    dithering cannot reproduce: the excess spreads over the whole layer).
    """
    if type(norm) in (Normalize, LogNorm) and norm.clip and norm.scaled():
        lo, hi = norm.vmin, norm.vmax
        out = np.clip(data, lo, hi)
        if type(norm) is LogNorm:
            np.log10(out, out=out)
            lo, hi = np.log10(lo), np.log10(hi)
        out -= lo
        out /= hi - lo
    else:
        out = np.ma.filled(norm(data), np.nan).astype(float)
        np.clip(out, 0.0, 1.0, out=out)
    out[np.isnan(out)] = 0.0
    return out


def density2color(iz, z2, f_interp, coords, norm, path, levels=None, sigmas=None, clip=None):
    """    Compute the color density of one slice of the data (index `iz` within the new z-grid `z2`).

    There are two methods:

    A) a direct mapping of `normalized density -> color density`. No
       keywords need to be given to use this method.
    B) volumetric contours, where the color density is a Gaussian around
       given values of the normalized density. Several regions in density
       space can be highlighted, each is defined by its entry in

       - `levels`: the position in normalized density (i.e. after `norm` is
         applied to the density) where this color is applied
       - `sigmas`: the width of the Gaussian region in normalized density.
         If a value is negative, method A is used for just that color.

    With several fields (`f_interp` and `norm` are lists), method A is used for
    each field: the color density has one channel per field (method D of `makeslice`).

    The normalized density is `norm(density)`, which should map the density
    to [0 ... 1]. To do the inverse, for example to compute which density
    corresponds to a normalized value of 0.4, use the inverse of the norm:
    `rho = norm.inverse(0.4)` or `rho = norm.inverse([0.4, 0.6]).data` for
    an array.

    The coordinates and interpolation function are used like this::

        _x, _y, _ = coords             # only x and y are used
        # all points of the layer at height z2[iz] as (N, 3) array
        coords2 = np.array(np.meshgrid(_x, _y, z2[iz])).squeeze().reshape(3, -1).T
        new_layer = f_interp(coords2).reshape(len(_y), len(_x))

    Parameters
    ----------
    iz : int
        slice index within `z2`
    z2 : array
        the new vertical coordinate array
    f_interp : callable | list of callables
        the interpolation function taking the coordinates as a `(N, 3)` array (N points),
        or one function per field
    coords : tuple
        the new grid `(x2, y2, z2)`, only `x2` and `y2` are used
    norm : callable | list of callables
        the normalization function that maps density to 0...1 (one per field,
        or one for all)
    path : str | Path | None
        the folder into which to store the image, if None, don't write it out
    levels : array, optional
        array of `N_colors` floats that define the normalized density of each color
    sigmas : array, optional
        array of `N_colors` floats that describe the width in normalized density
    clip : array, optional
        method B: after how many sigmas to clip the color density.
        Method A: if of length 2, use those entries as lower and upper clip value
        of the normalized density.

    Returns
    -------
    numpy.ndarray
        normalized color density (0.0 ... 1.0), i.e. how much color should be
        printed where, of shape `(ny, nx, N_colors)` for method B and
        `(ny, nx, N_fields)` for several fields
    """

    if path is not None:
        path = Path(path)

    # update coordinates - only last entry changes
    _x, _y, _ = coords
    coords2 = np.array(np.meshgrid(_x, _y, z2[iz])).squeeze().reshape(3, -1).T

    if not callable(f_interp):
        # several fields: method A for each field, one channel per field
        if levels is not None:
            raise ValueError('several fields (a list of `f_interp`) cannot be combined with `levels`')
        norms = list(norm) if isinstance(norm, (list, tuple)) else [norm] * len(f_interp)
        if len(norms) != len(f_interp):
            raise ValueError(f'{len(f_interp)} fields, but {len(norms)} norms')
        color_density = np.stack([normalize(f(coords2).reshape(len(_y), len(_x)), n)
                                  for f, n in zip(f_interp, norms)], axis=-1)
        if clip is not None:
            if np.size(clip) != 2:
                raise ValueError('with several fields, `clip` needs to be (lower, upper)')
            color_density.clip(min=clip[0], max=clip[1], out=color_density)
        return color_density

    # interpolate: note that we transpose as this is how the image will be safed
    new_layer = f_interp(coords2).reshape(len(_y), len(_x))

    # normalize data
    layer_norm = normalize(new_layer, norm)

    if levels is None:
        # method A: clip the normalized density to [clip[0], clip[1]] if wanted
        if clip is not None:
            if np.size(clip) != 2:
                raise ValueError('without `levels`, `clip` needs to be (lower, upper)')
            layer_norm.clip(min=clip[0], max=clip[1], out=layer_norm)

        # we are not using the levels, but the density directly
        color_density = layer_norm
    else:
        # method B: `clip` is the number of sigmas after which the color is cut off
        sigmas = np.array(sigmas, ndmin=1)
        clip = np.inf if clip is None else np.array(clip)

        # compute the different density contours (but exclude 0.0 which should never be colored)
        dist_sq = (np.array(levels)[None, None, :] -
                   layer_norm[..., None])**2 / (2 * sigmas**2)
        dist_sq[layer_norm == 0.0] = np.inf
        too_far = (np.array(levels)[None, None, :] - layer_norm[..., None])**2 > (clip * sigmas)**2
        dist_sq[too_far] = np.inf
        color_density = 1. / (1 + dist_sq)

        # the negative sigmas will be replaced with method A)
        color_density[:, :, np.array(sigmas) < 0] = layer_norm[..., None]

    return color_density


def approx_view(data, Lx, fill=1.0, norm=None):
    """Approximate the view from three sides

    Parameters
    ----------
    data : np.ndarray
        the 3D data to vizalize
    Lx : float
        length in cm in x-dimension
    fill : float, optional
        filling factor to reduce opacity, by default 1.0
    norm : normalization, optional
        if it is not None, this norm will be applied to the data, by default None

    Returns
    -------
    f, ax
        figure and axes of the plot
    """

    if norm is not None:
        data = norm(data.ravel()).reshape(data.shape)

    xi = np.arange(data.shape[0] + 1) - 0.5
    yi = np.arange(data.shape[1] + 1) - 0.5
    zi = np.arange(data.shape[2] + 1) - 0.5

    # we needed something like 7-10 layers to become optically thick
    # so we estimate the length to optical depth of 1 with 7 * dx
    dpi_x = 600
    dx = 2.54 / dpi_x
    L_tau = 7 * dx
    Ly = Lx / data.shape[0] * data.shape[1]
    Lz = Lx / data.shape[0] * data.shape[2]

    est_yz = data.sum(0) / data.shape[0] * Lx / L_tau
    est_xz = data.sum(1) / data.shape[1] * Ly / L_tau
    est_xy = data.sum(2) / data.shape[2] * Lz / L_tau

    f = plt.figure(figsize=(
        6 * (1 + data.shape[2] / data.shape[1]),
        6 * (1 + data.shape[2] / data.shape[0])))

    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1, data.shape[2] / data.shape[1]],
        height_ratios=[1, data.shape[2] / data.shape[0]])

    gs.update(wspace=0.0, hspace=0.0)

    opts = dict(vmin=0, vmax=1 / fill, cmap='gray_r')

    ax1 = plt.subplot(gs[0, 0])
    ax1.pcolormesh(xi, yi, est_xy.T, **opts)
    ax1.set_aspect('equal')
    ax1.xaxis.set_ticks([])
    ax1.set_xlabel('z-axis')
    ax1.set_xlabel('y-axis')

    ax2 = plt.subplot(gs[0, 1])
    ax2.pcolormesh(zi, yi, np.rot90(est_yz.T, axes=(1, 0)), **opts)
    ax2.set_aspect('equal')
    ax2.set_ylabel('y-axis')

    ax2.xaxis.set_label_position('top')
    ax2.xaxis.tick_top()
    ax2.yaxis.set_label_position('right')
    ax2.yaxis.tick_right()

    ax3 = plt.subplot(gs[1, 0])
    ax3.pcolormesh(xi, zi, est_xz.T, **opts)
    ax3.set_aspect('equal')
    ax3.set_xlabel('x-axis')
    ax3.set_ylabel('z-axis')

    gs.update(wspace=0.0, hspace=0.0)

    return f, (ax1, ax2, ax3)


def add_streamlines(coords, z2, iz, layer_dithered, streamlines, radius=None):
    """adds streamlines to a dithered layer as a new material.

    Parameters
    ----------
    coords : tuple
        the coordinates (x, y, z) of the layer
    z2 : array
        the new
    iz : _type_
        _description_
    layer_dithered : array
        the `(nx, ny, n_material)`-sized material assignment for every pixel
        so that `layer_dithered[nx,ny, :] = [0,1,0] would mean that the second of three materials
        is assigned to pixel `(nx, ny)`.
    streamlines : list of arrays
        each element in the list is a `(n,3)` sized array with the 3D positions of `n` points of a streamline.
    radius : float, optional
        with of the streamline, by default 2.5

    Returns
    -------
    layer_dithered
        new layer_dithered that has now the streamlines as extra material
    """

    # begin adding streamlines ---
    _x, _y, _ = coords
    radius = radius or 2.5 * np.diff(_x)[0]
    mask = np.zeros([len(_y), len(_x)], dtype=bool)

    for line in streamlines:
        mask = mask | fmodule.mark_streamline(_x, _y, z2[iz], radius, line).T

    # clear other materials where the mask is true
    # and attach the streamlines as new material
    layer_dithered = np.where(mask[:, :, None], 0, layer_dithered)
    layer_dithered = np.concatenate(
        (layer_dithered, mask[:, :, None]), axis=-1)

    return layer_dithered


def layers2image(layer_dithered, path, iz, colors=None, f=None, bg=255):
    """Convert a (nx, ny, n_materials)-sized layer to an (nx, ny, 3)-sized image

    Parameters
    ----------
    layer_dithered : numpy.ndarray
        the assignments of materials: for each pixel (nx, ny), the
        assigment of materials, for example [0,1] assigns the second
        of two materials.
    path : str | path | None
        output path of the folder where the image files will be stored
        image will not be stored as file if it is `None`, just returned
    iz : integer
        running index that is appended to the file stem
    colors : list | array
        list (or array) or list of lists of RGB colors, by default grayscale will be used.
        for each material (in `n_materials`), either

        - a single color (and an entry of `[1]` in the `f` array), or
        - a list of colors (and mixing ratios in the `f` array) need to be given, or
        - print materials by letter (see `colors.material_recipe`): `'K'` is
          VeroBlack, `'CY'` a 50/50 mix of cyan and yellow, `'CCY'` 2:1, or a
          dict of fractions like `{'C': 0.6, 'M': 0.4}` (the entry in `f` is ignored).

        For example `colors = [[1,1,1], [[1, 0, 0], [0, 1, 0]]]`, and `f=[[1], [0.2, 0.8]]`
        will assign white to the first material and will dither the second material with 20%
        red and 80% green. `colors = ['K', 'CY']` prints the first material in black
        and the second in green (cyan and yellow voxels).
    f : list, optional
        mixing ratio for each color, see above

    bg : int | array, optional
        the background color (where no material is assigned), by default 255 (white)

    Returns
    -------
    np.ndarray
        `(nx, ny, 3)` sized image
    """
    # handle colors and f
    n_level = layer_dithered.shape[-1]
    if colors is None:
        colors = np.linspace(0.0, 1.0, n_level)[:, None] * np.ones(3)[None, :]
        colors = (255 * colors).astype(int)
    if f is None:
        f = np.ones(max(n_level, len(colors)))
    # material letters (e.g. 'CY') -> the colors of the materials and their fractions
    if any(isinstance(c, (str, dict)) for c in colors):
        colors, f = list(colors), list(f) + [1.0] * (len(colors) - len(f))
        for k, c in enumerate(colors):
            if isinstance(c, (str, dict)):
                colors[k], f[k] = material_recipe(c)

    # now replace the colors
    # 1. material index of each pixel: 0 = empty, k = k-th material.
    #    `dither_colors` assigns at most one material per pixel.
    index = np.zeros(layer_dithered.shape[:2], dtype=np.intp)
    for k in range(n_level):
        index += (k + 1) * (layer_dithered[:, :, k] > 0)

    # 2. palette: row 0 is the background, then one row per color of each
    #    material (a material can be a mix of several colors).
    #    `row[k]` is the first palette row of the k-th material.
    palette = [np.full(3, bg)]
    row = [0]
    for k in range(n_level):
        row += [len(palette)]
        if k < len(colors):
            palette += list(np.array(colors[k], ndmin=2))
        else:
            palette += [np.zeros(3)]  # no color given: black
    palette = np.array(palette).astype(np.uint8)

    # 3. palette row of each pixel. For a mix of colors, each pixel of that
    #    material randomly gets one of the colors with probabilities `f`.
    pal_index = np.take(row, index)
    for k in range(min(n_level, len(colors))):
        fk = np.array(f[k], ndmin=1)
        if len(fk) > 1:
            mask = index == k + 1
            choice = np.searchsorted(np.cumsum(fk), np.random.rand(mask.sum()))
            pal_index[mask] += np.minimum(choice, len(fk) - 1)

    # 4. look up the colors
    im = np.take(palette, pal_index, axis=0)

    # save as png
    if path is not None:
        imageio.imwrite(path / f'slice_{iz:04d}.png', im[::-1, :, :])

    return im


def makeslice(iz, z2, f_interp, coords, norm, path,
              levels=None, sigmas=None, fill=1.0,
              colors=None, f=None, bg=255, clip=None,
              streamlines=None, radius=None,
              f_color=None, color_norm=None, cmap='printable', materials=None):
    """    Compute one slice of the data (index `iz` within grid `z2`) and store it as
    a file `slice_{iz:04d}.png` in the folder `path`.

    The color density is computed with `density2color`, then dithered and
    converted to an image with `layers2image`.

    If `f_color` is given, a second scalar field sets the color instead
    (method C below).

    There are four methods:

    A) a direct mapping of `normalized density -> color density`. No
       keywords need to be given to use this method.
    B) volumetric contours, where the color density is a Gaussian around
       given values of the normalized density. Several regions in density
       space can be highlighted, each is defined by its entry in

       - `levels`: the position in normalized density (i.e. after `norm` is
         applied to the density) where this color is applied
       - `sigmas`: the width of the Gaussian region in normalized density.
         If a value is negative, method A is used for just that color.
       - `fill` (only in `makeslice`): the filling factors. If a normalized
         density is exactly equal to an entry in `levels`, the cell is always
         filled if its value in `fill` is 1, and with about 50% probability if
         it is 0.5. This makes the colored regions less opaque.
    C) density and color from two fields: the normalized density times `fill`
       is the filling fraction (how much material), and the second field
       (interpolated with `f_color`, normalized with `color_norm`) sets the
       color through the color map `cmap`. The layer is then dithered to the
       `materials` (see `colors.dither_to_materials`): each pixel is clear or
       one material, and the colors in between are mixed by dithering.
    D) several densities: each field (e.g. gas and two dust species) is printed in
       its own material: `f_interp` and `norm` are lists with one entry per field,
       `fill` and `colors` have one entry per field. The normalized density
       of field k times `fill[k]` is the fraction of voxels of material k. All
       fields are dithered together, each voxel gets at most one material: where
       the fields overlap, they share the voxels (as long as the fractions add
       up to at most 1, each keeps its fraction).

    The normalized density is `norm(density)`, which should map the density
    to [0 ... 1]. To do the inverse, for example to compute which density
    corresponds to a normalized value of 0.4, use the inverse of the norm:
    `rho = norm.inverse(0.4)` or `rho = norm.inverse([0.4, 0.6]).data` for
    an array.

    The coordinates and interpolation function are used like this::

        _x, _y, _ = coords             # only x and y are used
        # all points of the layer at height z2[iz] as (N, 3) array
        coords2 = np.array(np.meshgrid(_x, _y, z2[iz])).squeeze().reshape(3, -1).T
        new_layer = f_interp(coords2).reshape(len(_y), len(_x))

    Parameters
    ----------
    iz : int
        slice index within `z2`
    z2 : array
        the new vertical coordinate array
    f_interp : callable | list of callables
        the interpolation function taking the coordinates as a `(N, 3)` array
        (N points), or a list with one function per field
    coords : tuple
        the new grid `(x2, y2, z2)`, only `x2` and `y2` are used
    norm : callable | list of callables
        the normalization function that maps density to 0...1 (one per field,
        or one for all)
    path : str | Path | None
        the folder into which to store the image, if None, don't write it out
    levels : array, optional
        array of `N_colors` floats that define the normalized density of each color
    sigmas : array, optional
        array of `N_colors` floats that describe the width in normalized density
    fill : float | array, optional
        float or array of `N_colors` floats that describe the filling factor of each color
    colors : list (or list of lists) of colors, optional
        material mixing ratios: each density will be displayed as one color, but
        each color might be a mix of several materials, for example a 50/50 mix
        of VeroYellow and VeroCyan will give a dark green.

        After each density level is dithered (i.e. images that have no
        overlapping filled pixels), each density can be translated to a mix of
        materials to create material-mixed colors.

        Thus every component needs a list of colors, even if there is just one
        color. If fewer colors are given, the remaining components are not
        replaced.
    f : list, optional
        a list of mixing fractions for each color.

        - If `colors` is for example `[[VeroCyan]]`, then `f` should be
          `[[1.0]]`, which means that the entire first component is VeroCyan.
        - If `colors` is `[[VeroCyan, VeroMagenta], [VeroCyan]]`, `f` could be
          `[[0.2, 0.8], [1.0]]`, which means that the first component is 20%
          Cyan, 80% Magenta, and the second component is 100% Cyan.
    bg : int | array, optional
        the background color (where no material is assigned), by default 255 (white)
    clip : array, optional
        after how many sigmas to clip the color density, see `density2color`
    streamlines : list, optional
        list of arrays, each array is one streamline of shape `(N, 3)`, where
        `N` can be different for every streamline. Every row gives the x, y, z
        coordinates of a point on the streamline. The streamline color needs to
        be given as additional entry in `colors`.
    radius : float, optional
        radius of the streamlines in data space, defaults to a few cells (2.5 * delta x)
    f_color : callable, optional
        method C: the interpolation function of the field that sets the color,
        used like `f_interp`
    color_norm : callable, optional
        method C: normalization of the color field to 0 ... 1 (required)
    cmap : str | matplotlib.colors.Colormap, optional
        method C: the color map, by default `'printable'`: a perceptually
        uniform map of mixtures of the `materials` (see `colors.printable_cmap`),
        or any matplotlib color map (colors outside of the printable range are
        approximated)
    materials : str | list, optional
        method C: the print materials, see `colors.material_palette`. By
        default those of the color map (`'printable_CMYW'` -> `'CMYW'`),
        else `'CMY'`. `bg` is the color of the clear material, so it must not
        be one of them: with white (`'W'`), use e.g. `bg=0` (black).

    Returns
    -------
    layer_dithered : numpy.ndarray
        the dithered material assignment of shape `(ny, nx, n_materials)`
    im : numpy.ndarray
        the image of shape `(ny, nx, 3)`
    """
    if f_color is not None:
        if not callable(f_interp):
            raise ValueError('several fields cannot be combined with a color field (`f_color`)')
        if levels is not None or streamlines is not None:
            raise ValueError('`levels` and `streamlines` cannot be combined with a color field (`f_color`)')
        return _makeslice_color(iz, z2, f_interp, f_color, coords, norm, color_norm, path,
                                fill=fill, cmap=cmap, materials=materials, bg=bg)

    color_density = density2color(
        iz, z2, f_interp, coords, norm, path,
        levels=levels, sigmas=sigmas, clip=clip)

    # create the dithered images
    layer_dithered = fmodule.dither_colors(color_density * fill).astype(int)

    # add streamlines
    if streamlines is not None:
        layer_dithered = add_streamlines(
            coords, z2, iz, layer_dithered, streamlines, radius=radius)

    im = layers2image(layer_dithered, path, iz, colors=colors, f=f, bg=bg)

    return layer_dithered, im


def _interpolate_layer(f_interp, coords, z2, iz):
    """interpolate a field to the layer `iz`: an array of shape `(ny, nx)`"""
    _x, _y, _ = coords
    points = np.array(np.meshgrid(_x, _y, z2[iz])).squeeze().reshape(3, -1).T
    return f_interp(points).reshape(len(_y), len(_x))


def _cmap_materials(cmap, materials):
    """the print materials for a color map: those in the name of a printable
    map (`'printable_CMYW'` or `'printable_CMYW_r'` -> `'CMYW'`), else `'CMY'`.
    Given materials must contain those of the map, otherwise its colors with
    the missing materials could not be printed."""
    name = cmap if isinstance(cmap, str) else getattr(cmap, 'name', '')
    name = name[:-2] if name.endswith('_r') else name
    needed = name[len('printable_'):] if name.startswith('printable_') else ''
    needed = needed if needed and set(needed) <= set('CMYKW') else ''
    if materials is None:
        return needed or 'CMY'
    if isinstance(materials, str) and not set(needed) <= set(materials):
        raise ValueError(f'the color map {name!r} needs the materials {needed!r}, but `materials` '
                         f'is {materials!r}; leave out `materials` to use those of the color map')
    return materials


def _makeslice_color(iz, z2, f_interp, f_color, coords, norm, color_norm, path,
                     fill=1.0, cmap='printable', materials=None, bg=255):
    """method C of `makeslice`: density -> filling fraction, second field -> color"""
    if color_norm is None:
        raise ValueError('a color field needs a norm (`color_norm`) that maps it to 0 ... 1')
    materials = _cmap_materials(cmap, materials)
    if isinstance(cmap, str):
        from matplotlib import colormaps
        # 'printable' matches the materials, so that the map uses only printed colors
        cmap = printable_cmap(materials) if cmap == 'printable' else colormaps[cmap]

    palette = material_palette(materials)
    clear = np.full(3, bg) if np.ndim(bg) == 0 else np.asarray(bg)[:3]
    if np.any(np.all(palette == clear, axis=-1)):
        raise ValueError(f'the background color {clear.tolist()} (= clear material) is also a material '
                         'color, choose another `bg`')

    filling = fill * normalize(_interpolate_layer(f_interp, coords, z2, iz), norm)
    values = normalize(_interpolate_layer(f_color, coords, z2, iz), color_norm)

    # the colors are mixed in linear light: instead of converting every pixel,
    # the color map is converted once, and each pixel looks up its color
    lut = srgb_to_linear(255 * cmap(np.linspace(0, 1, cmap.N))[:, :3])
    rgb = lut[np.minimum((values * cmap.N).astype(np.intp), cmap.N - 1)]

    # palette index of each pixel, len(palette) = clear
    idx = dither_to_materials(rgb, filling, srgb_to_linear(palette), linear=False)
    im = np.vstack((palette, clear)).astype(np.uint8)[idx]
    layer_dithered = (idx[..., None] == np.arange(len(palette))).astype(int)

    if path is not None:
        imageio.imwrite(Path(path) / f'slice_{iz:04d}.png', im[::-1])
    return layer_dithered, im


def makeslice_from_colordensity(path, color_density, iz, fill=1.0, colors=None, f=None, bg=255):
    """    Dither a normalized color density, assign colors, and store the image.

    Given a normalized color density of shape `(nx, ny, n_materials)`, dither,
    assign colors, and store as a file `slice_{iz:04d}.png` in the folder `path`.

    Parameters
    ----------
    path : str | Path | None
        the folder into which to store the image, if None, don't write it out
    color_density : array
        at each pixel `(nx, ny)` a density value for each material, normalized to 0.0 ... 1.0
    iz : int
        the image is stored in the folder `path` as file `slice_0001.png` if `iz=1`
    fill : float | array, optional
        float or array of `N_colors` floats that describe the filling factor of each color
    colors : list (or list of lists) of colors, optional
        material mixing ratios: each density will be displayed as one color, but
        each color might be a mix of several materials, for example a 50/50 mix
        of VeroYellow and VeroCyan will give a dark green.

        After each density level is dithered (i.e. images that have no
        overlapping filled pixels), each density can be translated to a mix of
        materials to create material-mixed colors.

        Thus every component needs a list of colors, even if there is just one
        color. If fewer colors are given, the remaining components are not
        replaced.
    f : list, optional
        a list of mixing fractions for each color.

        - If `colors` is for example `[[VeroCyan]]`, then `f` should be
          `[[1.0]]`, which means that the entire first component is VeroCyan.
        - If `colors` is `[[VeroCyan, VeroMagenta], [VeroCyan]]`, `f` could be
          `[[0.2, 0.8], [1.0]]`, which means that the first component is 20%
          Cyan, 80% Magenta, and the second component is 100% Cyan.
    bg : int | array, optional
        the background color (where no material is assigned), by default 255 (white)

    Returns
    -------
    layer_dithered : numpy.ndarray
        the dithered material assignment
    im : numpy.ndarray
        the image of shape `(nx, ny, 3)`
    """

    # create the dithered images
    layer_dithered = fmodule.dither_colors(color_density * fill)

    im = layers2image(layer_dithered, path, iz, colors=colors, f=f, bg=bg)

    return layer_dithered, im


def _make_norm(norm, data, vmin, vmax):
    """A norm with fixed limits for `data`: `norm` can be a norm (copied, so that
    the user's norm is not modified), 'lin', 'log', or None (log).
    Priority for the limits: `vmin`/`vmax`, then the limits of the norm, then
    defaults derived from the data (`vmax` = next power of 10, `vmin` = vmax / 100)."""
    if norm is None or isinstance(norm, str):
        if norm in ['lin', 'linear']:
            print('using linear norm ', end='')
            norm = Normalize(clip=True)
        elif norm in ['log', 'logarithmic']:
            print('using logarithmic norm ', end='')
            norm = LogNorm(clip=True)
        elif norm is None:
            print('no norm given, using logarithmic norm ', end='')
            norm = LogNorm(clip=True)
        else:
            raise ValueError(
                'norm is not a valid input argument for normalization')
    else:
        norm = copy.copy(norm)

    if vmax is None:
        vmax = norm.vmax if norm.vmax is not None else 10**np.ceil(
            np.log10(np.nanmax(data)))
    if vmin is None:
        vmin = norm.vmin if norm.vmin is not None else 1e-2 * vmax

    # set the limits explicitly: otherwise matplotlib would autoscale
    # the norm on the first slice only
    norm.vmin = vmin
    norm.vmax = vmax
    print(f'{type(norm).__name__} from {vmin:.2g} to {vmax:.2g}')
    return norm


def process(data, height=10, dpi_x=600, dpi_y=300, dpi_z=940, output_dir='slices',
            norm=None, fill=1.0, n_threads=None, vmin=None, vmax=None, iz=None, x=None, y=None, z=None,
            levels=None, sigmas=None, clip=None, colors=None, f=None, bg=255,
            streamlines=None, radius=None,
            color_data=None, color_norm=None, cmap='printable', materials=None):
    """produce the image stack for 3D printing the given dataset

    Each slice is computed with `makeslice`: without `levels`, the
    normalized density is dithered directly (black material on white). With
    `levels`, `sigmas`, and `colors`, density contours are printed in colors,
    and `streamlines` can be added as an extra material (see `makeslice`).
    With `color_data`, the density sets the amount of material and
    `color_data` (on the same grid) its color, see `makeslice` method C.
    With several fields (e.g. gas and two dust species), each field is
    printed in its own material, see `makeslice` method D::

        process({'gas': gas, 'dust1': dust1, 'dust2': dust2}, height=5,
                norm=[LogNorm(1e-3, 1), LogNorm(1e-5, 1e-2), LogNorm(1e-5, 1e-2)],
                fill=[0.1, 0.5, 0.5], colors=['K', 'C', 'MY'])

    Parameters
    ----------
    data : numpy array | dict | list
        3D data set, or several 3D data sets on the same grid (a dict by name,
        or a list), each printed in its own material
    height : int, optional
        height of the cube in cm, by default 10
    dpi_x : int, optional
        x resolution of the printer, by default 600
    dpi_y : int, optional
        y resolution of the printer, by default 300
    dpi_z : int, optional
        z resolution of the printer, by default 940 (27 micron layers)
    x, y, z : array
        input grids of the data-cube, by default the cell indices
    output_dir : str, optional
        path of output directory, by default 'slices'
    norm : norm or None or str, optional
        use the given norm,
        or a log norm if set to 'log' or None
        or linear norm if set to 'lin', by default None.
        Several fields: one norm for all, or one per field (list, or dict by name)
    fill : float | array, optional
        filling factor (of each color, or of each field), default 1.0
    n_threads : None or int, optional
        number of slices computed in parallel (threads), by default None
        which uses all CPU cores. Use 1 for serial processing.
    vmin : None or float, optional
        minimum value if norm is not given, by default None (several fields:
        one for all, or one per field)
    vmax : None or float, optional
        maximum value if norm is not given, by default None (several fields:
        one for all, or one per field)
    iz : None or int or int-array, optional
        if int/int array is given, only this/these slice index/indices are produced, by default None
    levels, sigmas, clip, colors, f, bg, streamlines, radius : optional
        passed to `makeslice`, see there. The coordinates of `streamlines`
        are in the same units as `x`, `y`, `z`. Colors can be given as
        material letters, e.g. `['K', 'CY']` (see `layers2image`), and with
        several fields also as a dict by name.
    color_data : numpy array, optional
        a second 3D field on the same grid as `data` that sets the color
    color_norm : norm, optional
        normalization of `color_data` to 0 ... 1, by default linear from its
        minimum to its maximum
    cmap, materials : optional
        color map and print materials for `color_data`, see `makeslice`

    Raises
    ------
    ValueError
        if norm is an invalid string, or for inconsistent fields, norms, or colors
    """

    # several fields (a dict or list of 3D arrays): one channel (material) per field
    names = None
    if isinstance(data, dict):
        names, fields = list(data), list(data.values())
    elif isinstance(data, (list, tuple)):
        fields = list(data)
        names = [f'field {i}' for i in range(len(fields))]
    else:
        fields = [data]
    shape = np.shape(fields[0])
    if any(np.shape(fld) != shape for fld in fields):
        raise ValueError(f'all fields need the same shape, got {[np.shape(fld) for fld in fields]}')

    if names is None:
        norms = [_make_norm(norm, fields[0], vmin, vmax)]
    else:
        if levels is not None or color_data is not None:
            raise ValueError('several fields cannot be combined with `levels` or `color_data`')

        def per_field(value, what):
            """one value for all fields, or one per field (list, or dict by name)"""
            if isinstance(value, dict):
                missing = set(names) - set(value)
                if missing:
                    raise ValueError(f'`{what}` has no entry for {sorted(missing)}')
                return [value[n] for n in names]
            if isinstance(value, (list, tuple, np.ndarray)):
                if len(value) != len(fields):
                    raise ValueError(f'{len(fields)} fields, but {len(value)} entries in `{what}`')
                return list(value)
            return [value] * len(fields)

        norms = []
        for name, fld, nrm, lo, hi in zip(names, fields, per_field(norm, 'norm'),
                                          per_field(vmin, 'vmin'), per_field(vmax, 'vmax')):
            print(f'{name}: ', end='')
            norms.append(_make_norm(nrm, fld, lo, hi))
        fill = np.array(per_field(fill, 'fill'), dtype=float)
        if isinstance(colors, dict):
            colors = per_field(colors, 'colors')
        if colors is not None and len(colors) < len(fields):
            raise ValueError(f'{len(fields)} fields, but only {len(colors)} colors')
        if fill.sum() > 1:
            print(f'note: the fill factors add up to {fill.sum():.2g}: where all fields are dense, '
                  'they share the voxels')

    # create original grid and interpolation function

    x = np.arange(shape[0]) if x is None else np.asarray(x, dtype=float)
    y = np.arange(shape[1]) if y is None else np.asarray(y, dtype=float)
    z = np.arange(shape[2]) if z is None else np.asarray(z, dtype=float)

    # the fortran interpolation needs double precision in fortran order;
    # convert once here, otherwise f2py copies the full array for every slice
    fields = [np.asfortranarray(fld, dtype=np.float64) for fld in fields]

    def interpolator(values):
        return lambda coords: fmodule.interpolate(x, y, z, values, coords)

    if names is None:
        f_interp, norm = interpolator(fields[0]), norms[0]
    else:
        f_interp, norm = [interpolator(fld) for fld in fields], norms

    f_color = None
    if color_data is not None:
        if np.shape(color_data) != shape:
            raise ValueError(f'`color_data` needs the same shape as `data` {shape}')
        color_data = np.asfortranarray(color_data, dtype=np.float64)
        if color_norm is None:
            color_norm = Normalize(np.nanmin(color_data), np.nanmax(color_data), clip=True)
        print(f'color: {type(color_norm).__name__} from {color_norm.vmin:.3g} to {color_norm.vmax:.3g}')
        f_color = interpolator(color_data)

    # the printer grid spans the same range as the data grid
    x2, y2, z2 = printer_grid(x, y, z, height, dpi_x=dpi_x, dpi_y=dpi_y, dpi_z=dpi_z)
    coords = (x2, y2, z2)
    n_x, n_y, n_z = len(x2), len(y2), len(z2)

    print(f'original data: {shape[0]} x {shape[1]} x {shape[2]}'
          + ('' if names is None else f', {len(fields)} fields ({", ".join(names)})'))
    print(f'interpolation to: {n_x} x {n_y} x {n_z}')
    print(
        f'print size: {n_x * 2.54 / dpi_x:.2f} x {n_y * 2.54 / dpi_y:.2f} x {n_z * 2.54 / dpi_z:.2f} cm')
    print(f'saving into {output_dir}')
    path = Path(output_dir)

    # make output directory available & clean

    if not path.is_dir():
        path.mkdir()
    else:
        files = list(path.glob('slice*.png'))
        if len(files) > 0:
            print('directory exists, deleting old files')
            for file in files:
                file.unlink()

    # which layers to produce. We keep the full `z2` so that each file is
    # named after its index in the full stack (slice_0500.png for iz=500).
    if iz is None:
        indices = np.arange(n_z)
    else:
        indices = np.array(iz, ndmin=1)
        print(
            f'only printing {len(indices) * 2.54 / dpi_z:.2f} cm of it')

    n = len(indices)
    n_threads = max(1, min(n_threads or os.cpu_count() or 1, n))

    def work(i):
        makeslice(i, z2, f_interp, coords, norm, path, fill=fill,
                  levels=levels, sigmas=sigmas, clip=clip, colors=colors, f=f, bg=bg,
                  streamlines=streamlines, radius=radius,
                  f_color=f_color, color_norm=color_norm, cmap=cmap, materials=materials)

    # Slices are computed in parallel threads. This works because the
    # expensive parts release the GIL: the fortran routines (`!f2py threadsafe`),
    # numpy, and the PNG compression. Each thread then uses a single core,
    # so the OpenMP parallelization inside the fortran code is switched off
    # meanwhile, otherwise the threads would compete for the cores.
    fmodule.set_threads()
    omp_threads = int(fmodule.numthreads)
    if n_threads > 1:
        fmodule.numthreads = 1
    try:
        with ThreadPoolExecutor(n_threads) as pool:
            list(tqdm(pool.map(work, indices), total=n))
    finally:
        fmodule.numthreads = omp_threads


def show_histogram(data, norm, colors=None, levels=None, sigmas=None, clips=None, f=None, fill=1.0):
    """Shows a histogram of the data and indicates the color levels

    Parameters
    ----------
    data : array
        the data to be shown
    norm : matplotlib.colors.Normalize
        norm that is used to normalized `data` on a [0,1] range
    colors : array-like
        list of colors, shape = `(N_color, 3)`
    levels : array-like
        the normalized density level of each color, shape=`(N_color)`
    sigmas : array-like
        the width around each level in normalized space, shape=`(N_color)`
    clips : array-like
        after how many sigmas should the color be cut off, shape=`(N_color)`
    fill : float | array
        filling factor of each layer
    f : list
        the mixing fractions of each color. 1 by default for a single color.
    """
    if clips is None:
        clips = np.inf * np.ones_like(levels)

    bins = np.linspace(0, 1, 100)
    counts, _ = np.histogram(np.array(norm(data.ravel())), bins=bins)

    if levels is not None:
        if colors is None:
            # get default colors
            mix = np.array([to_rgb(c) for c in plt.rcParams['axes.prop_cycle'].by_key()[
                           'color'][:len(levels)]])
        else:
            # mix colors
            if f is None:
                f = [list(np.ones(np.array(col, ndmin=2).shape[0]) /
                          np.array(col, ndmin=2).shape[0]) for col in colors]
            mix = [(np.array(c, ndmin=2) * np.array(_f, ndmin=2).T).sum(0)
                   for c, _f in zip(colors, f)]

    fig, ax = plt.subplots(dpi=150)

    ax.bar(np.array(bins[:-1]), counts, width=np.diff(bins), alpha=0.3)
    ax.step(0.5 * (bins[1:] + bins[:-1]), counts, c='k', lw=1)
    ax.set_xlim(0, 1)
    ax.set_yscale('log')
    ax.set_xlabel('normalized density')
    ax.set_ylim(ax.get_ylim())

    # if we do level-based coloring ....
    if (levels is not None) and (sigmas is not None):

        clips = np.array(clips, ndmin=1)
        sigmas = np.array(sigmas, ndmin=1)
        levels = np.array(levels, ndmin=1)

        for i, (_level, _sig, _clip) in enumerate(zip(levels, sigmas, clips)):
            _col = mix[i]
            if _col.max() > 1:
                _col = _col / 255
            ax.axvline(_level, ls='--', c=_col)

            _y = 10**(np.mean(np.log10(ax.get_ylim())) * (1 + 0.1 * i))

            ax.errorbar(_level, _y,
                        xerr=[
                            [_sig],
                            [_sig]], c=_col, capsize=5)
            ax.errorbar(_level, _y,
                        xerr=[
                            [_clip * _sig],
                            [_clip * _sig]], c=_col, capsize=5, alpha=0.5)

        # estimate the filling factor
        dn = np.array(norm(data.ravel())).reshape(data.shape)
        dist_sq = (np.array(levels)[None, None, :] -
                   dn[..., None])**2 / (2 * sigmas**2)
        dist_sq[dn == 0.0] = np.inf
        dist_sq[dist_sq > np.array(clips)**2] = np.inf
        color_density = 1. / (1 + dist_sq) * fill
        ff = color_density.sum() / np.prod(data.shape)
    else:
        ff = (norm(data.ravel(), clip=True)).sum() / np.prod(data.shape)

    ax2 = ax.secondary_xaxis('top', functions=(norm.inverse, norm))
    ax2.set_xlabel('original density')

    if type(norm).__name__ in ['Normalize', 'AsinhNorm']:
        ticks = np.array(norm.inverse([0, 1]))
    elif type(norm).__name__ == 'LogNorm':
        ticks = 10.**np.arange(*
                               np.round(np.log10(np.array(norm.inverse([0, 1])))) + [0, 1])
        ax2.get_xaxis().set_major_locator(ticker.LogLocator())
        ax2.get_xaxis().set_ticks(ticks)
    else:
        raise ValueError('unknown norm type given')

    ax.text(
        0.05, 0.95, f'approximate filling factor = {ff:.2%}', va='top', transform=ax.transAxes)

"""Printer color palettes, color conversion, finding and replacing colors, and dithering images to a palette."""
from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
from PIL import Image

from ._fortran import fmodule


def rgb_to_cmyk(color):
    """Converts RGB colors to CMYK

    Parameters
    ----------
    color : array
        RGB(A) values need to be 0 ... 255, A is ignored

    Returns
    -------
    list
        CMYK values
    """
    R, G, B = np.array(color[:3]) / 255

    K = 1 - np.max([R, G, B])
    C = (1 - R - K) / (1 - K)
    M = (1 - G - K) / (1 - K)
    Y = (1 - B - K) / (1 - K)
    return np.array([C, M, Y, K])


def cmyk_to_rgb(CMYK):
    """Converts CMYK colors to RGB

    Parameters
    ----------
    CMYK : array
        CMYK values need to be 0 ... 100

    Returns
    -------
    list
        RGB values, 0 ... 255
    """
    CMYK = np.array(CMYK, ndmin=1)
    return 255 * (1 - CMYK[:3] / 100) * (1 - CMYK[3] / 100)


# define the rigid Vero™ colors
VeroB_sRGB = np.array([26, 26, 29])
VeroW_sRGB = np.array([255, 255, 255])
VeroC_sRGB = np.array([0, 93, 127])
VeroM_sRGB = np.array([166, 33, 98])
VeroY_sRGB = np.array([200, 189, 17])

# define the RGB values of CMY
C_sRGB = cmyk_to_rgb(np.array([100, 0, 0, 0])).astype(int)
M_sRGB = cmyk_to_rgb(np.array([0, 100, 0, 0])).astype(int)
Y_sRGB = cmyk_to_rgb(np.array([0, 0, 100, 0])).astype(int)
W_sRGB = [255, 255, 255]
B_sRGB = [0, 0, 0]

# colors defined in the VoxelPrinting Guide
BaseCyan = np.array([0, 89, 158])
BaseMagenta = np.array([161, 35, 99])
BaseYellow = np.array([213, 178, 0])
BaseBlack = np.array([30, 30, 30])
BaseWhite = np.array([220, 222, 216])


base_palette = [
    BaseWhite,
    BaseBlack,
    BaseMagenta,
    BaseCyan,
    BaseYellow]

vero_palette = [
    VeroB_sRGB,
    VeroW_sRGB,
    VeroC_sRGB,
    VeroM_sRGB,
    VeroY_sRGB
]

cmyk_palette = [
    C_sRGB,
    M_sRGB,
    Y_sRGB,
    W_sRGB,
    B_sRGB
]


def pack_colors(a):
    """Pack the colors in the last axis of `a` (RGB or RGBA, uint8) into
    one uint32 number per pixel, e.g. `r << 16 | g << 8 | b` for RGB.

    Comparing or sorting one number per pixel is much cheaper than
    comparing three channels and combining the results.
    """
    a = np.asarray(a)
    out = np.zeros(a.shape[:-1], dtype=np.uint32)
    for k in range(a.shape[-1]):
        out <<= 8
        # values are 0...255, so writing any integer type into uint32 is safe
        np.bitwise_or(out, a[..., k], out=out, casting='unsafe')
    return out


def unpack_colors(codes, nc=3):
    """Inverse of `pack_colors`: uint32 numbers -> (..., nc) integer colors."""
    codes = np.asarray(codes, dtype=np.uint32)
    return np.stack([(codes >> (8 * (nc - 1 - k))) & 255 for k in range(nc)], axis=-1).astype(int)


def check_colors(imgs, stride=1, nmax=None, sorting='luma'):
    """Finds a list of unique colors in the given stack.

    Parameters
    ----------
    imgs : np.ndarray
        image stack, (nx, ny, nz, nc), nc is usually 3 for RGB, 4 for RGBA should work too.
    stride : int, optional
        use only every Nth image, by default 1 (all images). With a larger
        stride, colors that only appear in a few layers can be missed.
    nmax : int, optional
        number of colors expected at most, a warning is issued if more are
        found, by default None (no check)
    sorting : str
        how the colors are sorted. default is by "luma"

    Returns
    -------
    colors, list of colors found
    """
    if imgs.ndim == 3:
        imgs = imgs[:, :, None, :]

    # the unique colors of each slice, computed in parallel threads
    # (np.unique sorts, and numpy sorting releases the GIL)
    def unique_in_slice(iz):
        return np.unique(pack_colors(imgs[:, :, iz, :]))

    with ThreadPoolExecutor() as pool:
        codes = list(pool.map(unique_in_slice, range(0, imgs.shape[2], stride)))
    colors = unpack_colors(np.unique(np.concatenate(codes)), imgs.shape[-1])

    if nmax is not None and len(colors) > nmax:
        warnings.warn(f'found {len(colors)} colors, more than the expected {nmax}')

    if sorting == 'lex':
        # we sort them "alphabetically", so white should be on the top
        colors = colors[np.lexsort(np.fliplr(colors).T)][::-1, :]
    elif sorting == 'luma':
        # we sort them by luminosity, but in reverse, so white would be first
        L = (0.212 * colors[:, 0] + 0.701 *
             colors[:, 1] + 0.087 * colors[:, 2])
        colors = colors[np.argsort(L)[::-1], :]

    return colors


def color_replace(im, orig_color, repl_col, f=[1], inplace=False):
    """replaces `orig_color` with `repl_col` in an image.

    If a list of colors and a list of `f`s are given, then `orig_color``
    is replaced with that mix of colors.

    if `inplace` is `True`, then we are replacing colors in an image (of
    shape of `(nx, ny, 3)`) and could leave the rest of the image as it is.
    This could replace a single color in the image with another color.

    if `inplace` is false, the shape does not need to match. For example the
    input array could be of shape `(nx, ny, 2)`, where a "color" could be `[0, 1]`.
    That colors would then be replaced with the given RGB values such that the output
    image is again of shape `(nx, ny, 3)`.
    """

    # all pixels matching that color with that mask
    color_mask = np.all(im == np.array(orig_color)[None, None, :], -1)

    repl_cols = np.array(repl_col, ndmin=2)
    fs = np.array(f, ndmin=1)

    assert abs(sum(fs)) - 1 < 1e-8, 'the f factors need to sum to 1.'
    assert np.min(fs) >= 0 and np.max(
        fs) <= 1.0, 'f factors need to be between 0 and 1 (including)'

    if not inplace:
        im = np.zeros([im.shape[0], im.shape[1], len(repl_cols[0])])

    # sort in ascending frequency
    i_sort = fs.argsort()
    repl_cols = repl_cols[i_sort, :]
    fs = np.hstack((0.0, np.cumsum(fs[i_sort])))

    n_col = repl_cols.shape[0]

    if n_col == 1:
        # if there is just one color, we can directly replace that
        im_repl = np.where(color_mask[:, :, None],
                           repl_cols[0, None, None], im)
    else:
        # if a color is to be replaced by a mix of multiple colors,
        # then we do this randomly.
        rand_idx = np.random.rand(*color_mask.shape)
        im_repl = im.copy()

        for ic in range(n_col):
            im_repl = np.where((
                color_mask &
                (fs[ic] <= rand_idx) &
                (rand_idx <= fs[ic + 1])
            )[:, :, None], repl_cols[ic, :], im_repl)

    return im_repl


def _dither_rgba(img, pal, resize=None, clear=None):
    """Dither an RGB(A) image to the palette `pal` plus a transparent material.

    Each pixel is decided in two steps with Floyd-Steinberg error diffusion
    (see `fmodule.dither_rgba`): first material or transparent (from the
    opacity), then which palette color (only for material pixels). Error
    diffusion keeps local averages: a region with 30% opacity gets ~30%
    colored pixels, in the colors of that region. The RGB values of fully
    transparent pixels do not matter.

    Parameters
    ----------
    img : array
        RGB or RGBA image of shape (nx, ny, 3 or 4), uint8
    pal : list | array
        the printable colors, list of RGB values
    resize : tuple, optional
        new shape (nx, ny) of the image, by default None
    clear : None | array
        RGB color of the transparent material. Can only be `None` if the
        image is fully opaque.

    Returns
    -------
    array
        RGBA image (uint8): RGB is the chosen color (`clear` for transparent
        pixels), alpha is 255 where the input is not fully transparent, else 0.
    """
    pal = np.array(pal, ndmin=2)[:, :3]
    img = np.array(img, ndmin=3)
    if img.shape[-1] not in [3, 4]:
        raise ValueError('image needs to be RGB or RGBA colors')

    # resize with premultiplied alpha ('RGBa'), so that the colors of fully
    # transparent pixels do not bleed into the edges, then convert back
    im1 = Image.fromarray(img).convert('RGBA')
    if resize is not None:
        im1 = im1.convert('RGBa').resize(tuple(list(resize)[::-1])).convert('RGBA')
    im1 = np.asarray(im1, dtype=float)  # (nx, ny, 4)
    rgb, alpha = im1[:, :, :3], im1[:, :, 3] / 255

    if clear is None and np.any(alpha < 1):
        raise ValueError('the image has transparent parts: give the color of the transparent '
                         'material (`clear`), or for `IStack.add_logo` set `stack.empty_indices`')

    # index `len(pal)` means transparent: this gets the color `clear`
    idx = fmodule.dither_rgba(rgb.transpose(2, 0, 1), alpha, pal.T)
    colors = pal if clear is None else np.vstack([pal, np.asarray(clear)[:3]])

    im_out = np.zeros([*alpha.shape, 4], dtype=np.uint8)
    im_out[:, :, :3] = colors[idx]
    im_out[:, :, 3] = np.where(alpha > 0, 255, 0)
    return im_out


def dither_palette(img, pal, resize=None, transparent=None):
    """Dither an image to a given pallette and resizes it to the given number of pixels.
    If an alpha channel is provided, this will be rescaled as well.

    Parameters
    ----------
    img : array
        RGB array of size nx, ny, 3 or 4
    pal : list | array
        color palette, list of RGB values
    resize : tuple, optional
        new shape of image, 2-element tuple, by default None
    transparent : None | array
        RGB color of the transparent material. If given, the transparency
        (alpha) of the image is dithered together with the colors, see
        `_dither_rgba`. If None (default), only the colors are dithered and
        the (resized) alpha channel is returned unchanged.

    Returns
    -------
    array
        dithered RGBA image

    """
    if transparent is not None:
        return _dither_rgba(img, pal, resize=resize, clear=transparent)

    pal = np.array(pal, ndmin=2)
    if pal.shape[-1] < 3:
        raise ValueError('palette needs to be RGB colors')
    else:
        pal = pal[:, :3]

    img = np.array(img, ndmin=3)
    if img.shape[-1] not in [3, 4]:
        raise ValueError('image needs to be RGB or RGBA colors')

    # resize
    im1 = Image.fromarray(img).convert('RGBA')

    if resize is not None:
        im1 = im1.resize(tuple(list(resize)[::-1]))

    alpha_mask = np.array(im1)[:, :, -1]

    # quantize it
    p_img = Image.new('P', (1, 1))
    p_img.putpalette(list(pal.ravel()))
    im1 = im1.convert('RGB').quantize(palette=p_img).convert('RGB')
    im1 = np.array(im1)

    # return as array
    im_out = np.zeros([*im1.shape[:2], 4], dtype=np.uint8)
    im_out[:, :, :3] = im1
    im_out[:, :, 3] = alpha_mask

    return im_out


def dither_brighten(img, value, use_alpha=True, bg=None):
    """Brightens the image in a Floyd-Steinberg-way, so not fully random.

    img: array | PIL.image
        image that should be brightened. If array, colors should be using ints (0...255).

    value: float
        how much to brighten it. 0 means no brithening, 1 means fully white.

    use_alpha: bool
        if True, then the alpha channel is also used in the dithered-brightening
        else it is discarded.

    Returns:
    --------
    brigthened image as np.ndarray
    """
    if bg is not None and len(bg) != 3:
        raise ValueError(
            'bg color should be RGB, so integer array of length 3')

    img = np.array(img)

    if use_alpha and img.shape[-1] == 4:
        # if alpha channel should be used (and exists)
        alpha_mask = img[:, :, -1]
    else:
        # if it should not be used: make it just all intransparent
        alpha_mask = 255 * np.ones(np.shape(img)[:2])

    # keep the RGB part of the image
    img = img[:, :, :3]

    # multiply the brightening factor onto the mask
    alpha_mask = ((1.0 - value) * alpha_mask).astype(np.uint8)

    # we randomize a bit to not have the same mask every time
    alpha_mask[0, 0] = np.random.randint(256)

    # dither the mask to True/False
    alpha_mask = np.array(Image.fromarray(alpha_mask).convert('1'))

    # we put background color where the mask is False
    if bg is None:
        bg = np.array(3 * [255])
    bg = np.array(bg).astype(np.uint8)
    img = np.where(alpha_mask[:, :, None], img, bg)

    return img


# -----------------------------------------------------------------------------
# colors from a scalar field: printable color maps and dithering to materials
# -----------------------------------------------------------------------------

# the print materials by letter, e.g. `material_palette('CMY')`
MATERIALS = {'C': VeroC_sRGB, 'M': VeroM_sRGB, 'Y': VeroY_sRGB, 'W': VeroW_sRGB, 'K': VeroB_sRGB}


def srgb_to_linear(color):
    """sRGB colors (0 ... 255) to linear light (0 ... 1).

    Voxels next to each other mix their (reflected) light linearly, so
    mixtures of materials are computed in linear light.
    """
    c = np.asarray(color, dtype=float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055)**2.4)


def linear_to_srgb(color):
    """linear light (0 ... 1) to sRGB colors (0 ... 255), inverse of `srgb_to_linear`."""
    c = np.clip(np.asarray(color, dtype=float), 0, 1)
    return 255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c**(1 / 2.4) - 0.055)


def material_palette(materials='CMY'):
    """The RGB colors of the print materials.

    Parameters
    ----------
    materials : str | list
        materials by letter (C = VeroCyan, M = VeroMagenta, Y = VeroYellow,
        W = VeroWhite, K = VeroBlack), e.g. `'CMY'`, or a list of RGB colors

    Returns
    -------
    numpy.ndarray
        the colors, shape `(n, 3)`
    """
    if isinstance(materials, str):
        unknown = set(materials) - set(MATERIALS)
        if unknown:
            raise ValueError(f'unknown materials {unknown}, use letters of {"".join(MATERIALS)}')
        return np.array([MATERIALS[m] for m in materials])
    return np.array(materials, ndmin=2)


def mix_materials(mixture):
    """The color of a mixture of materials, e.g. `{'C': 0.6, 'M': 0.4}`.

    The fractions are normalized; the colors are mixed in linear light, as
    dithering mixes them. A single letter (`'C'`) or an RGB color is returned
    as it is.

    Returns
    -------
    numpy.ndarray
        sRGB color (0 ... 255, float)
    """
    if isinstance(mixture, str):
        mixture = {mixture: 1.0}
    if not isinstance(mixture, dict):
        return np.asarray(mixture, dtype=float)[:3]
    total = sum(mixture.values())
    lin = sum(f / total * srgb_to_linear(material_palette(m)[0]) for m, f in mixture.items())
    return linear_to_srgb(lin)


def material_recipe(spec):
    """The materials of a mixture and their fractions, for dithering (see `slicing.layers2image`).

    Parameters
    ----------
    spec : str | dict | array
        material letters (see `material_palette`), each letter counts once:
        `'K'` is VeroBlack, `'CY'` half cyan and half yellow, `'CCY'` two parts
        cyan and one part yellow; or fractions by letter, e.g. `{'C': 0.6, 'M': 0.4}`;
        or an RGB color (used as it is)

    Returns
    -------
    colors : numpy.ndarray
        the RGB colors of the materials, shape `(n, 3)`
    f : numpy.ndarray
        their fractions (summing to 1), shape `(n,)`
    """
    if isinstance(spec, str):
        letters = sorted(set(spec), key=spec.index)
        spec = {m: spec.count(m) for m in letters}
    if isinstance(spec, dict):
        f = np.array(list(spec.values()), dtype=float)
        if f.sum() <= 0 or np.any(f < 0):
            raise ValueError(f'invalid fractions {spec}')
        return material_palette(''.join(spec)), f / f.sum()
    return np.array(spec, ndmin=2), np.ones(1)


def linear_to_lab(lin):
    """linear light (0 ... 1) to CIELAB (D65): L* is the perceived lightness (0 ... 100)."""
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.asarray(lin, dtype=float) @ m.T / m.sum(1)
    f = np.where(xyz > (6 / 29)**3, np.cbrt(xyz), xyz / (3 * (6 / 29)**2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


# The default stops of `printable_cmap` for each set of materials. Cyan and
# magenta are about equally dark (L* ~ 37), yellow is much lighter (L* ~ 75):
# with CMY, the map goes from blue over violet to magenta (changing the hue at
# about constant lightness) and then gets lighter over orange to yellow, like
# `plasma` within the printable colors. Black extends it to darker, white to
# lighter colors.
PRINTABLE_STOPS = {
    'CMY': ['C', {'C': 1, 'M': 1}, 'M', {'M': 1, 'Y': 1}, 'Y'],
    'CMYW': ['C', {'C': 1, 'M': 1}, 'M', {'M': 1, 'Y': 1}, 'Y', {'Y': 1, 'W': 1}],
    'CMYK': [{'C': 1, 'K': 1}, 'C', {'C': 1, 'M': 1}, 'M', {'M': 1, 'Y': 1}, 'Y'],
    'CMYKW': [{'C': 1, 'K': 1}, 'C', {'C': 1, 'M': 1}, 'M', {'M': 1, 'Y': 1}, 'Y', {'Y': 1, 'W': 1}],
}


def _stop_materials(stop):
    """the material letters used by a stop (None for an RGB color)"""
    if isinstance(stop, str):
        return set(stop)
    if isinstance(stop, dict):
        return set(stop)
    return None


def printable_cmap(materials='CMY', stops=None, uniform=True, name=None, n=256):
    """A color map made of mixtures of the print materials.

    Every color of this map can be printed by dithering the materials, so no
    colors are lost because they are outside of the printable range (e.g. the
    dark blue of `plasma` or `viridis`). The colors between the stops are
    mixtures in linear light, as the dithering produces them.

    Parameters
    ----------
    materials : str, optional
        the print materials, by default `'CMY'`. The default stops for
        `'CMY'`, `'CMYW'`, `'CMYK'`, `'CMYKW'` (in any order) are in
        `PRINTABLE_STOPS`.
    stops : list, optional
        the colors along the map, each a material letter (`'M'`), a mixture
        (`{'C': 0.6, 'M': 0.4}`), or an RGB color. Overrides the default stops.
    uniform : bool, optional
        if True (default), the colors are spaced such that equal steps in the
        data give equal perceived color differences (in CIELAB), otherwise the
        stops are equally spaced.
    name : str, optional
        name of the color map, by default `printable` or `printable_<materials>`
    n : int, optional
        number of colors

    Returns
    -------
    matplotlib.colors.ListedColormap
    """
    from matplotlib.colors import ListedColormap

    key = ''.join(sorted(materials, key='CMYKW'.index)) if isinstance(materials, str) else None
    if stops is None:
        if key not in PRINTABLE_STOPS:
            raise ValueError(f'no default color map for the materials {materials!r}, give `stops`')
        stops = PRINTABLE_STOPS[key]
    elif isinstance(materials, str):
        for stop in stops:
            used = _stop_materials(stop)
            if used is not None and not used <= set(materials):
                raise ValueError(f'the stop {stop} uses materials that are not in {materials!r}')
    if name is None:
        name = 'printable' if key == 'CMY' else f'printable_{key or "custom"}'

    lin = np.array([srgb_to_linear(mix_materials(s)) for s in stops])
    # a fine piecewise linear path (in linear light) through the stops
    m = 1024 * (len(stops) - 1) + 1
    s = np.linspace(0, len(stops) - 1, m)
    path = np.stack([np.interp(s, np.arange(len(stops)), lin[:, i]) for i in range(3)], -1)
    if uniform:
        # position along the map = perceived color difference (CIELAB distance)
        lab = linear_to_lab(path)
        dist = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(lab, axis=0), axis=-1))))
        pos = dist / dist[-1]
    else:
        pos = s / s[-1]
    t = np.linspace(0, 1, n)
    colors = np.stack([np.interp(t, pos, path[:, i]) for i in range(3)], -1)
    return ListedColormap(linear_to_srgb(colors) / 255, name=name)


def _register_cmaps():
    """make the printable color maps available by name in matplotlib"""
    from matplotlib import colormaps
    for key in PRINTABLE_STOPS:
        cmap = printable_cmap(key)
        if cmap.name not in colormaps:
            colormaps.register(cmap)
            colormaps.register(cmap.reversed())


_register_cmaps()


def dither_to_materials(rgb, fill, palette, linear=True):
    """Dither a layer with target colors and filling fractions to the materials.

    Each pixel is either material or clear (from `fill`, with error
    diffusion), and material pixels get the palette color that is closest
    to the target color, the color error is passed on to the neighbors
    (see `fmodule.dither_rgba`).

    Parameters
    ----------
    rgb : array
        target colors (sRGB, 0 ... 255) of shape `(nx, ny, 3)`
    fill : array
        filling fraction (0 ... 1) of shape `(nx, ny)`
    palette : array
        the material colors (sRGB), shape `(n, 3)`
    linear : bool, optional
        mix the colors in linear light (default), else in sRGB

    Returns
    -------
    numpy.ndarray
        integer array of shape `(nx, ny)`: the palette index of each pixel,
        `len(palette)` for clear pixels
    """
    palette = np.array(palette, dtype=float, ndmin=2)
    if linear:
        rgb, palette = srgb_to_linear(rgb), srgb_to_linear(palette)
    return fmodule.dither_rgba(np.asfortranarray(np.moveaxis(rgb, -1, 0)), np.asfortranarray(fill), palette.T)

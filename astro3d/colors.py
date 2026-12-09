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

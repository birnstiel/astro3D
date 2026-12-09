"""Converting images and text to voxel blocks that can be added to an image stack (logos, labels)."""
from pathlib import Path
import imageio

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageFont, ImageDraw

from .colors import BaseBlack, BaseWhite, BaseCyan, BaseMagenta, BaseYellow, _dither_rgba


def _get_text_image(text, size=100, family='sans-serif', weight='regular', bg=255):
    """Creates a black/white image of the given text.

    Parameters
    ----------
    text : str
        string to be printed in the image
    size : int, optional
        font size, by default 100
    family : str, optional
        font family, by default 'sans-serif'
    weight : str, optional
        font weight, by default 'regular'
    bg : int
        background brightness, white by default 255

    Returns
    -------
    numpy.ndarray
        2D array data where the font will have 0, the background have 255 by default
    """
    color = (0, 0, 0)
    font = font_manager.FontProperties(family=family, weight=weight)
    file = font_manager.findfont(font)
    font = ImageFont.truetype(file, size=size)

    bbox = font.getbbox(text)

    # create empty image
    img = 255 * np.ones([bbox[3], bbox[2], 3], dtype=np.uint8)
    img = Image.fromarray(img)

    # write text into it
    img_edit = ImageDraw.Draw(img)
    img_edit.text((0, 0), text, color, font=font)

    # convert back to numpy
    im_out = np.asarray(img)

    # make it "binary"
    im_out = (im_out.mean(-1) > 128) * bg

    im_out = im_out.T[:, ::-1]

    return im_out


def _convert_image(image, width, dx, dy, height=None, threshold=None, pal=None, clear=None):
    """converts an image file to a grid that matches an image stack.

    This will usually dither the image using the palette `pal` or a default palette,
    the transparency is dithered together with the colors, using the transparent
    material `clear` (see `_dither_rgba`).
    Passing `threshold` value will avoid dithering, and use the brightness level to
    separate into background/foreground. This will then use the first two entries
    in `pal` to assign foreground & background.

    If the input image is RGBA, the second return value will be a reshaped alpha mask
    to try and retain the transparency of the image.

    Parameters
    ----------
    image : str | pathlib.Path | np.ndarray | Image
        path to the image file or array with image data
        if image data is 3D (shape=(nx, ny, 3 or 4)), it will be converted as an image (origin='lower')
        if image data is 2D, it will be treated as array (first element = bottom left)
    width : float
        width of the final logo in cm. Can be set to `None` if `height` is given (keeping the aspect ratio).
    dx : float
        voxel width
    dy : float
        voxel heigh
    height : float, optional
        height of the final log in cm, by default (`None`) the aspect ratio is kept. If both `width` and
        `height` are given, this will override the image aspect ratio.
    threshold : None | float
        if `float`, the image will be converted to black/white with the given brightness threshold (0.0 ... 1.0).
        The the low (high) value will be filled with the first (second) entry of `pal`. Default Black & White
    pal : list | array, optional
        color palette, list of RGB values, by default None
    clear : None | array, optional
        RGB color of the transparent material, needed for dithering images
        with transparent parts, by default None

    Returns
    -------
    array:
        an RBG image with limited palette of colors and rescaled to match the dimensions of the image stack.

    array:
        an alpha_mask that can be applied to the image to remove background on the rescaled image.
    """

    # we use the the 3 colors + black and white as default
    if pal is None:
        pal = [BaseBlack, BaseWhite, BaseCyan, BaseMagenta, BaseYellow]

    # if path given, read image
    if isinstance(image, (str, Path)):
        # Read image
        image = imageio.v3.imread(image)

    # if input is image-like, rotate
    if isinstance(image, (imageio.core.Array, Image.Image)) or (isinstance(image, np.ndarray) and image.ndim in [3, 4]):
        im = np.rot90(np.array(image), axes=(1, 0))
    # if input is 2D array, use as is, but add 3rd dimension
    elif isinstance(image, np.ndarray) and image.ndim == 2:
        im = np.zeros([*image.shape, 3], dtype=np.uint8)
        im[...] = image[:, :, None]
    else:
        raise ValueError('Input needs to be image path, image, or array')

    if width is None and height is None:
        width = dx * im.shape[0]
        height = dy * im.shape[1]

    # if height not given: keep aspect ratio
    if height is None:
        height = width / im.shape[0] * im.shape[1]
    if width is None:
        width = height * im.shape[0] / im.shape[1]

    # new shape: same extent with right number of steps
    nx = int(np.ceil(width / dx))
    ny = int(np.ceil(height / dy))

    if threshold is None:
        # DITHERING of colors and transparency
        im = _dither_rgba(im, pal, resize=(nx, ny), clear=clear)
    else:
        # reshape without dithering
        im = Image.fromarray(im).convert('RGBA')
        im = np.array(im.resize((ny, nx)))

        # make the alpha channel binary
        alpha_mask = np.where(im[:, :, 3] > 0, 255, 0).astype(np.uint8)

        # make the image binary
        mask = (im[:, :, :3].mean(-1) / 255) < threshold
        im[:, :, :3] = np.where(mask[:, :, None], pal[0], pal[1])
        im[:, :, 3] = alpha_mask

    return im

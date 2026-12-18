"""Tests of the normalization, the conversion of dithered layers to images,
the color handling in image stacks, and the dithering of images with
transparency (logos)."""
import numpy as np
import pytest
from matplotlib.colors import LogNorm, Normalize, PowerNorm

from astro3d import fmodule, image_stack


@pytest.fixture
def layer(rng):
    """positive values with a few NaN, zeros, and values outside the norm limits"""
    a = 10**rng.uniform(-4, 1, (40, 30))
    a[0, :3] = [np.nan, 0.0, -1.0]
    return a


@pytest.mark.parametrize('norm', [
    LogNorm(1e-3, 1, clip=True),
    Normalize(0.1, 2, clip=True),
    PowerNorm(0.5, 0.1, 2, clip=True),   # not a fast path: uses matplotlib
    LogNorm(1e-3, 1, clip=False),         # not a fast path: uses matplotlib
])
def test_normalize_matches_matplotlib(layer, norm):
    """`image_stack.normalize` gives the same values as the matplotlib norm,
    clipped to 0 ... 1 (masked and NaN -> 0), to round-off precision. Covers the
    fast numpy path (`LogNorm`, `Normalize` with clip=True) and the fallback to
    matplotlib (other norms, clip=False). The layer contains NaN, 0, negative
    values, and values outside the limits."""
    ref = np.clip(np.ma.filled(norm(layer), np.nan).astype(float), 0, 1)
    ref[np.isnan(ref)] = 0.0
    np.testing.assert_allclose(image_stack.normalize(
        layer, norm), ref, rtol=1e-14, atol=0)


def _old_layers2image(layer, colors, bg=255):
    """the previous implementation (single colors only): one masked image per material"""
    n = layer.shape[-1]
    im = [image_stack.color_replace(layer, c_old, c_new)
          for c_old, c_new in zip(np.eye(n, dtype=int), colors)]
    im += [image_stack.color_replace(layer, np.zeros(n,
                                     dtype=int), bg * np.ones(3, dtype=int))]
    return np.array(im).sum(0).astype(np.uint8)


@pytest.fixture
def dithered(rng):
    """3 materials, at most one per pixel, some pixels empty"""
    return fmodule.dither_colors(rng.uniform(0, 0.3, (50, 60, 3))).astype(int)


@pytest.mark.parametrize('colors', [
    None,
    [[0, 255, 255], [255, 0, 255], [255, 255, 0]],
])
def test_layers2image_matches_old(dithered, colors):
    """the palette lookup in `layers2image` gives exactly the image of the
    previous implementation (one masked image per material, summed up),
    with the default gray colors and with given colors"""
    im = image_stack.layers2image(dithered, None, 0, colors=colors)
    if colors is None:
        colors = (255 * np.linspace(0, 1, 3)[:, None] * np.ones(3)).astype(int)
    assert im.dtype == np.uint8 and im.shape == dithered.shape[:2] + (3,)
    np.testing.assert_array_equal(im, _old_layers2image(dithered, colors))


def test_layers2image_missing_color_is_black(dithered):
    """materials without a given color become black, empty pixels get the
    background `bg`"""
    im = image_stack.layers2image(
        dithered, None, 0, colors=[[10, 20, 30]], bg=200)
    assert np.all(im[dithered[..., 0] == 1] == [10, 20, 30])
    assert np.all(im[dithered[..., 1] == 1] == [0, 0, 0])
    assert np.all(im[dithered.sum(-1) == 0] == [200, 200, 200])


def test_layers2image_color_mix():
    """a material mixed from two colors gets them in the ratio given by `f`"""
    layer = np.ones((200, 200, 1), dtype=int)
    im = image_stack.layers2image(layer, None, 0, colors=[
                                  [[255, 0, 0], [0, 0, 255]]], f=[[0.2, 0.8]])
    red = np.all(im == [255, 0, 0], -1).mean()
    blue = np.all(im == [0, 0, 255], -1).mean()
    assert red + blue == 1
    assert abs(red - 0.2) < 0.01


# --- color detection and replacement in image stacks ------------------------

def test_pack_unpack_colors(rng):
    """packing RGB into one uint32 (r<<16 | g<<8 | b) and unpacking gives back
    the colors"""
    colors = rng.integers(0, 256, (100, 3)).astype(np.uint8)
    codes = image_stack.pack_colors(colors)
    assert codes.dtype == np.uint32
    assert image_stack.pack_colors([1, 2, 3]) == (1 << 16) + (2 << 8) + 3
    np.testing.assert_array_equal(image_stack.unpack_colors(codes), colors)


@pytest.fixture
def stack_imgs(rng):
    """(nx, ny, nz, 3) stack of 3 colors, plus one red voxel in a single layer"""
    palette = np.array([[255, 255, 255], [0, 0, 0], [0, 255, 255]], dtype=np.uint8)
    imgs = palette[rng.integers(0, 3, (20, 15, 12))]
    imgs[3, 4, 7] = [255, 0, 0]
    return imgs


def test_check_colors_finds_single_voxel(stack_imgs):
    """every layer is checked, so a color in a single voxel is found"""
    colors = image_stack.check_colors(stack_imgs)
    assert sorted(map(tuple, colors.tolist())) == sorted(
        [(255, 255, 255), (0, 0, 0), (0, 255, 255), (255, 0, 0)])
    # sorted by luma, brightest first
    assert colors[0].tolist() == [255, 255, 255] and colors[-1].tolist() == [0, 0, 0]


def test_replace_color(stack_imgs):
    """replacing black by green changes exactly the black voxels (compared to a
    simple numpy reference), and the palette is updated"""
    expected = stack_imgs.copy()
    expected[np.all(expected == [0, 0, 0], -1)] = [0, 128, 0]

    stack = image_stack.IStack(stack_imgs.copy())
    stack.replace_color(stack.color_index([0, 0, 0]), [0, 128, 0])
    np.testing.assert_array_equal(stack.imgs, expected)
    assert [0, 128, 0] in stack.colors.tolist() and [0, 0, 0] not in stack.colors.tolist()


def test_replace_color_mix(stack_imgs):
    """replacing black by a 30/70 mix of red and blue changes exactly the black
    voxels, into red and blue with about those fractions; other voxels stay"""
    black = np.all(stack_imgs == [0, 0, 0], -1)
    stack = image_stack.IStack(stack_imgs.copy())
    stack.replace_color_mix(stack.color_index([0, 0, 0]), [[255, 0, 0], [0, 0, 255]], f=[0.3, 0.7])

    np.testing.assert_array_equal(stack.imgs[~black], stack_imgs[~black])
    new = stack.imgs[black]
    red = np.all(new == [255, 0, 0], -1)
    blue = np.all(new == [0, 0, 255], -1)
    assert np.all(red | blue)
    assert abs(red.mean() - 0.3) < 0.05, red.mean()
    assert [0, 0, 0] not in stack.colors.tolist()

    with pytest.raises(ValueError, match='sum to 1'):
        stack.replace_color_mix(0, [[1, 2, 3], [4, 5, 6]], f=[0.5, 0.6])


def test_color_index(stack_imgs):
    """`color_index` gives the position of every palette color, and raises a
    ValueError for a color that is not in the stack"""
    stack = image_stack.IStack(stack_imgs)
    for i, color in enumerate(stack.colors):
        assert stack.color_index(color) == i
    with pytest.raises(ValueError, match='not in the stack'):
        stack.color_index([1, 2, 3])


def test_counts(stack_imgs):
    """counts[x, y, i] = number of voxels of color i in column (x, y)"""
    stack = image_stack.IStack(stack_imgs)
    expected = np.stack([np.all(stack_imgs == c, -1).sum(-1) for c in stack.colors], -1)
    np.testing.assert_array_equal(stack.counts, expected)
    assert stack.counts.sum() == stack_imgs[..., 0].size


def test_save_images_roundtrip(stack_imgs, tmp_path):
    """saving and reading back the images gives the same stack"""
    image_stack.IStack(stack_imgs).save_images(tmp_path / 'saved')
    assert len(list((tmp_path / 'saved').glob('slice_*.png'))) == stack_imgs.shape[2]
    np.testing.assert_array_equal(image_stack.IStack(tmp_path / 'saved').imgs, stack_imgs)


# --- dithering images with transparency (logos) -----------------------------

CLEAR = np.array([0, 128, 0])
PAL = np.array([[30, 30, 30], [220, 222, 216], [0, 89, 158]])


def test_fortran_dither_rgba():
    """opaque: a palette color stays itself, a gray mixes black and white;
    semi-transparent: the fraction of transparent pixels (index npal) is 1 - alpha"""
    pal = np.array([[0., 0, 0], [255, 255, 255]]).T
    opaque = np.ones((60, 50))
    assert np.all(fmodule.dither_rgba(np.full((3, 60, 50), 255.), opaque, pal) == 1)
    idx = fmodule.dither_rgba(np.full((3, 60, 50), 0.3 * 255), opaque, pal)
    assert abs(idx.mean() - 0.3) < 0.01
    idx = fmodule.dither_rgba(np.full((3, 60, 50), 255.), 0.25 * opaque, pal)
    assert abs((idx == 2).mean() - 0.75) < 0.01
    assert np.all(idx[idx != 2] == 1)


def _rgba(rgb, alpha, shape=(60, 50)):
    """constant RGBA test image with the given color and alpha (0...255)"""
    img = np.zeros((*shape, 4), dtype=np.uint8)
    img[..., :3] = rgb
    img[..., 3] = alpha
    return img


def test_dither_rgba_fully_transparent():
    """a fully transparent image becomes only the clear material and is not
    written at all (alpha 0), whatever its RGB values"""
    out = image_stack.dither_palette(_rgba([200, 10, 10], 0), PAL, transparent=CLEAR)
    assert np.all(out[..., :3] == CLEAR) and np.all(out[..., 3] == 0)


def test_dither_rgba_opaque_has_no_clear():
    """a fully opaque image in a palette color stays that color: no clear pixels"""
    out = image_stack.dither_palette(_rgba(PAL[2], 255), PAL, transparent=CLEAR)
    assert np.all(out[..., :3] == PAL[2]) and np.all(out[..., 3] == 255)


@pytest.mark.parametrize('alpha', [0.2, 0.5, 0.8])
def test_dither_rgba_alpha_gives_fraction_of_clear(alpha):
    """a uniformly semi-transparent image: the fraction of clear pixels is
    1 - alpha (within 2%), all other pixels have the image color (no darker
    palette colors mixed in), and every pixel is written"""
    out = image_stack.dither_palette(_rgba(PAL[2], round(alpha * 255)), PAL, transparent=CLEAR)
    clear = np.all(out[..., :3] == CLEAR, -1)
    assert abs(clear.mean() - (1 - alpha)) < 0.02
    assert np.all(out[~clear][:, :3] == PAL[2])   # the rest has the logo color
    assert np.all(out[..., 3] == 255)             # every pixel is written


def test_dither_rgba_ignores_rgb_under_zero_alpha(rng):
    """the RGB values of fully transparent pixels do not change anything"""
    img = _rgba(PAL[1], 255)
    img[:, 25:, 3] = 0
    noisy = img.copy()
    noisy[:, 25:, :3] = rng.integers(0, 256, noisy[:, 25:, :3].shape)
    a = image_stack.dither_palette(img, PAL, transparent=CLEAR)
    b = image_stack.dither_palette(noisy, PAL, transparent=CLEAR)
    np.testing.assert_array_equal(a, b)


def test_dither_rgba_needs_clear_for_transparency():
    """without a clear color, an image with transparency raises a ValueError,
    a fully opaque image works"""
    with pytest.raises(ValueError, match='transparent'):
        image_stack._dither_rgba(_rgba(PAL[2], 100), PAL)
    # fully opaque works without
    image_stack._dither_rgba(_rgba(PAL[2], 255), PAL)


# --- add_logo -----------------------------------------------------------------

@pytest.fixture
def logo_stack():
    """a stack filled with black material, the transparent color is white"""
    imgs = np.zeros((40, 30, 20, 3), dtype=np.uint8)
    imgs[0, 0, 0] = 255   # one white voxel, so that the palette contains white
    stack = image_stack.IStack(imgs)
    stack.empty_indices = [stack.color_index([255, 255, 255])]
    return stack


def _logo_image():
    """10 x 8 pixel RGBA image: left half opaque cyan, right quarter 50% transparent,
    the rest fully transparent (`_convert_image` rotates, so give it in image orientation)"""
    img = np.zeros((8, 10, 4), dtype=np.uint8)   # rows (height), columns (width)
    img[..., :3] = PAL[2]
    img[:, :5, 3] = 255
    img[:, 5:8, 3] = 128
    return img


def _add_logo(stack, **kwargs):
    # one voxel per image pixel: width = 10 * dx, height = 8 * d(second axis)
    """add `_logo_image` at voxel (5, 5, 5), one voxel per image pixel,
    2 voxels deep, with the palette `PAL`"""
    plane = kwargs.pop('plane', 'xz')
    d1, d2 = getattr(stack, 'd' + plane[0]), getattr(stack, 'd' + plane[1])
    pos = np.array([5 * stack.dx, 5 * stack.dy, 5 * stack.dz])
    stack.add_logo(_logo_image(), pos, 10 * d1, 2 * {'xy': stack.dz, 'xz': stack.dy, 'yz': stack.dx}[plane],
                   plane=plane, height=8 * d2, pal=PAL, **kwargs)


def test_add_logo_dithered(logo_stack):
    """dither mode: the opaque part of the logo is cyan, the 50% transparent part
    about half clear; the fully transparent part and everything outside the
    logo block stay unchanged"""
    before = logo_stack.imgs.copy()
    _add_logo(logo_stack)
    changed = np.any(logo_stack.imgs != before, -1)
    block = logo_stack.imgs[5:15, 5:7, 5:13]          # x, y (depth 2), z
    is_cyan = np.all(block == PAL[2], -1)
    is_clear = np.all(block == [255, 255, 255], -1)
    assert np.all(is_cyan[:5])                         # opaque part
    assert 0.3 < is_clear[5:8].mean() < 0.7            # 50% transparent part
    assert not np.any(changed[13:15, 5:7, 5:13])       # fully transparent part: unchanged
    assert not np.any(changed[:5]) and not np.any(changed[:, 7:])


@pytest.mark.parametrize('plane', ['xz', 'xy', 'yz'])
def test_add_logo_clear_front(logo_stack, plane):
    """with `clear_front`, the whole rectangle of the image (also its transparent
    part) is clear in front of the logo, up to the outside of the stack (front =
    small y for 'xz', large z for 'xy', large x for 'yz'); voxels beside the
    rectangle stay unchanged"""
    before = logo_stack.imgs.copy()
    _add_logo(logo_stack, plane=plane, clear_front=True)
    is_clear = np.all(logo_stack.imgs == [255, 255, 255], -1)
    changed = np.any(logo_stack.imgs != before, -1)
    # the image rectangle is 10 x 8 voxels at (5, 5): the logo's first axis 5:15, second 5:13
    if plane == 'xz':
        front = is_clear[5:15, :5, 5:13]
        beside = [changed[15:, :5], changed[:5, :5], changed[:, :5, 13:], changed[:, :5, :5]]
    elif plane == 'xy':
        front = is_clear[5:15, 5:13, 7:]
        beside = [changed[15:, :, 7:], changed[:5, :, 7:], changed[:, 13:, 7:], changed[:, :5, 7:]]
    else:
        front = is_clear[7:, 5:15, 5:13]
        beside = [changed[7:, 15:], changed[7:, :5], changed[7:, :, 13:], changed[7:, :, :5]]
    assert np.all(front)
    assert not any(np.any(b) for b in beside)


def test_add_logo_needs_clear():
    """a stack without transparent color: dithering a logo with transparency, or
    `clear_front`, raise a ValueError asking for the clear color"""
    stack = image_stack.IStack(np.zeros((40, 30, 20, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match='transparent'):
        _add_logo(stack)
    with pytest.raises(ValueError, match='clear_front'):
        _add_logo(stack, clear_front=True, threshold=0.5)


def test_add_logo_threshold_unchanged(logo_stack):
    """threshold mode: binary colors from `pal`, every non-transparent pixel written"""
    _add_logo(logo_stack, threshold=0.5)
    block = logo_stack.imgs[5:15, 5:7, 5:13]
    assert np.all(block[:8] == PAL[0])        # cyan is dark: first palette color
    assert np.all(block[8:] == 0)             # fully transparent: still black material


def test_empty_colors_survive_palette_changes(logo_stack):
    """transparent colors are kept by value: new colors re-sort the palette,
    replacing a transparent color keeps it transparent"""
    assert logo_stack.colors[logo_stack.empty_indices].tolist() == [[255, 255, 255]]
    _add_logo(logo_stack)   # adds cyan (and brings in new palette entries)
    assert logo_stack.colors[logo_stack.empty_indices].tolist() == [[255, 255, 255]]
    logo_stack.replace_color(logo_stack.color_index([255, 255, 255]), [0, 128, 0])
    assert logo_stack.colors[logo_stack.empty_indices].tolist() == [[0, 128, 0]]

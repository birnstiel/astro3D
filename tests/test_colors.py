"""Tests of the normalization and of the conversion of dithered layers to images."""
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
    ref = np.array(norm(layer))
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
    im = image_stack.layers2image(dithered, None, 0, colors=colors)
    if colors is None:
        colors = (255 * np.linspace(0, 1, 3)[:, None] * np.ones(3)).astype(int)
    assert im.dtype == np.uint8 and im.shape == dithered.shape[:2] + (3,)
    np.testing.assert_array_equal(im, _old_layers2image(dithered, colors))


def test_layers2image_missing_color_is_black(dithered):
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
    expected = stack_imgs.copy()
    expected[np.all(expected == [0, 0, 0], -1)] = [0, 128, 0]

    stack = image_stack.IStack(stack_imgs.copy())
    stack.replace_color(stack.color_index([0, 0, 0]), [0, 128, 0])
    np.testing.assert_array_equal(stack.imgs, expected)
    assert [0, 128, 0] in stack.colors.tolist() and [0, 0, 0] not in stack.colors.tolist()


def test_color_index(stack_imgs):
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

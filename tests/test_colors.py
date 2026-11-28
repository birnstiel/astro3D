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

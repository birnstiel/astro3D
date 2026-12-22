"""Tests of the color-field mode: printable color maps, dithering to materials,
`process(color_data=...)`, and particles to grid (`particles_to_grid`)."""
import numpy as np
import pytest
from matplotlib.colors import Normalize
from PIL import Image

from astro3d import image_stack
from astro3d.image_stack import (VeroC_sRGB, VeroM_sRGB, VeroY_sRGB, material_palette, mix_materials,
                                 printable_cmap, dither_to_materials, srgb_to_linear, linear_to_srgb)

SIZE = dict(height=0.03, dpi_x=600, dpi_y=300, dpi_z=941)


def test_material_palette():
    """materials by letter, in the given order; unknown letters raise an error"""
    np.testing.assert_array_equal(material_palette('CMY'), [VeroC_sRGB, VeroM_sRGB, VeroY_sRGB])
    np.testing.assert_array_equal(material_palette([[1, 2, 3]]), [[1, 2, 3]])
    with pytest.raises(ValueError, match='unknown materials'):
        material_palette('CQ')


def test_linear_roundtrip():
    """sRGB -> linear -> sRGB gives the input back"""
    c = np.arange(256)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(c)), c, atol=1e-6)


def test_mix_materials():
    """a single material is its color; mixtures are averages in linear light"""
    np.testing.assert_allclose(mix_materials('C'), VeroC_sRGB, atol=1e-6)
    mix = mix_materials({'C': 1, 'M': 1})
    expected = linear_to_srgb((srgb_to_linear(VeroC_sRGB) + srgb_to_linear(VeroM_sRGB)) / 2)
    np.testing.assert_allclose(mix, expected)


def test_printable_cmap():
    """the color map runs through the given stops, in between it mixes linearly (in linear light)"""
    cmap = printable_cmap('CY', stops=['C', 'Y'], uniform=False, n=3)
    np.testing.assert_allclose(255 * np.array(cmap(0.0)[:3]), VeroC_sRGB, atol=1)
    np.testing.assert_allclose(255 * np.array(cmap(1.0)[:3]), VeroY_sRGB, atol=1)
    np.testing.assert_allclose(255 * np.array(cmap(0.5)[:3]), mix_materials({'C': 1, 'Y': 1}), atol=1)


@pytest.mark.parametrize('materials', ['CMY', 'CMYW', 'CMYK', 'CMYKW'])
def test_printable_cmap_uniform(materials):
    """the default maps get lighter (or stay equally light) along the map, and
    equal steps along the map are equal color differences (CIELAB). Only the
    steps across a stop are shorter: there the path turns, and the straight
    step cuts the corner."""
    cmap = printable_cmap(materials)
    lab = image_stack.linear_to_lab(srgb_to_linear(255 * cmap(np.linspace(0, 1, 256))[:, :3]))
    assert np.all(np.diff(lab[:, 0]) > -0.05)
    steps = np.linalg.norm(np.diff(lab, axis=0), axis=-1)
    off = np.abs(steps / np.median(steps) - 1) > 0.01
    assert off.sum() <= len(image_stack.PRINTABLE_STOPS[materials])
    assert steps.max() / np.median(steps) < 1.01


def test_printable_cmap_materials():
    """the stops may only use the given materials; the maps are registered in matplotlib"""
    from matplotlib import colormaps
    with pytest.raises(ValueError, match='not in'):
        printable_cmap('CMY', stops=['C', 'W'])
    with pytest.raises(ValueError, match='no default'):
        printable_cmap('CY')
    assert colormaps['printable'].name == 'printable' and 'printable_CMYW_r' in colormaps


def test_dither_to_materials():
    """the filling fraction sets the fraction of material pixels; a target color that
    is a 50/50 mixture of two materials gives about half of each"""
    pal = material_palette('CMY')
    n = 200
    fill = np.full((n, n), 0.3)
    rgb = np.broadcast_to(mix_materials({'C': 1, 'M': 1}), (n, n, 3))
    idx = dither_to_materials(rgb, fill, pal)
    assert abs(np.mean(idx < 3) - 0.3) < 0.01
    material = idx[idx < 3]
    assert abs(np.mean(material == 0) - 0.5) < 0.05 and abs(np.mean(material == 1) - 0.5) < 0.05
    # fully filled with a material color: only that material
    idx = dither_to_materials(np.broadcast_to(VeroY_sRGB, (n, n, 3)).astype(float), np.ones((n, n)), pal)
    assert np.all(idx == 2)


def _read(path):
    return {f.name: np.array(Image.open(f)) for f in sorted(path.glob('slice_*.png'))}


def test_process_color_data(small_cube, tmp_path, numthreads):
    """with `color_data`, the color follows the second field: here x, so cyan on the
    left (low x) and yellow on the right; threads give the same result as serial"""
    n = small_cube.shape[0]
    xx = np.broadcast_to(np.arange(n)[:, None, None], small_cube.shape)
    cmap = printable_cmap('CY', stops=['C', 'Y'])
    for t in [1, 4]:
        image_stack.process(np.ones_like(small_cube), output_dir=tmp_path / f't{t}', norm=Normalize(0, 1, clip=True),
                            n_threads=t, color_data=xx, color_norm=Normalize(0, n - 1), cmap=cmap, **SIZE)
    ref, res = _read(tmp_path / 't1'), _read(tmp_path / 't4')
    assert ref.keys() == res.keys() and len(ref) > 1
    for name in ref:
        np.testing.assert_array_equal(ref[name], res[name])
    img = next(iter(ref.values()))
    # completely filled (density 1), the left column cyan, the right column yellow
    assert np.all(img[:, 0] == VeroC_sRGB) and np.all(img[:, -1] == VeroY_sRGB)


def test_color_mode_errors(small_cube, tmp_path):
    """the clear material (`bg`) must not be a material color, and a color field
    cannot be combined with contour levels"""
    kw = dict(output_dir=tmp_path / 's', norm=Normalize(0, 1, clip=True), color_data=small_cube, **SIZE)
    with pytest.raises(ValueError, match='also a material'):
        image_stack.process(small_cube, materials='CMYW', bg=255, **kw)
    with pytest.raises(ValueError, match='cannot be combined'):
        image_stack.process(small_cube, levels=[0.5], sigmas=[0.1], **kw)
    with pytest.raises(ValueError, match='same shape'):
        image_stack.process(small_cube, **{**kw, 'color_data': small_cube[:-1]})


@pytest.mark.parametrize('cmap', ['printable_CMYW', 'printable_CMYW_r', printable_cmap('CMYW')])
def test_materials_from_cmap(small_cube, tmp_path, cmap):
    """the materials follow the printable color map: `printable_CMYW` prints white
    (with black as clear), a mismatch with given `materials` is an error"""
    n = small_cube.shape[0]
    xx = np.broadcast_to(np.arange(n)[:, None, None], small_cube.shape)
    kw = dict(norm=Normalize(0, 1, clip=True), color_data=xx, color_norm=Normalize(0, n - 1), cmap=cmap, **SIZE)
    image_stack.process(np.ones_like(small_cube), output_dir=tmp_path, bg=0, **kw)
    imgs = np.array(list(_read(tmp_path).values()))
    assert np.all(imgs == 255, axis=-1).mean() > 0.02  # white voxels at the end of the map
    with pytest.raises(ValueError, match="needs the materials 'CMYW'"):
        image_stack.process(np.ones_like(small_cube), output_dir=tmp_path, bg=0, materials='CMY', **kw)


def test_particles_to_grid_single():
    """a single particle: the density integrates to 1, the mean field is its value"""
    grid, rho, means = image_stack.particles_to_grid([0.0], [0.0], [0.0], [0.4], fields={'m': [3.0]},
                                                     n=41, bounds=[(-1, 1)] * 3)
    dx = grid[0][1] - grid[0][0]
    assert rho.shape == (41, 41, 41)
    np.testing.assert_allclose(rho.sum() * dx**3, 1, rtol=0.02)
    np.testing.assert_allclose(means['m'], 3.0)
    assert np.unravel_index(rho.argmax(), rho.shape) == (20, 20, 20)


def test_particles_to_grid_mean():
    """two overlapping particles: the mean field is between their values, weighted
    by their densities; the grid spacing is the same along all axes"""
    grid, rho, means = image_stack.particles_to_grid([-0.2, 0.2], [0, 0], [0, 0], [0.4, 0.4],
                                                     fields={'m': [1.0, 2.0]}, n=41,
                                                     bounds=[(-1, 1), (-0.5, 0.5), (-0.5, 0.5)])
    assert [len(g) for g in grid] == [41, 21, 21]
    m = means['m']
    assert m[10, 10, 10] < 1.5 < m[30, 10, 10]
    np.testing.assert_allclose(m[20, 10, 10], 1.5, atol=1e-6)

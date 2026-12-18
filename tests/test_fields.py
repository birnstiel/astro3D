"""Tests of several density fields, each printed in its own material
(`process({'gas': ..., 'dust': ...})`), and of colors given as material letters."""
import numpy as np
import pytest
from matplotlib.colors import Normalize
from PIL import Image

from astro3d import cli, image_stack
from astro3d.image_stack import VeroB_sRGB, VeroC_sRGB, VeroM_sRGB, VeroY_sRGB, material_recipe
from astro3d.slicing import layers2image

WHITE = (255, 255, 255)
# 0.3 cm cube: 71 x 35 voxels per layer; only a few layers are computed
SIZE = dict(height=0.3, iz=[10, 50, 90])
LIN = Normalize(0, 1, clip=True)


def _read(path):
    """all slices in `path` as one array (n, ny, nx, 3)"""
    return np.array([np.array(Image.open(f)) for f in sorted(path.glob('slice_*.png'))])


def _fraction(imgs, color):
    return np.all(imgs == color, axis=-1).mean()


def test_material_recipe():
    """letters count once each; dicts are normalized; RGB colors are used as they are"""
    colors, f = material_recipe('K')
    np.testing.assert_array_equal(colors, [VeroB_sRGB])
    np.testing.assert_allclose(f, [1])
    colors, f = material_recipe('CCY')
    np.testing.assert_array_equal(colors, [VeroC_sRGB, VeroY_sRGB])
    np.testing.assert_allclose(f, [2 / 3, 1 / 3])
    colors, f = material_recipe({'M': 3, 'Y': 1})
    np.testing.assert_array_equal(colors, [VeroM_sRGB, VeroY_sRGB])
    np.testing.assert_allclose(f, [0.75, 0.25])
    colors, f = material_recipe([10, 20, 30])
    np.testing.assert_array_equal(colors, [[10, 20, 30]])
    with pytest.raises(ValueError, match='unknown materials'):
        material_recipe('CQ')
    with pytest.raises(ValueError, match='invalid fractions'):
        material_recipe({'C': 0})


def test_layers2image_letters(rng):
    """material letters in `colors`: 'K' is black, 'CY' half cyan and half yellow voxels"""
    layer = np.zeros((100, 100, 2), dtype=int)
    layer[:, :50, 0] = 1
    layer[:, 50:, 1] = 1
    np.random.seed(1)
    im = layers2image(layer, None, 0, colors=['K', 'CY'])
    assert np.all(im[:, :50] == VeroB_sRGB)
    right = im[:, 50:]
    assert np.all(np.all(right == VeroC_sRGB, -1) | np.all(right == VeroY_sRGB, -1))
    assert _fraction(right, VeroC_sRGB) == pytest.approx(0.5, abs=0.03)


def test_single_field_as_list(small_cube, tmp_path):
    """one field in a list gives the same slices as the plain array"""
    image_stack.process(small_cube, output_dir=tmp_path / 'a', **SIZE)
    image_stack.process([small_cube], output_dir=tmp_path / 'b', **SIZE)
    np.testing.assert_array_equal(_read(tmp_path / 'a'), _read(tmp_path / 'b'))


def test_two_fields_disjoint(small_cube, tmp_path):
    """two fields in separate halves: each half only has its material, with the
    fraction fill * norm(density)"""
    left = np.zeros_like(small_cube)
    left[:8] = 1.0
    right = 1.0 - left
    image_stack.process({'gas': left, 'dust': right}, output_dir=tmp_path, norm=LIN,
                        fill=[0.3, 0.6], colors=['C', 'M'], **SIZE)
    imgs = _read(tmp_path)
    nx = imgs.shape[2]
    # away from the middle (interpolation between the halves)
    lhs, rhs = imgs[:, :, :nx // 2 - 3], imgs[:, :, nx // 2 + 3:]
    assert {tuple(c) for c in lhs.reshape(-1, 3)} == {tuple(VeroC_sRGB), WHITE}
    assert {tuple(c) for c in rhs.reshape(-1, 3)} == {tuple(VeroM_sRGB), WHITE}
    assert _fraction(lhs, VeroC_sRGB) == pytest.approx(0.3, abs=0.02)
    assert _fraction(rhs, VeroM_sRGB) == pytest.approx(0.6, abs=0.02)


@pytest.mark.parametrize('by_name', [False, True])
def test_overlapping_fields_share(small_cube, tmp_path, by_name):
    """overlapping fields with different units and norms keep their fractions
    (they add up to less than 1); norms, fills and colors can be given by name"""
    gas, dust = np.full_like(small_cube, 10.0), np.full_like(small_cube, 1e-3)
    norm = [Normalize(0, 10, clip=True), Normalize(0, 1e-3, clip=True)]
    fill, colors = [0.3, 0.5], ['K', 'Y']
    if by_name:
        norm, fill, colors = (dict(zip(['gas', 'dust'], v)) for v in (norm, fill, colors))
    image_stack.process({'gas': gas, 'dust': dust}, output_dir=tmp_path, norm=norm, fill=fill,
                        colors=colors, **SIZE)
    imgs = _read(tmp_path)
    assert _fraction(imgs, VeroB_sRGB) == pytest.approx(0.3, abs=0.02)
    assert _fraction(imgs, VeroY_sRGB) == pytest.approx(0.5, abs=0.02)


def test_vmin_vmax_per_field(small_cube, tmp_path):
    """`vmin`/`vmax` can be given per field: the same field with a doubled upper
    limit gives about half the material"""
    field = np.full_like(small_cube, 0.5)
    image_stack.process([field, field], output_dir=tmp_path, norm='lin', vmin=0, vmax=[0.5, 1.0],
                        fill=[0.4, 0.4], colors=['C', 'M'], **SIZE)
    imgs = _read(tmp_path)
    assert _fraction(imgs, VeroC_sRGB) == pytest.approx(0.4, abs=0.02)
    assert _fraction(imgs, VeroM_sRGB) == pytest.approx(0.2, abs=0.02)


def test_fields_errors(small_cube, tmp_path):
    kw = dict(output_dir=tmp_path, **SIZE)
    two = {'gas': small_cube, 'dust': small_cube}
    with pytest.raises(ValueError, match='same shape'):
        image_stack.process([small_cube, small_cube[:8]], **kw)
    with pytest.raises(ValueError, match='2 fields, but 3 entries in `norm`'):
        image_stack.process(two, norm=[LIN] * 3, **kw)
    with pytest.raises(ValueError, match=r"`fill` has no entry for \['dust'\]"):
        image_stack.process(two, fill={'gas': 0.5}, **kw)
    with pytest.raises(ValueError, match='only 1 colors'):
        image_stack.process(two, colors=['K'], **kw)
    with pytest.raises(ValueError, match='cannot be combined'):
        image_stack.process(two, levels=[0.5], sigmas=[0.1], **kw)
    with pytest.raises(ValueError, match='cannot be combined'):
        image_stack.process(two, color_data=small_cube, **kw)


def test_cli_fields(small_cube, tmp_path):
    """`--key` with several arrays prints each in its own color (`--colors`)"""
    left = np.zeros_like(small_cube)
    left[:8] = 1.0
    np.savez(tmp_path / 'disk.npz', gas=left, dust=1 - left, other=left)
    cli.main(['process', str(tmp_path / 'disk.npz'), str(tmp_path / 'out'), '--key', 'gas', 'dust',
              '--colors', 'K', 'CY', '--fill', '0.3', '0.5', '--norm', 'lin', '--vmin', '0', '--vmax', '1',
              '--height', '0.3', '--layers', '50'])
    imgs = _read(tmp_path / 'out')
    colors = {tuple(c) for c in imgs.reshape(-1, 3)}
    assert colors == {tuple(VeroB_sRGB), tuple(VeroC_sRGB), tuple(VeroY_sRGB), WHITE}

    with pytest.raises(SystemExit, match='2 arrays, but 3 colors'):
        cli.main(['process', str(tmp_path / 'disk.npz'), str(tmp_path / 'out'), '--key', 'gas', 'dust',
                  '--colors', 'K', 'C', 'M'])


def test_norm_without_clip(small_cube, tmp_path):
    """a norm without clip=True gives the same slices: values outside of 0 ... 1
    (above vmax, or zeros in a log norm) are clipped, instead of spreading the
    dithering error over the whole layer"""
    from matplotlib.colors import LogNorm
    data = small_cube.copy()
    data[:4] = 0.0
    image_stack.process(data, output_dir=tmp_path / 'a', norm=LogNorm(0.1, 0.5, clip=True), **SIZE)
    image_stack.process(data, output_dir=tmp_path / 'b', norm=LogNorm(0.1, 0.5), **SIZE)
    np.testing.assert_array_equal(_read(tmp_path / 'a'), _read(tmp_path / 'b'))

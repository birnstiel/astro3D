"""End-to-end tests: data cube -> PNG slices -> image stack.

Tests marked `xfail(strict=True)` document known bugs. Once a bug is fixed,
the test unexpectedly passes, pytest reports a failure, and the marker
should be removed.
"""
import numpy as np
import pytest
from matplotlib.colors import Normalize
from PIL import Image

from astro3d import fmodule, image_stack

# print size: height=0.03 cm at 941 dpi gives 11 layers
SIZE = dict(height=0.03, dpi_x=600, dpi_y=300, dpi_z=941)


@pytest.fixture
def slices(small_cube, tmp_path):
    """slices of the 16^3 test cube (`small_cube`), written by `process`
    with a linear norm (height 0.03 cm = 11 layers)"""
    out = tmp_path / 'slices'
    norm = Normalize(vmin=0, vmax=small_cube.max())
    image_stack.process(small_cube, output_dir=out, norm=norm, **SIZE)
    return out


def test_process_writes_slices(slices):
    """`process` writes one PNG per printer layer: n = dpi_z * height / 2.54"""
    files = sorted(slices.glob('slice_*.png'))
    assert len(files) == int(SIZE['dpi_z'] * SIZE['height'] / 2.54)


def test_printer_grid():
    """`printer_grid` keeps the aspect ratio and range of the data grid, gives
    the requested height, has even x/y sizes, and matches the slices of `process`"""
    x = np.linspace(0, 2, 30)
    y = np.linspace(-1, 0, 20)
    z = np.linspace(0, 1, 10)
    x2, y2, z2 = image_stack.printer_grid(x, y, z, 2.0, dpi_x=600, dpi_y=300, dpi_z=940)

    assert len(z2) == int(940 * 2.0 / 2.54)
    assert len(x2) % 2 == 0 and len(y2) % 2 == 0
    # printed size: width = 2 x height, depth = 1 x height
    np.testing.assert_allclose(len(x2) * 2.54 / 600, 4.0, atol=2 * 2.54 / 600)
    np.testing.assert_allclose(len(y2) * 2.54 / 300, 2.0, atol=2 * 2.54 / 300)
    for a, a2 in [(x, x2), (y, y2), (z, z2)]:
        assert (a2[0], a2[-1]) == (a[0], a[-1])


def test_process_uses_printer_grid(slices, small_cube):
    """the images written by `process` have the size of `printer_grid`"""
    n = np.arange(small_cube.shape[0])
    x2, y2, z2 = image_stack.printer_grid(n, n, n, **SIZE)
    img = np.array(Image.open(sorted(slices.glob('slice_*.png'))[0]))
    assert img.shape[:2] == (len(y2), len(x2))
    assert len(list(slices.glob('slice_*.png'))) == len(z2)


def test_image_stack_from_slices(slices):
    """the written slices read back as `IStack`: a 4D uint8 array with one
    layer per file and only a few colors (dithered black/white)"""
    stack = image_stack.IStack(slices)
    n_files = len(list(slices.glob('slice_*.png')))
    assert stack.imgs.ndim == 4
    assert stack.imgs.shape[2] == n_files
    assert stack.imgs.dtype == np.uint8
    colors = image_stack.check_colors(stack.imgs, stride=1)
    assert 1 <= len(colors) <= 8


def _read_slices(path):
    """all slice images in `path`, as {file name: array}"""
    return {f.name: np.array(Image.open(f)) for f in sorted(path.glob('slice_*.png'))}


@pytest.mark.parametrize('norm', ['log', 'lin', None])
def test_process_norm_string(small_cube, tmp_path, norm):
    """the norm can be given as string ('log', 'lin') or as None (= log)"""
    image_stack.process(small_cube, output_dir=tmp_path / 's', norm=norm, **SIZE)
    assert len(list((tmp_path / 's').glob('slice_*.png'))) > 0


def test_process_does_not_modify_norm(small_cube, tmp_path):
    """`process` sets the limits on a copy of the norm: the norm passed in
    keeps vmin = vmax = None"""
    norm = Normalize()
    image_stack.process(small_cube, output_dir=tmp_path / 's', norm=norm, vmin=0, vmax=1, **SIZE)
    assert norm.vmin is None and norm.vmax is None


def test_process_with_grid(small_cube, slices, tmp_path):
    """physical grid coordinates give the same slices as the default index grid"""
    x = np.linspace(-3, 5, small_cube.shape[0])
    norm = Normalize(vmin=0, vmax=small_cube.max())
    image_stack.process(small_cube, output_dir=tmp_path / 's', norm=norm, x=x, y=x, z=x, **SIZE)
    ref = _read_slices(slices)
    res = _read_slices(tmp_path / 's')
    assert ref.keys() == res.keys()
    for name in ref:
        np.testing.assert_array_equal(ref[name], res[name])


def test_process_single_layer(small_cube, slices, tmp_path):
    """a selected layer is named by its index in the full stack"""
    norm = Normalize(vmin=0, vmax=small_cube.max())
    image_stack.process(small_cube, output_dir=tmp_path / 's', norm=norm, iz=[5], **SIZE)
    res = _read_slices(tmp_path / 's')
    assert list(res) == ['slice_0005.png']
    np.testing.assert_array_equal(res['slice_0005.png'], _read_slices(slices)['slice_0005.png'])


def test_process_threads_match_serial(small_cube, tmp_path, numthreads):
    """slices computed in parallel threads are identical to serial ones,
    and the fortran thread count is restored afterwards"""
    norm = Normalize(vmin=0, vmax=small_cube.max())
    fmodule.numthreads = 3
    for n in [1, 4]:
        image_stack.process(small_cube, output_dir=tmp_path / f't{n}', norm=norm,
                            n_threads=n, **SIZE)
        assert int(fmodule.numthreads) == 3
    ref = _read_slices(tmp_path / 't1')
    res = _read_slices(tmp_path / 't4')
    assert ref.keys() == res.keys() and len(ref) > 1
    for name in ref:
        np.testing.assert_array_equal(ref[name], res[name])


def test_process_colors_and_streamlines(small_cube, tmp_path, numthreads):
    """`process` passes color levels and streamlines on to `makeslice`:
    the slices contain the level colors and the streamline color, and
    parallel threads give the same result as serial processing"""
    norm = Normalize(vmin=0, vmax=small_cube.max())
    red, blue, green = [255, 0, 0], [0, 0, 255], [0, 255, 0]
    # a straight vertical line through the center of the cube. The test print
    # has only 8 x 4 pixels per layer, so the radius needs to be large.
    line = np.column_stack((np.full(20, 7.5), np.full(20, 7.5), np.linspace(-1, 16, 20)))
    for n in [1, 4]:
        image_stack.process(small_cube, output_dir=tmp_path / f't{n}', norm=norm, n_threads=n,
                            levels=[0.3, 0.7], sigmas=[0.1, 0.1], fill=1.0,
                            colors=[red, blue, green], streamlines=[line], radius=3.0, **SIZE)
    ref = _read_slices(tmp_path / 't1')
    res = _read_slices(tmp_path / 't4')
    assert ref.keys() == res.keys() and len(ref) > 1
    for name in ref:
        np.testing.assert_array_equal(ref[name], res[name])

    colors = {tuple(c) for img in ref.values() for c in img.reshape(-1, 3)}
    assert colors == {(255, 255, 255), tuple(red), tuple(blue), tuple(green)}
    # the streamline crosses every layer
    assert all((img == green).all(-1).any() for img in ref.values())


@pytest.mark.xfail(raises=AttributeError, strict=True,
                   reason='known bug: calls removed fmodule.point_cloud_colored')
def test_point_cloud_alpha(rng):
    """known bug (xfail): `image_stack_from_point_cloud(alpha_method=True)`
    calls the removed `fmodule.point_cloud_colored`"""
    xi, yi, zi = rng.uniform(0, 1, (3, 50))
    image_stack.image_stack_from_point_cloud(
        xi, yi, zi, n=8, weights=rng.uniform(0, 1, (50, 4)), alpha_method=True)


@pytest.mark.xfail(raises=TypeError, strict=True,
                   reason='known bug: passes unknown `nweights` to fmodule.point_cloud')
def test_point_cloud(rng):
    """known bug (xfail): `image_stack_from_point_cloud` passes the unknown
    keyword `nweights` to `fmodule.point_cloud`"""
    xi, yi, zi = rng.uniform(0, 1, (3, 50))
    image_stack.image_stack_from_point_cloud(xi, yi, zi, n=8)


def test_empty_indices():
    """setting, resetting, and negative indices of the transparent colors"""
    imgs = np.full((6, 5, 4, 3), 255, dtype=np.uint8)
    imgs[:3] = [255, 0, 0]                 # red in half of the volume, in every layer
    stack = image_stack.IStack(imgs)
    assert stack.ncol == 2 and len(stack.empty_indices) == 0
    opaque = stack.get_view(view='xy')[0]

    stack.empty_indices = -1               # last color
    assert list(stack.empty_indices) == [stack.ncol - 1]
    assert not np.allclose(stack.get_view(view='xy')[0], opaque)

    stack.empty_indices = []               # reset: nothing transparent
    assert len(stack.empty_indices) == 0
    np.testing.assert_allclose(stack.get_view(view='xy')[0], opaque)

    with pytest.raises(ValueError):
        stack.empty_indices = [2]
    stack.show_info(empty_indices=np.array([0]))  # an array argument works


# --- views of image stacks ---------------------------------------------------

@pytest.fixture
def saved_stack(rng, tmp_path):
    """a random 3-color stack, saved as PNGs: `IStack` reads it back as a view
    with flipped y axis (negative stride)"""
    palette = np.array([[255, 255, 255], [0, 0, 0], [0, 255, 255]], dtype=np.uint8)
    imgs = palette[rng.integers(0, 3, (24, 16, 40))]
    image_stack.IStack(imgs).save_images(tmp_path / 'saved')
    return image_stack.IStack(tmp_path / 'saved'), imgs


@pytest.mark.parametrize('backward', [False, True])
@pytest.mark.parametrize('view', ['xy', 'xz', 'yz'])
def test_views_of_flipped_stack(saved_stack, view, backward):
    """a stack read from files (flipped y axis, rendered without copy) gives the
    same views as the same data as plain (C-ordered) array"""
    stack, imgs = saved_stack
    assert stack.imgs.strides[1] < 0
    stack.empty_indices = [stack.color_index([255, 255, 255])]
    plain = image_stack.IStack(np.ascontiguousarray(imgs))
    plain.empty_indices = [plain.color_index([255, 255, 255])]
    a, extent_a, _ = stack.get_view(view=view, backward=backward)
    b, extent_b, _ = plain.get_view(view=view, backward=backward)
    np.testing.assert_array_equal(a, b)
    assert extent_a == extent_b


def test_view_does_not_copy_stack(rng, tmp_path):
    """rendering a view of a stack read from files allocates much less memory
    than the stack itself (f2py used to copy the whole stack per view).
    The stack is 40^3, so that the rendered images are small compared to it."""
    import tracemalloc
    imgs = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)[rng.integers(0, 2, (40, 40, 40))]
    image_stack.IStack(imgs).save_images(tmp_path / 'big')
    stack = image_stack.IStack(tmp_path / 'big')
    stack.colors
    tracemalloc.start()
    for view in ['xy', 'xz', 'yz']:
        stack.get_view(view=view)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.5 * stack.imgs.nbytes


# --- density2color -----------------------------------------------------------

def _density2color(small_cube, **kwargs):
    """color density of layer 5 of the test cube (16 layers, linear norm 0...max)"""
    x = np.arange(16.0)
    data = np.asfortranarray(small_cube, dtype=float)
    norm = Normalize(0, small_cube.max(), clip=True)
    return image_stack.density2color(
        5, x, lambda c: fmodule.interpolate(x, x, x, data, c), (x, x, x), norm, None, **kwargs)


def test_density2color_clip_range(small_cube):
    """without levels (direct mapping), `clip=(lower, upper)` limits the color density"""
    full = _density2color(small_cube)
    clipped = _density2color(small_cube, clip=(0.2, 0.6))
    assert full.min() < 0.2 and full.max() > 0.6   # the clipping changes something
    np.testing.assert_allclose(clipped, np.clip(full, 0.2, 0.6))
    with pytest.raises(ValueError, match='lower, upper'):
        _density2color(small_cube, clip=3)


def test_density2color_levels_clip(small_cube):
    """with levels, `clip` cuts off each color at `clip` sigmas from its level"""
    kw = dict(levels=[0.5], sigmas=[0.05])
    wide = _density2color(small_cube, **kw)
    cut = _density2color(small_cube, clip=1.0, **kw)
    dist = np.abs(_density2color(small_cube) - 0.5)[..., None]
    assert np.all(cut[dist > 0.05] == 0)                      # beyond 1 sigma: no color
    np.testing.assert_allclose(cut[dist <= 0.05], wide[dist <= 0.05])

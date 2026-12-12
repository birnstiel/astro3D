"""Tests of the 3D viewer (`astro3d.viewer`, `IStack.show_3d`) and the command line interface."""
import base64
import gzip
import json
import re

import numpy as np
import pytest
from PIL import Image

from astro3d import cli, image_stack
from astro3d.viewer import stack_volume

WHITE, RED, BLUE = [255, 255, 255], [255, 0, 0], [0, 0, 255]
# voxel size of the printer (cm): 600 x 300 dpi, 27 micron layers
VOXEL = [2.54 / 600, 2.54 / 300, 2.54 / 940]


@pytest.fixture
def imgs():
    """a 24 x 12 x 36 stack (one 0.25 mm cell = 6 x 3 x 9 voxels): white (empty),
    a red block filling the cells of the first x half, and one blue voxel"""
    imgs = np.full((24, 12, 36, 3), 255, dtype=np.uint8)
    imgs[:12] = RED
    imgs[20, 5, 30] = BLUE
    return imgs


def _decode(viewer):
    """the volume and the metadata embedded in a viewer page"""
    meta = json.loads(re.search(r'const META = (\{.*?\});', viewer.html).group(1))
    data = re.search(r"const DATA = '([A-Za-z0-9+/=]*)';", viewer.html).group(1)
    raw = np.frombuffer(gzip.decompress(base64.b64decode(data)), dtype=np.uint8)
    return raw.reshape(*meta['shape'][::-1], 4), meta


def test_stack_volume(imgs):
    """cells hold the mean color of the filled voxels and sqrt(filling fraction);
    the array is ordered (z, y, x) and the size is in cm"""
    vol, size = stack_volume(imgs, VOXEL, [WHITE])
    assert vol.shape == (4, 4, 4, 4)
    np.testing.assert_allclose(size, np.array([24, 12, 36]) * VOXEL)
    # red half: completely filled
    assert np.all(vol[:, :, :2, 3] == 255) and np.all(vol[:, :, :2, :3] == RED)
    # the cell with the blue voxel (x=20 -> 3, y=5 -> 1, z=30 -> 3): 1 of 162 voxels
    np.testing.assert_allclose(vol[3, 1, 3, 3], 255 * np.sqrt(1 / 162), atol=0.5)
    np.testing.assert_array_equal(vol[3, 1, 3, :3], BLUE)
    # all other cells of that half are empty
    alpha = vol[:, :, 2:, 3].copy()
    alpha[3, 1, 1] = 0
    assert np.all(alpha == 0)


def test_show_3d(imgs, tmp_path):
    """`show_3d` uses the transparent colors of the stack, embeds the volume in
    the page, saves it, and shows inline (iframe) in Jupyter"""
    stack = image_stack.IStack(imgs)
    stack.empty_indices = [stack.color_index(WHITE)]
    viewer = stack.show_3d(tmp_path / 'view.html')
    vol, meta = _decode(viewer)
    np.testing.assert_array_equal(vol, stack_volume(imgs, VOXEL, [WHITE])[0])
    assert meta['shape'] == [4, 4, 4]
    assert (tmp_path / 'view.html').read_text() == viewer.html
    assert viewer._repr_html_().startswith('<iframe srcdoc=')

    # transparent colors can also be given as index or color
    v2 = stack.show_3d(empty=[stack.color_index(WHITE)])
    v3 = stack.show_3d(empty=[WHITE])
    assert v2.html == v3.html == viewer.html


def test_show_3d_needs_empty(imgs):
    """without transparent colors, `show_3d` raises an error listing the colors"""
    stack = image_stack.IStack(imgs)
    with pytest.raises(ValueError, match=r'(?s)no transparent colors.*255,   0,   0'):
        stack.show_3d()


def _write_stack(imgs, path):
    """save `imgs` as slice images, as `process` does"""
    stack = image_stack.IStack(imgs)
    stack.save_images(path)
    return path


def test_cli_process(small_cube, tmp_path):
    """`astro3d process` slices a .npy file into images"""
    np.save(tmp_path / 'cube.npy', small_cube)
    cli.main(['process', str(tmp_path / 'cube.npy'), str(tmp_path / 'out'), '--height', '0.03',
              '--norm', 'lin', '--vmin', '0'])
    files = sorted((tmp_path / 'out').glob('slice_*.png'))
    assert len(files) == int(940 * 0.03 / 2.54)
    assert set(np.unique(np.array(Image.open(files[0])))) <= {0, 255}


def test_cli_process_npz_needs_key(small_cube, tmp_path):
    """an .npz file with several arrays needs `--key`"""
    np.savez(tmp_path / 'cube.npz', a=small_cube, b=small_cube)
    with pytest.raises(SystemExit, match='--key'):
        cli.main(['process', str(tmp_path / 'cube.npz'), str(tmp_path / 'out')])
    cli.main(['process', str(tmp_path / 'cube.npz'), str(tmp_path / 'out'), '--key', 'b',
              '--height', '0.03', '--layers', '0:2'])
    assert len(list((tmp_path / 'out').glob('slice_*.png'))) == 2


def test_cli_view(imgs, tmp_path, capsys):
    """`astro3d view` writes the viewer; without `--empty` and without a terminal
    it stops with the color table"""
    folder = _write_stack(imgs, tmp_path / 'stack')
    cli.main(['view', str(folder), '--empty', '255,255,255', '--no-open', '-o', str(tmp_path / 'v.html')])
    assert 'const DATA' in (tmp_path / 'v.html').read_text()

    with pytest.raises(SystemExit, match='--empty'):
        cli.main(['view', str(folder), '--no-open'])
    assert '255, 255, 255' in capsys.readouterr().out


def test_cli_info(imgs, tmp_path, capsys):
    """`astro3d info` prints the size and the color table"""
    folder = _write_stack(imgs, tmp_path / 'stack')
    cli.main(['info', str(folder), '--empty', '255,255,255'])
    out = capsys.readouterr().out
    assert '24 x 12 x 36 voxels' in out and '(transparent)' in out


def test_cli_process_color(small_cube, tmp_path):
    """`--color-key` selects the field that sets the color: the slices contain
    only the materials and the clear color (white)"""
    np.savez(tmp_path / 'cube.npz', rho=small_cube, temp=small_cube**2)
    cli.main(['process', str(tmp_path / 'cube.npz'), str(tmp_path / 'out'), '--key', 'rho',
              '--color-key', 'temp', '--height', '0.03', '--norm', 'lin', '--vmin', '0',
              '--vmax', str(small_cube.max())])
    imgs = np.array([np.array(Image.open(f)) for f in sorted((tmp_path / 'out').glob('slice_*.png'))])
    colors = {tuple(c) for c in imgs.reshape(-1, 3)}
    allowed = {tuple(c) for c in image_stack.material_palette('CMY')} | {(255, 255, 255)}
    assert colors <= allowed and len(colors) > 2


def test_cli_process_particles(rng, tmp_path):
    """particles in a .csv file (columns named in the first line) are deposited
    onto a grid and sliced, colored by one of the columns"""
    n = 300
    table = np.column_stack([rng.uniform(-1, 1, (n, 3)), np.full(n, 0.2), rng.uniform(1, 3, n)])
    np.savetxt(tmp_path / 'p.csv', table, delimiter=',', header='x,y,z,hsml,mach')
    cli.main(['process', str(tmp_path / 'p.csv'), str(tmp_path / 'out'), '--color-key', 'mach',
              '--grid-n', '32', '--height', '0.05'])
    assert len(list((tmp_path / 'out').glob('slice_*.png'))) == int(940 * 0.05 / 2.54)
    with pytest.raises(SystemExit, match='no column'):
        cli.main(['process', str(tmp_path / 'p.csv'), str(tmp_path / 'out'), '--color-key', 'temp'])

    # the same particles in an .npz file give the same slices
    np.savez(tmp_path / 'p.npz', **{k: table[:, i] for i, k in enumerate(['x', 'y', 'z', 'hsml', 'mach'])})
    cli.main(['process', str(tmp_path / 'p.npz'), str(tmp_path / 'out2'), '--color-key', 'mach',
              '--grid-n', '32', '--height', '0.05'])
    for f in sorted((tmp_path / 'out').glob('slice_*.png')):
        np.testing.assert_array_equal(np.array(Image.open(f)), np.array(Image.open(tmp_path / 'out2' / f.name)))

"""Command line interface: `astro3d process`, `astro3d view`, `astro3d info`, `astro3d fetch`.

Examples::

    astro3d process turbulentbox slices --height 5 --vmin 1e-2
    astro3d process shocks_mfm slices --color-key mach --grid-n 400 --vmin 3e3 --vmax 3e5 \\
        --fill 0.4 --color-norm log --cmin 1.3 --cmax 10
    astro3d process disk.npz slices --key gas dust1 dust2 --colors K C MY --fill 0.1 0.5 0.5
    astro3d info slices
    astro3d view slices --empty 255,255,255
    astro3d fetch 10.5281/zenodo.10658339              # list the files of a Zenodo record
    astro3d fetch 10.5281/zenodo.10658339 readme.md

Run `astro3d COMMAND --help` for all options.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def _find(name):
    """the path of a file, or of an example data set by name"""
    from . import datasets

    path = Path(name)
    if path.is_file():
        return path
    try:
        return datasets.fetch(name)
    except ValueError:
        raise SystemExit(f'error: {name!r} is neither a file nor an example data set '
                         f'({", ".join(datasets.available())})')


def _load_npz(path, key, option='--key'):
    with np.load(path) as f:
        if key is None:
            if len(f.files) != 1:
                raise SystemExit(f'error: {path.name} contains {f.files}, select one with {option}')
            key = f.files[0]
        if key not in f.files:
            raise SystemExit(f'error: {path.name} has no array {key!r}, only {f.files}')
        return f[key]


def _load_data(path, key=None, color_key=None):
    """Load a 3D array (and a color field) from a .npy or .npz file.

    `key` is a list of array names (or None): several names give a dict of
    arrays, each printed in its own material.
    Returns `data, color_data` (`color_data` is None without `color_key`).
    """
    if key is not None and len(key) > 1:
        if path.suffix != '.npz':
            raise SystemExit('error: several --key need an .npz file')
        if color_key is not None:
            raise SystemExit('error: several --key cannot be combined with --color-key')
        data = {k: _load_npz(path, k) for k in key}
        for k, v in data.items():
            if v.ndim != 3:
                raise SystemExit(f'error: {k} needs to be 3D, but has the shape {v.shape}')
        return data, None
    key = None if key is None else key[0]
    if path.suffix == '.npz':
        data = _load_npz(path, key)
        color = None if color_key is None else _load_npz(path, color_key, '--color-key')
    else:
        if color_key is not None:
            raise SystemExit('error: --color-key needs an .npz file (or particles in a .csv file)')
        data, color = np.load(path), None
    if data.ndim != 3:
        raise SystemExit(f'error: the data needs to be 3D, but has the shape {data.shape}')
    return data, color


PARTICLE_KEYS = {'x', 'y', 'z', 'hsml'}


def _is_particles(path):
    """particles: a .csv file, or an .npz file with the 1D arrays x, y, z, hsml"""
    if path.suffix == '.csv':
        return True
    if path.suffix == '.npz':
        with np.load(path) as f:
            return PARTICLE_KEYS <= set(f.files)
    return False


def _load_particles(path, color_key, n):
    """Read particles and deposit them onto a grid.

    An .npz file needs the arrays `x, y, z, hsml`; a .csv file names its
    columns in the first line (which may start with #). Returns
    `data, color_data, (x, y, z)`.
    """
    from .point_cloud import particles_to_grid

    if path.suffix == '.npz':
        with np.load(path) as f:
            col = {k: f[k] for k in f.files}
    else:
        with open(path) as f:
            names = [c.strip() for c in f.readline().lstrip('#').split(',')]
        table = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
        col = {name: table[:, i] for i, name in enumerate(names)}
    missing = PARTICLE_KEYS - set(col)
    if missing:
        raise SystemExit(f'error: {path.name} needs x, y, z, hsml, missing are {missing}')
    if color_key is not None and color_key not in col:
        raise SystemExit(f'error: {path.name} has no column {color_key!r}, only {list(col)}')
    fields = {} if color_key is None else {color_key: col[color_key]}
    print(f'depositing {len(col["x"])} particles onto a grid of {n} points along the longest side')
    grid, density, means = particles_to_grid(col['x'], col['y'], col['z'], col['hsml'], fields=fields, n=n)
    return density, means.get(color_key), grid


def _parse_color(text):
    """'255,255,255' -> [255, 255, 255], '0' -> 0 (a palette index)"""
    values = [int(v) for v in text.split(',')]
    if len(values) == 1:
        return values[0]
    if len(values) != 3:
        raise argparse.ArgumentTypeError(f'{text!r} is neither an index nor R,G,B')
    return values


def _parse_material(text):
    """'CY' -> 'CY' (material letters), '255,0,0' -> [255, 0, 0]"""
    return _parse_color(text) if ',' in text else text.upper()


def _one_or_list(values):
    """None -> None, [x] -> x, [x, y] -> [x, y] (one value for all fields, or one per field)"""
    if values is None or len(values) > 1:
        return values
    return values[0]


def _layers(text):
    """'0:100' -> range(0, 100), '5' -> [5]"""
    if ':' in text:
        i0, i1 = text.split(':')
        return np.arange(int(i0 or 0), int(i1))
    return np.array([int(text)])


def cmd_process(args):
    from matplotlib.colors import LogNorm, Normalize
    from .slicing import process

    path = _find(args.data)
    grid = (None, None, None)
    if _is_particles(path):
        data, color_data, grid = _load_particles(path, args.color_key, args.grid_n)
    else:
        data, color_data = _load_data(path, args.key, args.color_key)

    norms = {'log': LogNorm, 'lin': Normalize}
    vmin, vmax, fill = _one_or_list(args.vmin), _one_or_list(args.vmax), _one_or_list(args.fill)
    if isinstance(data, dict):
        n = len(data)
        if args.colors is not None and len(args.colors) != n:
            raise SystemExit(f'error: {n} arrays, but {len(args.colors)} colors (--colors needs one per array)')
        for name, values in [('--fill', args.fill), ('--vmin', args.vmin), ('--vmax', args.vmax)]:
            if values is not None and len(values) not in (1, n):
                raise SystemExit(f'error: {n} arrays, but {len(values)} {name[2:]} ({name} needs 1 or {n} values)')
        norm = args.norm  # one norm per field, limits from vmin/vmax or the data
    else:
        if any(isinstance(v, list) for v in (vmin, vmax, fill)):
            raise SystemExit('error: several values of --vmin, --vmax, --fill need several --key')
        norm = norms[args.norm](vmin=vmin, vmax=vmax, clip=True)
        vmin = vmax = None
    color = {}
    if color_data is not None:
        cmin = np.nanmin(color_data) if args.cmin is None else args.cmin
        cmax = np.nanmax(color_data) if args.cmax is None else args.cmax
        color = dict(color_data=color_data, color_norm=norms[args.color_norm](cmin, cmax, clip=True),
                     cmap=args.cmap, materials=args.materials)
    x, y, z = grid
    process(data, height=args.height, dpi_x=args.dpi_x, dpi_y=args.dpi_y, dpi_z=args.dpi_z,
            output_dir=args.output_dir, norm=norm, vmin=vmin, vmax=vmax, fill=fill, n_threads=args.threads,
            iz=args.layers, x=x, y=y, z=z, colors=args.colors, **color)


def _read_stack(args):
    from .istack import IStack
    if not Path(args.stack).is_dir():
        raise SystemExit(f'error: {args.stack} is not a directory')
    return IStack(args.stack, dpi_x=args.dpi_x, dpi_y=args.dpi_y, dz=2.54 / args.dpi_z)


def _ask_empty(stack):
    """Ask which colors are transparent; returns palette indices."""
    print('Which colors are printed in transparent (clear) material?\n')
    print(stack.color_table() + '\n')
    if not sys.stdin.isatty():
        raise SystemExit('error: select the transparent colors with --empty INDEX or --empty R,G,B')
    while True:
        answer = input('palette indices, separated by spaces (e.g. "0" or "0 2"): ').split()
        try:
            indices = [int(a) for a in answer]
            if indices and all(0 <= i < stack.ncol for i in indices):
                return indices
        except ValueError:
            pass
        print(f'please give numbers between 0 and {stack.ncol - 1}')


def cmd_view(args):
    stack = _read_stack(args)
    empty = args.empty if args.empty else _ask_empty(stack)
    out = Path(args.output) if args.output else Path(args.stack).resolve().with_name(Path(args.stack).resolve().name + '_3d.html')
    viewer = stack.show_3d(empty=empty, cell=args.cell, bg=args.bg)
    viewer.save(out)
    print(f'saved the viewer to {out} ({out.stat().st_size / 1e6:.1f} MB)')
    if not args.no_open:
        viewer.open(out)


def cmd_info(args):
    stack = _read_stack(args)
    if args.empty:
        stack.empty_indices = [e if np.ndim(e) == 0 else stack.color_index(e) for e in args.empty]
    nx, ny, nz = stack.imgs.shape[:3]
    print(f'{args.stack}: {nx} x {ny} x {nz} voxels = '
          + ' x '.join(f'{d:.2f}' for d in stack.dimension) + ' cm\n')
    print(stack.color_table())


def cmd_fetch(args):
    from . import datasets

    rec, url_name = datasets._parse_record(args.record)
    if args.filename is None and url_name is None:
        files = datasets.zenodo_files(rec)
        width = max(len(k) for k in files)
        print(f'files of Zenodo record {rec}:\n')
        for name, info in files.items():
            print(f'  {name:{width}s}  {datasets._size(info["size"]):>9s}')
        return
    try:
        path = datasets.fetch_zenodo(rec, args.filename or url_name, confirm=True if args.yes else None)
    except (ValueError, RuntimeError, OSError) as err:
        raise SystemExit(f'error: {err}')
    print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='astro3d', description='3D printing astrophysical data.')
    sub = parser.add_subparsers(dest='command', required=True)

    def printer_options(p):
        g = p.add_argument_group('printer')
        g.add_argument('--dpi-x', type=float, default=600, help='x resolution (default: %(default)s)')
        g.add_argument('--dpi-y', type=float, default=300, help='y resolution (default: %(default)s)')
        g.add_argument('--dpi-z', type=float, default=940,
                       help='layers per inch, 940 = 27 micron layers (default: %(default)s)')

    p = sub.add_parser('process', help='slice a 3D data set into images for printing',
                       description='Slice a 3D data set into dithered images: black material on white, or '
                       'with --color-key, the density sets the amount of material and a second field its color. '
                       'Particles (e.g. SPH: an .npz file with the arrays x, y, z, hsml, or a .csv file) are '
                       'deposited onto a grid first. For contours or '
                       'field lines, use `astro3d.image_stack.process` in python.')
    p.add_argument('data', help='.npy, .npz (grid, or particles with x, y, z, hsml, ...), or .csv (particles) file, '
                   'or the name of an example data set (e.g. turbulentbox)')
    p.add_argument('output_dir', help='folder for the images (old slices in there are deleted)')
    p.add_argument('--key', nargs='+', help='array to use from a .npz file; several arrays (e.g. gas dust1 dust2) '
                   'are each printed in their own material, see --colors')
    p.add_argument('--height', type=float, default=5, help='height of the print in cm (default: %(default)s)')
    p.add_argument('--norm', choices=['log', 'lin'], default='log', help='normalization (default: %(default)s)')
    p.add_argument('--vmin', type=float, nargs='+', help='lower limit of the norm (default: vmax / 100); '
                   'several --key: one for all, or one per array')
    p.add_argument('--vmax', type=float, nargs='+', help='upper limit of the norm (default: from the data)')
    p.add_argument('--fill', type=float, nargs='+', default=[1.0], help='filling factor (default: 1); '
                   'several --key: one for all, or one per array')
    p.add_argument('--colors', type=_parse_material, nargs='+',
                   help='several --key: the color of each array, as material letters (K = black, C, M, Y, '
                   'W = white; mixtures like CY = green) or R,G,B')
    p.add_argument('--threads', type=int, help='number of threads (default: all cores)')
    p.add_argument('--layers', type=_layers, help='only these layers, e.g. 0:100 or 500')
    g = p.add_argument_group('color from a second field')
    g.add_argument('--color-key', help='the array (.npz) or column (.csv) that sets the color')
    g.add_argument('--color-norm', choices=['log', 'lin'], default='lin',
                   help='normalization of the color field (default: %(default)s)')
    g.add_argument('--cmin', type=float, help='lower limit of the color norm (default: minimum)')
    g.add_argument('--cmax', type=float, help='upper limit of the color norm (default: maximum)')
    g.add_argument('--cmap', default='printable',
                   help='color map: printable (mixtures of the materials) or a matplotlib name (default: %(default)s)')
    g.add_argument('--materials',
                   help='print materials: C, M, Y, W (white), K (black) (default: those of '
                   'the color map, e.g. CMYW for printable_CMYW, else CMY)')
    g.add_argument('--grid-n', type=int, default=256,
                   help='particles: grid points along the longest side (default: %(default)s)')
    printer_options(p)
    p.set_defaults(func=cmd_process)

    p = sub.add_parser('view', help='interactive 3D view of an image stack (opens in the browser)',
                       description='Write an interactive 3D view of the image stack to an HTML file '
                       'and open it in the web browser.')
    p.add_argument('stack', help='folder with the slice images')
    p.add_argument('-o', '--output', help='HTML file (default: STACK_3d.html next to the folder)')
    p.add_argument('--empty', type=_parse_color, nargs='+',
                   help='transparent colors, as palette index or R,G,B (asks if not given)')
    p.add_argument('--cell', type=float, default=0.25, help='cell size in mm (default: %(default)s)')
    p.add_argument('--bg', type=_parse_color, default=[0, 0, 0], help='background R,G,B (default: black)')
    p.add_argument('--no-open', action='store_true', help='do not open the browser')
    printer_options(p)
    p.set_defaults(func=cmd_view)

    p = sub.add_parser('info', help='colors and size of an image stack')
    p.add_argument('stack', help='folder with the slice images')
    p.add_argument('--empty', type=_parse_color, nargs='+', help='mark these colors as transparent')
    printer_options(p)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser('fetch', help='list or download the files of a Zenodo record',
                       description='Without FILENAME, list the files of a Zenodo record; otherwise download '
                       'the file into the data folder (asks before downloading large files) and print its path.')
    p.add_argument('record', help='record number, DOI (10.5281/zenodo.N) or Zenodo URL')
    p.add_argument('filename', nargs='?', help='file to download')
    p.add_argument('-y', '--yes', action='store_true', help='download large files without asking')
    p.set_defaults(func=cmd_fetch)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()

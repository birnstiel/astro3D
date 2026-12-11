"""Command line interface: `astro3d process`, `astro3d view`, `astro3d info`.

Examples::

    astro3d process turbulentbox slices --height 5 --vmin 1e-2
    astro3d info slices
    astro3d view slices --empty 255,255,255

Run `astro3d COMMAND --help` for all options.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def _load_data(name, key=None):
    """Load a 3D array from a .npy/.npz file, or an example data set by name."""
    from . import datasets

    path = Path(name)
    if not path.is_file():
        try:
            path = datasets.fetch(name)
        except ValueError:
            raise SystemExit(f'error: {name!r} is neither a file nor an example data set '
                             f'({", ".join(datasets.available())})')
    if path.suffix == '.npz':
        with np.load(path) as f:
            if key is None:
                if len(f.files) != 1:
                    raise SystemExit(f'error: {path.name} contains {f.files}, select one with --key')
                key = f.files[0]
            data = f[key]
    else:
        data = np.load(path)
    if data.ndim != 3:
        raise SystemExit(f'error: the data needs to be 3D, but has the shape {data.shape}')
    return data


def _parse_color(text):
    """'255,255,255' -> [255, 255, 255], '0' -> 0 (a palette index)"""
    values = [int(v) for v in text.split(',')]
    if len(values) == 1:
        return values[0]
    if len(values) != 3:
        raise argparse.ArgumentTypeError(f'{text!r} is neither an index nor R,G,B')
    return values


def _layers(text):
    """'0:100' -> range(0, 100), '5' -> [5]"""
    if ':' in text:
        i0, i1 = text.split(':')
        return np.arange(int(i0 or 0), int(i1))
    return np.array([int(text)])


def cmd_process(args):
    from matplotlib.colors import LogNorm, Normalize
    from .slicing import process

    data = _load_data(args.data, args.key)
    norm = {'log': LogNorm, 'lin': Normalize}[args.norm](vmin=args.vmin, vmax=args.vmax, clip=True)
    process(data, height=args.height, dpi_x=args.dpi_x, dpi_y=args.dpi_y, dpi_z=args.dpi_z,
            output_dir=args.output_dir, norm=norm, fill=args.fill, n_threads=args.threads,
            iz=args.layers)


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
                       description='Slice a 3D data set into dithered images (black material on white). '
                       'For colors, contours, or field lines, use `astro3d.image_stack.process` in python.')
    p.add_argument('data', help='.npy or .npz file, or the name of an example data set (e.g. turbulentbox)')
    p.add_argument('output_dir', help='folder for the images (old slices in there are deleted)')
    p.add_argument('--key', help='array to use from a .npz file')
    p.add_argument('--height', type=float, default=5, help='height of the print in cm (default: %(default)s)')
    p.add_argument('--norm', choices=['log', 'lin'], default='log', help='normalization (default: %(default)s)')
    p.add_argument('--vmin', type=float, help='lower limit of the norm (default: vmax / 100)')
    p.add_argument('--vmax', type=float, help='upper limit of the norm (default: from the data)')
    p.add_argument('--fill', type=float, default=1.0, help='filling factor (default: %(default)s)')
    p.add_argument('--threads', type=int, help='number of threads (default: all cores)')
    p.add_argument('--layers', type=_layers, help='only these layers, e.g. 0:100 or 500')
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

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()

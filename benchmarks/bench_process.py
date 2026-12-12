"""
Benchmark of the slicing pipeline (`image_stack.process`) on the turbulent box.

Times each stage of producing one slice on a sample of layers and
extrapolates to the full stack, then cross-checks with a real `process()`
call on the same layers. Run with

    pixi run python benchmarks/bench_process.py [--layers 20] [--height 5]
"""
import argparse
import os
import tempfile
import time
from pathlib import Path

import imageio
import numpy as np
from matplotlib.colors import LogNorm

import astro3d
from astro3d import fmodule, image_stack


def timed(func, *args, **kwargs):
    t0 = time.perf_counter()
    res = func(*args, **kwargs)
    return res, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1])
    parser.add_argument('--layers', type=int, default=20,
                        help='number of sample layers')
    parser.add_argument('--height', type=float, default=5.0,
                        help='print height in cm')
    args = parser.parse_args()

    data = np.load(astro3d.datasets.fetch('turbulentbox'))
    vmax = data.max()
    norm = LogNorm(1e-2 * vmax, vmax, clip=True)
    dpi_x, dpi_y, dpi_z = 600, 300, 940

    # same grids as in `process`
    x, y, z = (np.arange(n, dtype=float) for n in data.shape)
    n_z = int(dpi_z * args.height / 2.54)
    n_x = int(n_z * (x[-1] - x[0]) / (z[-1] - z[0]) / dpi_z * dpi_x)
    n_y = int(n_z * (y[-1] - y[0]) / (z[-1] - z[0]) / dpi_z * dpi_y)
    n_x += n_x % 2
    n_y += n_y % 2
    x2 = np.linspace(x[0], x[-1], n_x)
    y2 = np.linspace(y[0], y[-1], n_y)
    z2 = np.linspace(z[0], z[-1], n_z)
    layers = np.linspace(0, n_z - 1, args.layers).astype(int)

    fmodule.set_threads()
    print(f'astro3d {astro3d.__version__}, {os.cpu_count()} CPUs, '
          f'fortran threads: {int(fmodule.numthreads)}')
    print(
        f'data {data.shape} {data.dtype}, C-contiguous: {data.flags.c_contiguous}')
    print(
        f'print grid: {n_x} x {n_y} x {n_z} = {n_x * n_y * n_z / 1e9:.2f} G voxels')
    print(f'timing {len(layers)} sample layers\n')

    data_f = np.asfortranarray(data)
    stages = {k: 0.0 for k in [
        'coordinates', 'interpolate (C-order data)', 'interpolate (F-order data)',
        'normalize', 'dither', 'colors -> image', 'PNG write']}

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for iz in layers:
            coords2, t = timed(lambda: np.array(np.meshgrid(
                x2, y2, z2[iz])).squeeze().reshape(3, -1).T)
            stages['coordinates'] += t

            layer, t = timed(fmodule.interpolate, x, y, z, data, coords2)
            stages['interpolate (C-order data)'] += t
            layer_f, t = timed(fmodule.interpolate, x, y, z, data_f, coords2)
            stages['interpolate (F-order data)'] += t
            assert np.array_equal(layer, layer_f)
            layer = layer.reshape(len(y2), len(x2))

            layer_norm, t = timed(image_stack.normalize, layer, norm)
            stages['normalize'] += t

            dithered, t = timed(
                lambda: fmodule.dither_colors(layer_norm).astype(int))
            stages['dither'] += t

            im, t = timed(image_stack.layers2image, dithered, None, iz)
            stages['colors -> image'] += t

            _, t = timed(imageio.imwrite, tmp /
                         f'slice_{iz:04d}.png', im[::-1, :, :])
            stages['PNG write'] += t

        # cross-check with the real pipeline, serial and with all cores
        t_process = {}
        for n_threads in [1, None]:
            _, t_process[n_threads] = timed(
                image_stack.process, data, height=args.height,
                dpi_x=dpi_x, dpi_y=dpi_y, dpi_z=dpi_z,
                output_dir=tmp / 'process', norm=norm, iz=layers, n_threads=n_threads)

    n = len(layers)
    per_slice = {k: v / n for k, v in stages.items()}
    # `process` converts the data to F-order once, so the C-order timing
    # (f2py copies the cube on every call) is only shown for comparison
    total = sum(v for k, v in per_slice.items() if 'C-order' not in k)

    print(f'{"stage":<30} {"ms/slice":>9} {"share":>6} {"full stack":>11}')
    for k, v in per_slice.items():
        share = '' if 'C-order' in k else f'{v / total:6.0%}'
        print(f'{k:<30} {1e3 * v:9.1f} {share:>6} {v * n_z / 60:9.1f} min')
    print(f'{"sum (pipeline)":<30} {1e3 * total:9.1f} {"":>6} {total * n_z / 60:9.1f} min')
    print('\nprocess() on the same layers:')
    for n_threads, t in t_process.items():
        label = '1 thread' if n_threads == 1 else f'{os.cpu_count()} threads'
        print(
            f'  {label:<12} {1e3 * t / n:6.1f} ms/slice, full stack ~{t / n * n_z:.0f} s')


if __name__ == '__main__':
    main()

# Command line

The command `astro3d` (or `python -m astro3d`) covers the basic steps without
writing python code. For colors, contours, field lines, logos, ... use the python
interface as shown in the examples.

## Slicing: `astro3d process`

Slices a 3D data set (a `.npy` or `.npz` file, or the name of an example data
set) into dithered images, black material on a white background:

```bash
astro3d process turbulentbox slices --height 5
astro3d process data.npz slices --key density --norm lin --vmin 0 --vmax 1
astro3d process data.npy slices --layers 0:100   # only the first 100 layers
```

## Inspecting: `astro3d info`

Prints the size and the colors of a stack, with the fraction of voxels of each color:

```bash
astro3d info slices
```

## 3D view: `astro3d view`

Writes an interactive 3D view of the stack (see {meth}`astro3d.istack.IStack.show_3d`)
to an HTML file next to the stack folder and opens it in the browser. It needs to
know which colors are printed in transparent material: as palette index (see
`astro3d info`) or as color. Without `--empty`, it shows the colors and asks.

```bash
astro3d view slices --empty 255,255,255
astro3d view slices --empty 0 -o preview.html --no-open
```

## All options

Every command lists its options with `--help`, e.g. `astro3d process --help`.
The printer resolution is set with `--dpi-x`, `--dpi-y`, `--dpi-z` (default:
600 x 300 dpi, 27 micron layers).

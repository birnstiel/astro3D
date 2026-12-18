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

### Color from a second field

With `--color-key`, a second field sets the color: the density sets how much material is
printed, the second field (an array of an `.npz` file) its color, through a color map of
mixtures of the materials (see {func}`astro3d.colors.printable_cmap`):

```bash
astro3d process data.npz slices --key density --color-key temperature --color-norm log
```

### Several fields, each in its own material

Several arrays of an `.npz` file (e.g. the gas and two dust species) are each printed in
their own material, with `--colors` as material letters (`K` = black, `C`, `M`, `Y`,
`W` = white; mixtures like `CY` = green from cyan and yellow voxels) or as `R,G,B`.
`--fill`, `--vmin` and `--vmax` take one value for all arrays or one per array. Where the
fields overlap, they share the voxels:

```bash
astro3d process disk.npz slices --key gas dust1 dust2 --colors K C MY --fill 0.1 0.5 0.5 \
    --vmin 1e-3 1e-5 1e-5 --vmax 1 1e-2 1e-2
```

In python, `data` is a dict (or list) of arrays, see {func}`astro3d.slicing.process`.

### Particles

Particles (e.g. SPH) are deposited onto a grid first (see
{func}`astro3d.point_cloud.particles_to_grid`). They are read from an `.npz` file with the
arrays `x, y, z, hsml` (smoothing length) and any other fields, or from a `.csv` file
whose first line names the columns:

```bash
astro3d process shocks_mfm slices --color-key mach --grid-n 400 --vmin 3e3 --vmax 3e5 \
    --fill 0.4 --color-norm log --cmin 1.3 --cmax 10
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

## Data from Zenodo: `astro3d fetch`

Lists the files of any Zenodo record (given as DOI, record number or URL), or downloads
one into the data folder (see {func}`astro3d.datasets.fetch_zenodo`) and prints its path.
Files larger than 500 MB are only downloaded after confirmation (or with `--yes`).

```bash
astro3d fetch 10.5281/zenodo.10658339             # list the files with their sizes
astro3d fetch 10.5281/zenodo.10658339 readme.md
```

FITS files can also be read in parts, without downloading them, see
{func}`astro3d.datasets.open_fits` and the [dust map example](examples/04-01_slices_dust_map.ipynb).

## All options

Every command lists its options with `--help`, e.g. `astro3d process --help`.
The printer resolution is set with `--dpi-x`, `--dpi-y`, `--dpi-z` (default:
600 x 300 dpi, 27 micron layers).

[![tests](https://github.com/birnstiel/astro3D/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/birnstiel/astro3D/actions/workflows/tests.yml)
[![docs](https://github.com/birnstiel/astro3D/actions/workflows/docs.yml/badge.svg?branch=main)](https://birnstiel.github.io/astro3D/)

# astro3d: 3D printing astrophysical data

`astro3d` turns 3D data sets (simulation boxes, particles, observations, ...)
into stacks of dithered image slices for multi-material
[PolyJet](https://en.wikipedia.org/wiki/Material_jetting) printers. It also
provides tools to inspect, modify, and preview the resulting image stacks before
printing.

<video src="astro3d/figures/turbulent_box.mp4" width="400" autoplay loop muted></video>

> **Note:** version 2 is under active development.

## Installation

The recommended way is [pixi](https://pixi.sh), which also provides the Fortran
compiler:

```bash
git clone https://github.com/birnstiel/astro3D.git
cd astro3D
pixi install       # creates the environment and builds astro3d
pixi run test      # optional: run the test suite
```

Alternatively, with `pip` (needs a Fortran compiler, e.g. `gfortran`, to build
the extension):

```bash
pip install git+https://github.com/birnstiel/astro3D.git@v2
```

## Quick start

```python
import numpy as np
import astro3d
from astro3d import image_stack

# example data: a 256^3 turbulent box (downloaded on first use)
data = np.load(astro3d.datasets.fetch('turbulentbox'))

# slice it into PNG images for a 5 cm cube; this writes ~1850 images,
# use e.g. `iz=[0, 900]` to only compute a few layers for a preview
output = astro3d.get_output('turbulent_box')
image_stack.process(data, height=5, output_dir=output)

# load the image stack and preview how the print will look from three sides
stack = image_stack.IStack(output)
stack.three_views()
```

The same from the command line (`astro3d --help` lists all commands):

```bash
astro3d process turbulentbox output/turbulent_box --height 5
astro3d view output/turbulent_box --empty 255,255,255   # interactive 3D view in the browser
```

## Methods

The data is mapped to the fraction of voxels of each print material, then every
layer is dithered (each voxel gets one material or stays clear):

| method                | amount of material                  | color                                                   | example                              |
| --------------------- | ----------------------------------- | ------------------------------------------------------- | ------------------------------------ |
| one density           | the normalized density              | one material (e.g. black in clear resin)                | 01, 04                               |
| density contours      | a range around each chosen density  | one color per range, field lines as extra material      | 02                                   |
| density + color field | the density                         | a second field, through a color map of printable colors | 03                                   |
| several densities     | each field (e.g. gas, dust1, dust2) | each field its own material                             | `process({'gas': ..., 'dust': ...})` |

All methods work on grids; particles (e.g. SPH) are first deposited onto a grid
(`astro3d.point_cloud.particles_to_grid`).

## Documentation

The documentation is at
**[birnstiel.github.io/astro3D](https://birnstiel.github.io/astro3D/)**. It is
built around the example [notebooks](notebooks/), which are executed for every
build (`pixi run docs` builds it locally). Each example consists of a few
notebooks that build on each other:

**01 · Turbulent box**: grid data, one density, the basic workflow step by step

- `01-01_slices_turbulent_box`: from the data to the image stack (normalization,
  interpolation, dithering)
- `01-02_analyze_turbulent_box`: statistics, previews, colors, a logo, the 3D
  view

**02 · MHD disk with field lines**: grid data, density contours in color, field
lines

- `02-00_streamlines_MHD`: computing the magnetic field lines (optional, also
  available for download)
- `02-01_slices_MHD`: slicing the contours and field lines
- `02-02_analyze_MHD`: previews, mixing colors, a logo in threshold mode

**03 · SPH particles in color**: particle data, density and color from two
fields

- `03-01_slices_SPH`: particles to a grid, printable color maps, slicing
- `03-02_analyze_SPH`: previews and the 3D view

**04 · 3D dust map from Zenodo**: grid data, a 15.7 GB FITS file read in parts
over the web

- `04-01_slices_dust_map`: listing the files of a Zenodo record, reading a box,
  slicing

## Data

Example data sets are downloaded and cached automatically, see
`astro3d.datasets.available()`. Files of any other Zenodo record can be listed
and downloaded (`astro3d.datasets.zenodo_files`, `fetch_zenodo`, or
`astro3d fetch DOI` on the command line), FITS files also read in parts
(`open_fits`, needs `pip install astro3d[fits]`).

The data is cached in the OS cache folder; to use another folder, call
`astro3d.datasets.set_data_dir('path/to/folder')` (or set `ASTRO3D_DATA_DIR`
before importing astro3d). Generated output goes into `./output` (or
`ASTRO3D_OUTPUT_DIR`).

## License

GPL v3, see [LICENSE](LICENSE).

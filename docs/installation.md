# Installation

## With pixi (recommended)

[pixi](https://pixi.sh) installs everything, including the Fortran compiler
that builds the extension:

```bash
git clone https://github.com/birnstiel/astro3D.git
cd astro3D
pixi install       # creates the environment and builds astro3d
pixi run test      # optional: run the test suite
pixi run lab       # start jupyter lab to run the example notebooks
```

## With pip

This needs a Fortran compiler (e.g. `gfortran`) to build the extension:

```bash
pip install git+https://github.com/birnstiel/astro3D.git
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

Or from the command line, see [](cli.md):

```bash
astro3d process turbulentbox output/turbulent_box --height 5
astro3d view output/turbulent_box --empty 255,255,255
```

## Example data and output

Example data sets are downloaded and cached on first use, see
{func}`astro3d.datasets.available`. To use a local folder instead, call
{func}`astro3d.datasets.set_data_dir` (or set `ASTRO3D_DATA_DIR` before
importing astro3d).

Generated output goes into `./output` (or `ASTRO3D_OUTPUT_DIR`), see
{func}`astro3d.get_output`.

## Building the documentation

```bash
pixi run docs      # executes the notebooks, result in docs/_build/html
```

Use `NB_EXECUTION_MODE=off pixi run docs` to skip running the notebooks.

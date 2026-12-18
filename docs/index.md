# astro3d: 3D printing astrophysical data

`astro3d` turns 3D data sets (simulation boxes, point clouds, ...) into
stacks of dithered image slices for multi-material
[PolyJet](https://en.wikipedia.org/wiki/Material_jetting) printers. It also
provides tools to inspect, modify, and preview the resulting image stacks
before printing.

<video src="_static/turbulent_box.mp4" width="400" autoplay loop muted playsinline></video>

The best way to get started are the examples: each one is a notebook that
you can download and run yourself (the data is downloaded automatically).

| example | content |
|---|---|
| [Slicing a turbulent box](examples/01-01_slices_turbulent_box.ipynb) | from a 3D density field to a printable image stack: normalization, interpolation to the printer resolution, dithering |
| [Analyzing the image stack](examples/01-02_analyze_turbulent_box.ipynb) | reading an image stack, statistics, replacing colors, previews, adding a logo |
| [Magnetic field lines](examples/02-00_streamlines_MHD.ipynb) | computing field lines of an MHD simulation (optional, the result is also available for download) |
| [Slicing an MHD simulation](examples/02-01_slices_MHD.ipynb) | density contours in several colors and magnetic field lines |
| [Analyzing the MHD image stack](examples/02-02_analyze_MHD.ipynb) | statistics and previews of a colored stack, a logo in threshold mode, mixing colors |
| [Slicing particles in color](examples/03-01_slices_SPH.ipynb) | SPH particles: the density sets the amount of material, the Mach number the color; color maps of the printable colors |
| [Analyzing the particle stack](examples/03-02_analyze_SPH.ipynb) | previews and 3D view of the colored stack |
| [The 3D dust map from Zenodo](examples/04-01_slices_dust_map.ipynb) | data from any Zenodo record: listing files, reading a part of a 15.7 GB FITS file over the web, slicing |

```{toctree}
:hidden:
:caption: Getting started

installation
cli
```

```{toctree}
:hidden:
:caption: Examples

examples/01-01_slices_turbulent_box
examples/01-02_analyze_turbulent_box
examples/02-00_streamlines_MHD
examples/02-01_slices_MHD
examples/02-02_analyze_MHD
examples/03-01_slices_SPH
examples/03-02_analyze_SPH
examples/04-01_slices_dust_map
```

```{toctree}
:hidden:
:caption: Reference

api/index
```

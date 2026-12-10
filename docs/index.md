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

```{toctree}
:hidden:
:caption: Getting started

installation
```

```{toctree}
:hidden:
:caption: Examples

examples/01-01_slices_turbulent_box
examples/01-02_analyze_turbulent_box
```

```{toctree}
:hidden:
:caption: Reference

api/index
```

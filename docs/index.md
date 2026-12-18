# astro3d: 3D printing astrophysical data

`astro3d` turns 3D data sets (simulation boxes, particles, observations, ...) into
stacks of dithered image slices for multi-material
[PolyJet](https://en.wikipedia.org/wiki/Material_jetting) printers. It also
provides tools to inspect, modify, and preview the resulting image stacks
before printing.

<video src="_static/turbulent_box.mp4" width="400" autoplay loop muted playsinline></video>

## How it works

A PolyJet printer builds the object from layers of tiny voxels (about 42 x 85 x 27 µm),
and every voxel is either clear resin or one of the colored materials. `astro3d` therefore

1. interpolates the data to the voxels of the printer (one image per layer),
2. maps the data to the **fraction of voxels** of each material: for example, a normalized
   density of 0.3 means that 30% of the voxels in that region are filled,
3. dithers each layer (error diffusion), so that every voxel gets one material or stays
   clear, and saves it as an image: the printer's input.

The image stack can then be read in again (`IStack`) for statistics, previews of how the
print will look, adding logos, and an interactive 3D view.

## Methods

The step from data to materials can be done in several ways:

| method | amount of material | color | how | example |
|---|---|---|---|---|
| **one density** | the normalized density | one material (e.g. black in clear resin) | `process(data)` | {doc}`01 turbulent box <gallery/01_turbulent_box>`, {doc}`04 dust map <gallery/04_dust_map>` |
| **density contours** | a range around each chosen density | one color per range; field lines as an extra material | `process(data, levels=..., sigmas=..., colors=..., streamlines=...)` | {doc}`02 MHD disk <gallery/02_mhd_disk>` |
| **density + color field** | the density | a second field (e.g. temperature, Mach number), through a color map of the printable colors | `process(data, color_data=..., cmap='printable')` | {doc}`03 SPH particles <gallery/03_sph_shocks>` |
| **several densities** | each field (e.g. gas, dust1, dust2) | each field its own material; where they overlap, they share the voxels | `process({'gas': ..., 'dust': ...}, colors=['K', 'C'])` | see {func}`~astro3d.slicing.process` and [the command line](cli.md) |

**Grids and particles.** All methods work on data on a grid (with its coordinates `x, y, z`).
Particles (e.g. SPH) are first deposited onto a grid with
{func}`~astro3d.point_cloud.particles_to_grid`, which gives the density and the
density-weighted mean of any other field, so every method above works for particles as well.

**Colors.** The printer mixes colors by placing voxels of different materials next to
each other. Colors are given as RGB, or as materials by letter (`'C'`, `'M'`, `'Y'`, `'K'`,
`'W'`, and mixtures like `'CY'` for green); the `printable` color maps consist of such
mixtures only (see {mod}`astro3d.colors`).

**Data.** The example data sets are downloaded automatically
({func}`astro3d.datasets.fetch`); files of any other Zenodo record can be listed,
downloaded, or (FITS files) read in parts over the web, see {mod}`astro3d.datasets`.
The basic steps are also available from the [command line](cli.md).

## Examples

Each example is a set of notebooks that you can download and run yourself
(the data is downloaded automatically). The notebooks of an example build on each other:
first slicing, then analyzing the image stack.

| example | data | method |
|---|---|---|
| {doc}`01 · Turbulent box <gallery/01_turbulent_box>` | grid: density of a turbulent box | one density, the basic workflow step by step |
| {doc}`02 · MHD disk with field lines <gallery/02_mhd_disk>` | grid: density and magnetic field | density contours in color, field lines |
| {doc}`03 · SPH particles in color <gallery/03_sph_shocks>` | particles: density and Mach number | density + color field |
| {doc}`04 · 3D dust map from Zenodo <gallery/04_dust_map>` | grid: a FITS file on Zenodo, read in parts | one density |

```{toctree}
:hidden:
:caption: Getting started

installation
cli
```

```{toctree}
:hidden:
:caption: Examples
:titlesonly:

gallery/01_turbulent_box
gallery/02_mhd_disk
gallery/03_sph_shocks
gallery/04_dust_map
```

```{toctree}
:hidden:
:caption: Reference

api/index
```

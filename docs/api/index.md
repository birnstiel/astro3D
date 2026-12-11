# API reference

The modules of astro3d. Everything except the viewer is also available from
`astro3d.image_stack` (e.g. `astro3d.image_stack.IStack`), which is how the
examples import it.

| module | content |
|---|---|
| [`astro3d.istack`](istack.md) | Reading, inspecting, modifying, previewing, and saving image stacks. |
| [`astro3d.slicing`](slicing.md) | From 3D data to image slices. |
| [`astro3d.colors`](colors.md) | Printer palettes, color conversions, and dithering. |
| [`astro3d.streamlines`](streamlines.md) | Integrating field lines. |
| [`astro3d.geometry`](geometry.md) | Grids and print dimensions. |
| [`astro3d.point_cloud`](point_cloud.md) | Image stacks from point clouds. |
| [`astro3d.viewer`](viewer.md) | Interactive 3D view in the browser (`IStack.show_3d`). |
| [`astro3d.datasets`](datasets.md) | Downloading the example data sets. |

## Package functions

```{eval-rst}
.. autofunction:: astro3d.get_output
.. autofunction:: astro3d.get_figure
```

```{toctree}
:hidden:

istack
slicing
colors
streamlines
geometry
point_cloud
viewer
datasets
```

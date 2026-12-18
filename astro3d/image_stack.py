"""Backwards-compatible access to everything that used to be in this module.

The code now lives in the modules `colors`, `slicing`, `streamlines`,
`logos`, `geometry`, `point_cloud`, and `istack`. Importing from here keeps
working, e.g. `image_stack.IStack`, `image_stack.process`, or
`from astro3d.image_stack import VeroC_sRGB`.
"""
from ._fortran import fmodule  # noqa: F401
from .colors import (  # noqa: F401
    rgb_to_cmyk, cmyk_to_rgb, VeroB_sRGB, VeroW_sRGB, VeroC_sRGB, VeroM_sRGB,
    VeroY_sRGB, C_sRGB, M_sRGB, Y_sRGB, W_sRGB, B_sRGB, BaseCyan, BaseMagenta,
    BaseYellow, BaseBlack, BaseWhite, base_palette, vero_palette, cmyk_palette,
    pack_colors, unpack_colors, check_colors, color_replace, _dither_rgba,
    dither_palette, dither_brighten, MATERIALS, srgb_to_linear, linear_to_srgb,
    material_palette, mix_materials, material_recipe, printable_cmap, dither_to_materials, PRINTABLE_STOPS,
    linear_to_lab,
)
from .slicing import (  # noqa: F401
    normalize, density2color, approx_view, add_streamlines, layers2image, makeslice,
    makeslice_from_colordensity, process, show_histogram,
)
from .streamlines import (  # noqa: F401
    rkstep, streamline,
)
from .logos import (  # noqa: F401
    _get_text_image, _convert_image,
)
from .geometry import (  # noqa: F401
    get_cartesian_ranges, get_width_depth_height, printer_grid,
)
from .point_cloud import (  # noqa: F401
    particles_to_grid,
)
from .istack import (  # noqa: F401
    read_images, IStack,
)

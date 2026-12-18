"""Sphinx configuration for the astro3d documentation.

Build with `pixi run docs`, the result is in `docs/_build/html`.

The example notebooks in `../notebooks` are the core of the documentation.
They are stored without outputs, so they are copied to `examples/` and
executed during the build (set `NB_EXECUTION_MODE=off` to skip that while
working on the text).
"""
import os
import shutil
from pathlib import Path

import astro3d

DOCS = Path(__file__).parent
ROOT = DOCS.parent

# -- example notebooks --------------------------------------------------------

# notebooks shown in the docs, in this order. They are executed in this order,
# too, so a notebook can use the output of an earlier one.
NOTEBOOKS = [
    '01-01_slices_turbulent_box.ipynb',
    '01-02_analyze_turbulent_box.ipynb',
    '02-00_streamlines_MHD.ipynb',
    '02-01_slices_MHD.ipynb',
    '02-02_analyze_MHD.ipynb',
    '03-01_slices_SPH.ipynb',
    '03-02_analyze_SPH.ipynb',
    '04-01_slices_dust_map.ipynb',
]

examples = DOCS / 'examples'
examples.mkdir(exist_ok=True)
for name in NOTEBOOKS:
    src, dst = ROOT / 'notebooks' / name, examples / name
    # only copy if changed, so that sphinx does not re-read unchanged pages
    if not dst.is_file() or dst.read_bytes() != src.read_bytes():
        shutil.copy2(src, dst)

# output written by the notebooks (image stacks) goes into the build folder,
# the kernels inherit this environment variable
os.environ.setdefault('ASTRO3D_OUTPUT_DIR', str(DOCS / '_build' / 'output'))

# -- project information ------------------------------------------------------

project = 'astro3d'
author = 'Til Birnstiel'
copyright = '2026, Til Birnstiel'
release = astro3d.__version__
version = release

# -- general configuration ----------------------------------------------------

extensions = [
    'myst_nb',                  # markdown pages + jupyter notebooks
    'sphinx.ext.autodoc',       # API docs from docstrings
    'sphinx.ext.napoleon',      # ... written in numpy style
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',      # links to the highlighted source code
    'sphinx.ext.intersphinx',   # links to numpy, matplotlib, ... docs
]

exclude_patterns = ['_build', '**.ipynb_checkpoints']

myst_enable_extensions = ['dollarmath', 'amsmath', 'colon_fence']

# -- notebook execution (myst-nb) ---------------------------------------------

# 'force': always execute (the notebooks have no stored outputs),
# 'off': skip execution, e.g. while working on the text
nb_execution_mode = os.environ.get('NB_EXECUTION_MODE', 'force')
nb_execution_timeout = 1800           # seconds per cell
nb_execution_raise_on_error = True    # a failing notebook fails the build
nb_execution_show_tb = True
# notebooks may name a kernel of the author's setup (e.g. 'pixi-default'),
# always use the python kernel of the environment that builds the docs
nb_kernel_rgx_aliases = {'.*': 'python3'}

# -- API docs -----------------------------------------------------------------

autodoc_member_order = 'bysource'
autoclass_content = 'both'    # class docstring + __init__ docstring
autodoc_default_options = {'members': True}
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
}

# -- HTML output --------------------------------------------------------------

html_theme = 'furo'
html_title = f'astro3d {release}'
# the package figures (video, photos of prints) end up in `_static/`
html_static_path = [str(ROOT / 'astro3d' / 'figures')]
html_theme_options = {
    'source_repository': 'https://github.com/birnstiel/astro3D/',
    'source_branch': 'main',
    'source_directory': 'docs/',
}

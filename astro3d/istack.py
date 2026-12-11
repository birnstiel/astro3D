"""The image stack class `IStack`: reading, inspecting, modifying, previewing, and saving stacks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat, cycle
import imageio
from colorsys import rgb_to_hsv
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from tqdm.auto import tqdm
from PIL import Image

from ._fortran import fmodule
from .colors import (BaseBlack, BaseWhite, BaseCyan, BaseMagenta, BaseYellow,
                     check_colors, pack_colors)
from .logos import _convert_image, _get_text_image


def read_images(files):
    """Read image files into one `(n_files, height, width, 3)` uint8 array.

    The files are decoded in parallel threads: Pillow releases the GIL
    while decoding, and each thread writes into its own part of the array.
    """
    files = list(files)
    if len(files) == 0:
        raise ValueError('no image files given')

    def read(file):
        with Image.open(file) as im:
            return np.asarray(im.convert('RGB'))

    first = read(files[0])
    stack = np.empty((len(files), *first.shape), dtype=np.uint8)

    def read_into(i):
        stack[i] = read(files[i])

    with ThreadPoolExecutor() as pool:
        list(pool.map(read_into, range(len(files))))
    return stack


class IStack(object):
    def __init__(self, input, dpi_x=600, dpi_y=300, dz=27e-4):
        """Image stack for 3D printing.

        Parameters
        ----------
        input : str | Path | numpy.ndarray | array
            input can be a directory with image files or a 3D numpy array
            if it is a 3-element list, it is assume to be the length in
            x, y, and z dimension in units of cm and an empty stack 
            will be initialized.
        dpi_x : float
            x-resolution in DPI
        dpi_y : float
            y-resolution in DPI
        dz : float
            z-layer width in cm

        Raises
        ------
        ValueError
            if input is not a string, a directory path, or a numpy ndarray
        """

        self.directory = None
        self.files = None

        # set printer properties
        self.dx = 2.54 / dpi_x
        self.dy = 2.54 / dpi_y
        self.dz = dz

        self.dpi_x = dpi_x
        self.dpi_y = dpi_y
        self.dpi_z = 2.54 / dz

        if isinstance(input, np.ndarray):
            self.imgs = input
        #  input can be directory
        elif isinstance(input, (Path, str)):
            self.directory = Path(input)
            if not self.directory.is_dir():
                raise ValueError('intput has to be a directory or numpy array')

            self.files = sorted(self.directory.glob('*.png'))

            # read image stack - the transpose makes the order x, y, z
            self.imgs = read_images(self.files).transpose(2, 1, 0, 3)[:, ::-1, ...]
        elif isinstance(input, list) and len(input) == 3:
            # make a box of the size of the input lengths
            nx, ny, nz = (np.array(input) / 2.54 *
                          [self.dpi_x, self.dpi_y, self.dpi_z]).astype(int)
            self.imgs = np.zeros([nx, ny, nz, 3], dtype=np.uint8)
        else:
            raise ValueError(
                'input has to be directory or numpy ndarray or size array')

        # we make it unwritable so that it can only changed via the property, or
        # within functions, where we need to call the update() function to reset
        # some things
        self._imgs.flags.writeable = False

        # determine the palette
        self._colors = None
        self._ncol = None
        self._counts = None

        # which colors are empty (transparent), see `empty_indices`
        self._empty_colors = np.zeros((0, 3), dtype=int)

        self.reset()

    @property
    def imgs(self):
        return self._imgs

    @imgs.setter
    def imgs(self, value):
        # set the value
        if not isinstance(value, np.ndarray) or value.ndim != 4:
            raise ValueError('you need to give a 4D numpy.ndarray')
        self._imgs = value
        self.reset()

    def reset(self):
        """resets simple thing in case the data changed"""
        self.nx, self.ny, self.nz = self._imgs.shape[:3]
        self._x = np.arange(self.nx) * self.dx
        self._y = np.arange(self.ny) * self.dy
        self._z = np.arange(self.nz) * self.dz

        # reset dependent properties that need longer to calculate
        self._colors = None
        self._ncol = None
        self._counts = None

    @property
    def empty_indices(self):
        """the indices in the color palette that are empty (no material or transparent)

        The transparent colors are stored by their value, not their index: the
        palette is re-sorted when colors are added or replaced (e.g. by
        `add_logo`), the indices are looked up in the current palette.
        """
        if len(self._empty_colors) == 0:
            return np.zeros(0, dtype=int)
        is_empty = np.any(np.all(self.colors[:, None, :] == self._empty_colors[None, :, :], -1), -1)
        return np.flatnonzero(is_empty)

    @empty_indices.setter
    def empty_indices(self, value):
        # `None` or `[]` means nothing is transparent
        value = np.array([] if value is None else value, dtype=int, ndmin=1)
        # negative indices count from the end, like in python
        value = np.where(value < 0, value + self.ncol, value)
        if np.any((value < 0) | (value >= self.ncol)):
            raise ValueError('indices outside of color palette length')
        self._empty_colors = np.array(self.colors[value], dtype=int).reshape(len(value), self.colors.shape[-1])

    @property
    def nonempty_indices(self):
        "the indices in the color palette that are not empty (=not transparent)"
        return self._get_nonempty(self.empty_indices)

    def _get_nonempty(self, empty_indices):
        return [i for i in range(self.ncol) if i not in empty_indices]

    @property
    def colors(self):
        if self._colors is None:
            self._get_colors()
        return self._colors

    @property
    def ncol(self):
        if self._colors is None:
            self._get_colors()
        return len(self.colors)

    def _get_colors(self, stride=1):
        """Get all colors present in the stack (every `stride`-th slice)."""
        self._colors = check_colors(self.imgs, nmax=8, stride=stride)
        self._ncol = len(self._colors)

    @property
    def counts(self):
        """the number of pixels filled in each column for each material"""
        if self._counts is None:
            # palette index of a pixel: find its packed color in the sorted
            # packed palette (binary search), `order` maps back to the index
            codes = pack_colors(self.colors)
            order = np.argsort(codes)
            sorted_codes = codes[order]
            imgs, ncol = self.imgs, self.ncol

            # each thread counts a range of slices into its own array,
            # the partial counts are added up at the end
            def count_slices(indices):
                counts = np.zeros((self.nx, self.ny, ncol), dtype=np.int32)
                for iz in indices:
                    idx = order[np.searchsorted(sorted_codes, pack_colors(imgs[:, :, iz]))]
                    for k in range(ncol):
                        counts[:, :, k] += idx == k
                return counts

            chunks = np.array_split(np.arange(self.nz), min(self.nz, 4 * (os.cpu_count() or 1)))
            with ThreadPoolExecutor() as pool:
                self._counts = sum(pool.map(count_slices, chunks))
        return self._counts

    def show_colors(self, titles=[], **kwargs):
        """Shows a figure with all colors

        Parameters
        ----------
        titles : list, optional
            list of color names, by default []

        other keywords are passedto the `Axes.Text` call

        Returns
        -------
        f, ax
            figure and axes handles
        """
        f = plt.figure(figsize=(len(self.colors), 1))
        ax = f.add_axes([0, 0, 1, 1])
        ax.imshow([self.colors])
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)

        if 'ha' not in kwargs or 'horizontalalignment' not in kwargs:
            kwargs['ha'] = 'center'

        if 'color' not in kwargs or 'c' not in kwargs:
            tcolors = [str(round(1 - rgb_to_hsv(*col)[-1] / 255))
                       for col in self.colors]
        else:
            tcolors = kwargs.pop('color', kwargs.pop('c', None))

        if len(titles) > 0:

            for i, title, tcol in zip(range(len(self.colors)), cycle(titles), cycle(tcolors)):
                ax.text(i, -0.35, title, c=tcol, **kwargs)
        return f, ax

    def color_index(self, color):
        """Index of `color` (e.g. `[0, 0, 0]`) in the palette `self.colors`.

        The palette is sorted by brightness and changes when colors are
        replaced, so look up the index right before using it.
        """
        matches = np.flatnonzero(np.all(self.colors == np.asarray(color), axis=-1))
        if len(matches) == 0:
            raise ValueError(f'color {list(color)} is not in the stack, '
                             f'the colors are {self.colors.tolist()}')
        return int(matches[0])

    def color_table(self):
        """A table of the palette: index, color, and fraction of all voxels.

        Transparent colors (see `empty_indices`) are marked.
        """
        fractions = self.counts.sum((0, 1)) / (self.nx * self.ny * self.nz)
        empty = self.empty_indices
        lines = [f'{"index":>5}  {"color":<17} {"fraction":>8}']
        for i, (color, fraction) in enumerate(zip(self.colors, fractions)):
            rgb = ', '.join(f'{int(c):3d}' for c in color)
            lines += [f'{i:5d}  [{rgb}] {100 * fraction:7.3g} %' + ('  (transparent)' if i in empty else '')]
        return '\n'.join(lines)

    def show_3d(self, fname=None, empty=None, cell=0.25, bg=(0, 0, 0), height=500):
        """Interactive 3D view of the stack (rotate, zoom) in the browser.

        The stack is averaged into cells of about `cell` mm and rendered in the
        browser with WebGL2, see `astro3d.viewer`. In Jupyter, the view is shown
        inline, call `.open()` on the result to open it in the web browser.

        Parameters
        ----------
        fname : None | str | Path, optional
            if given, the viewer is also saved as this HTML file
        empty : None | list, optional
            the transparent (clear) colors as palette indices or RGB colors,
            by default the transparent colors of the stack (`empty_indices`)
        cell : float, optional
            approximate cell size in mm, by default 0.25. Smaller cells show
            more detail, but make the page larger and slower.
        bg : array, optional
            initial background color (RGB), by default black
        height : int, optional
            height of the inline view in pixels, by default 500

        Returns
        -------
        astro3d.viewer.Viewer3D
            the viewer, use `.save(path)` or `.open()` on it
        """
        from .viewer import stack_volume, Viewer3D

        if empty is None:
            empty_colors = self._empty_colors
            if len(empty_colors) == 0:
                raise ValueError(
                    'no transparent colors are set. Set `stack.empty_indices` or pass `empty` '
                    '(palette indices or RGB colors). The colors are:\n' + self.color_table())
        else:
            empty_colors = np.array([self.colors[e] if np.ndim(e) == 0 else e for e in empty])

        vol, size = stack_volume(self.imgs, [self.dx, self.dy, self.dz], empty_colors, cell=cell)
        title = self.directory.name if self.directory is not None else 'astro3d stack'
        viewer = Viewer3D(vol, size, [self.dx, self.dy, self.dz], title=title, bg=bg, height=height)
        if fname is not None:
            viewer.save(fname)
        return viewer

    def replace_color(self, i_col, new_col):
        """Replaces the color of index `i_col` with the new color `new_col`.

        The stack is changed in place (like `add_logo`): if the stack was
        created from a numpy array, that array is changed too.
        """
        old_code = pack_colors(self.colors[i_col])
        new_col = np.array(new_col, dtype=self.imgs.dtype)

        # if the old color was transparent, the new one is
        if len(self._empty_colors) > 0:
            was_empty = np.all(self._empty_colors == self.colors[i_col], -1)
            self._empty_colors[was_empty] = new_col
        imgs = self.imgs

        # slice by slice in parallel threads: `imgs[:, :, iz]` is a view, so
        # the assignment changes the stack directly, without a full copy
        def replace_in_slice(iz):
            layer = imgs[:, :, iz]
            layer[pack_colors(layer) == old_code] = new_col

        self._imgs.flags.writeable = True
        try:
            with ThreadPoolExecutor() as pool:
                list(pool.map(replace_in_slice, range(self.nz)))
        finally:
            self._imgs.flags.writeable = False
        self.reset()

    def replace_color_mix(self, i_col, repl_colors, f=[1]):
        """Replaces the color at index `i_col` with a *mix* of new colors.

        Each voxel of that color randomly gets one of the new colors, with
        probabilities `f`. The stack is changed in place, like `replace_color`.

        Parameters
        ----------
        i_col : int
            index of the color to be replaced within self.colors
        repl_colors : list of colors
            the colors that should replace the original color. the relative
            abundance of each is given by `f`.
        f : list of floats, optional
            the mixing ratios of the colors, should add to 1, by default [1]
        """
        repl_colors = np.array(repl_colors, dtype=self.imgs.dtype, ndmin=2)
        f = np.array(f, dtype=float, ndmin=1)
        if len(f) != len(repl_colors):
            raise ValueError(
                'Each new color needs a relative abundance given in `f`.')
        if np.any(f < 0) or abs(f.sum() - 1) > 1e-8:
            raise ValueError('the f factors need to be >= 0 and sum to 1.')

        old_code = pack_colors(self.colors[i_col])
        cum_f = np.cumsum(f)
        imgs = self.imgs

        # slice by slice in parallel threads, as in `replace_color`. Each slice
        # uses its own random generator: the global one (`np.random.rand`)
        # is shared by all threads, which then wait for each other.
        seeds = np.random.SeedSequence().spawn(self.nz)

        def replace_in_slice(iz):
            layer = imgs[:, :, iz]
            mask = pack_colors(layer) == old_code
            rand = np.random.default_rng(seeds[iz]).random(np.count_nonzero(mask))
            choice = np.minimum(np.searchsorted(cum_f, rand, side='right'), len(f) - 1)
            layer[mask] = repl_colors[choice]

        self._imgs.flags.writeable = True
        try:
            with ThreadPoolExecutor() as pool:
                list(pool.map(replace_in_slice, range(self.nz)))
        finally:
            self._imgs.flags.writeable = False
        # reset as colors might have changed
        self.reset()

    def show_histogram(self, empty_indices=None):
        """Shows a histogram of all non-transparent materials.

        Parameters
        ----------
        empty_indices : list, optional
            indices within colors that count as empty (void or transparent), defaults to class attribute `empty_indices`

        Returns
        -------
        figure, axes
            figure and axes objects
        """
        if empty_indices is None:
            empty_indices = self.empty_indices
        rest = self._get_nonempty(empty_indices)

        f, ax = plt.subplots()
        _ = ax.hist(self.counts[:, :, rest].ravel(),
                    bins=np.linspace(0, 20, 21) - 0.5)
        ax.set_yscale('log')
        ax.set_xlim(right=20)
        return f, ax

    def show_counts(self, vmax=10, empty_indices=None):
        """display the distribution of colors along the vertical dimension.

        Parameters
        ----------
        vmax : int, optional
            upper end of the color scale, by default 10

        empty_indices : array, optional
            which indices to skip, defaults to attribute self.empty_indices

        Returns
        -------
        figure, axis
            returns the figure and axis object
        """
        if empty_indices is None:
            empty_indices = self.empty_indices

        n_columns = self.ncol - len(empty_indices)

        f, ax = plt.subplots(2, n_columns, figsize=(
            5 * n_columns, 5), gridspec_kw={'height_ratios': [1, 20]}, dpi=150)

        ax = np.array(ax, ndmin=2)
        if n_columns == 1:
            ax = ax.T

        i_column = -1

        for ic, col in enumerate(self.colors):
            # skip the transparent regions
            if ic in self.empty_indices:
                continue
            i_column += 1

            # assign a color map from white to that color
            # for colors close to white, we invert it
            if np.any(col > 1.):
                col = col / 255
            if (col).sum() > 2.8:
                bg = [0., 0., 0.]
            else:
                bg = [1., 1., 1.]
            cmap = LinearSegmentedColormap.from_list('my', [bg, col])

            # plotting
            cc = ax[1, i_column].imshow(
                self.counts[:, :, ic].T, vmin=0, vmax=vmax, origin='lower', cmap=cmap)
            ax[1, i_column].set_aspect(self.dpi_x / self.dpi_y)
            f.colorbar(cc, cax=ax[0, i_column], orientation='horizontal')

            ax[1, i_column].set_xlabel('x [voxel]')
            ax[1, i_column].set_ylabel('y [voxel]')

        return f, ax

    @property
    def dimension(self):
        "[x, y, z] size in cm"
        return [self.nx * self.dx, self.ny * self.dy, self.nz * self.dz]

    def show_info(self, empty_indices=None):
        "prints some infos about the image stack (size, filling factor, ...)"
        # indices of the non-transparent
        if empty_indices is None:
            empty_indices = self.empty_indices
        rest = self._get_nonempty(empty_indices)

        print(f'There are {self.ncol} colors in this image:')
        for i, row in enumerate(self.colors):
            print(f'- {row.tolist()}' + (i in empty_indices) * ' (transp.)')

        dim = self.dimension

        print(f'{self.nz} files')
        print(f'dimension = {dim[0]:.2f} x {dim[1]:.2f} x {dim[2]:.2f} cm')
        print(
            f'filling fraction: {1 - self.counts[:, :, empty_indices].sum() / (self.nx * self.ny * self.nz):.2%}')

        print(
            f'nr of fully transparent columns: {(self.counts[:, :, rest].sum(-1) == 0).sum() / (self.nx * self.ny * self.nz):.2%}')
        print(
            f'most opaque pixel has {self.counts[:, :, rest].sum(-1).max():n} filled pixels (={self.counts[:, :, rest].sum(-1).max() / self.nz:.2%} of all layers are filled)')

        print('mean counts in non-transparent columns: ' + ', '.join(
            [f'{np.mean(self.counts[:, :, i][self.counts[:, :, i] != 0]):.2g}' for i in range(self.ncol)]))

    def show_transparency_estimate(self, empty_indices=None):
        "shows a map of the estimated projected transparency"

        if empty_indices is None:
            empty_indices = self.empty_indices
        rest = self._get_nonempty(empty_indices)

        f, axs = plt.subplots(1, 3, figsize=(
            11, 3), dpi=100, tight_layout=True)

        opts = dict(cmap='gray', origin='lower')
        summed_image = self.counts[:, :, rest].sum(-1)

        ax = axs[0]
        cc = ax.imshow(summed_image.T, **opts, vmin=0, vmax=7)
        ax.set_aspect(self.dpi_x / self.dpi_y)
        plt.colorbar(cc, ax=ax).set_label('# of opaque pixes along LOS')

        ax = axs[1]
        i = ax.imshow(summed_image.T, vmin=0, vmax=summed_image.max(), **opts)
        ax.set_aspect(self.dpi_x / self.dpi_y)
        plt.colorbar(i, ax=ax).set_label('# of opaque pixes along LOS')

        ax = axs[-1]
        counts, bins, patches = ax.hist(
            summed_image.ravel(), bins=np.arange(summed_image.max()))
        ax.set_yscale('log')
        ax.set_xlabel('number of filled voxels in column')
        ax.set_xlabel('count')
        return f, ax

    def get_view(self, view='xy', bg=(255, 255, 255), n_tauone=7, backward=False):
        """computes an approximate render view, assuming the optical depth is around `n_tauone` pixels.

        `show_view` plots this image, use `get_view` to get the image itself.

        Parameters
        ----------
        view : str
            viewing direction: 'xy' (default), 'xz', 'yz'

        bg : array, optional
            background image color, default white, i.e. [255, 255, 255]

        n_tauone : int, optional
            after how many pixels the print becomes optically thick, by default 7

        backward : bool
            view from opposite direction, default: looking in ascending direction

        Returns
        -------
        image : array
            rendered image
        extent: list
            extent of the image
        aspect: float
            aspect ratio for plotting image real-world aspect
        """

        if view not in ['xy', 'xz', 'yz']:
            raise ValueError('invalid view')

        # the two image axes and the ray axis (0=x, 1=y, 2=z) of each view
        ax1, ax2, ray = {'xy': (0, 1, 2), 'xz': (0, 2, 1), 'yz': (1, 2, 0)}[view]
        n1, n2 = self.imgs.shape[ax1], self.imgs.shape[ax2]
        x = [0, n1]
        y = [0, n2]

        aspect = getattr(self, f'dpi_{view[0]}') / \
            getattr(self, f'dpi_{view[1]}')

        # Stacks read from files are a view with a flipped y axis (negative
        # stride). Fortran needs positive strides, so f2py would copy the whole
        # stack. Instead, we pass the un-flipped array (no copy) and flip
        # the direction of the rays or the resulting image along y.
        data = np.asarray(self.imgs, dtype=np.uint8)
        flip_y = data.strides[1] < 0
        if flip_y:
            data = data[:, ::-1]
            if ray == 1:
                backward = not backward

        # the fortran routine reads the uint8 stack as (3, nx, ny, nz) int8
        # array: same memory, so f2py does not convert it to a larger integer
        data = data.transpose(3, 0, 1, 2).view(np.int8)
        empty = np.array(self.colors[self.empty_indices], dtype=np.int32).reshape(-1, 3).T
        bg = np.ones(3) * bg

        # backward=False: the observer sits at index 0 and looks in ascending direction.
        fmodule.set_threads()
        image = fmodule.render_view(
            data, ray + 1, int(backward), n_tauone, empty, bg, n1, n2).transpose(1, 2, 0)

        # undo the flip of y in the image
        if flip_y and ray == 1:
            backward = not backward
        if flip_y and ax1 == 1:
            image = image[::-1]
        if flip_y and ax2 == 1:
            image = image[:, ::-1]

        if view == 'xy':
            if not backward:
                y = y[::-1]
                image = image[:, ::-1]
        elif view == 'xz':
            if backward:
                x = x[::-1]
                image = image[::-1, :]
        elif view == 'yz':
            if not backward:
                x = x[::-1]
                image = image[::-1, :]

        extent = [*x, *y]

        return image, extent, aspect

    def show_view(self, view, bg=(255, 255, 255), n_tauone=7, backward=False, ax=None, **kwargs):
        """plots an approximate render view from bottom, assuming the optical depth is around `n_tauone` pixels.

        Parameters
        ----------

        view : str
            viewing direction: 'xy' (default), 'xz', 'yz'

        n_tauone : int, optional
            after how many pixels the print becomes optically thick, by default 7, for colors 10 or so is better

        bg : array, optional
            background image color, default white, i.e. [255, 255, 255]

        backward : bool
            view from opposite direction, default: looking in ascending direction

        ax : matplotlib axes
            into which axes to plot, will create new figure/axes if None

        Returns
        -------
        figure, axes of the rendered view
        """

        bg = tuple((np.ones(3) * bg).astype(int))

        image, extent, aspect = self.get_view(
            n_tauone=n_tauone, bg=bg, view=view, backward=backward)

        if ax is None:
            f, ax = plt.subplots()
        else:
            f = ax.figure

        ax.imshow(image.transpose(1, 0, 2).astype(
            int), extent=extent, origin='lower')
        ax.set_aspect(aspect)
        ax.set_xlabel(view[0] + '-axis')
        ax.set_ylabel(view[1] + '-axis')

        return f, ax

    def show_all_sides(self):
        "Make a plot of all 6 sides (takes some time!)"
        f, ax = plt.subplots(3, 2, figsize=(8, 10))

        for ix, backward in enumerate([True, False]):
            for iy, view in enumerate(['xy', 'xz', 'yz']):
                image, extent, aspect = self.get_view(
                    view=view, backward=backward)
                ax[iy, ix].imshow(image.transpose(1, 0, 2).astype(
                    int), extent=extent, origin='lower')
                ax[iy, ix].set_aspect(aspect)
                ax[iy, ix].set_title(f'backward = {backward}')
                ax[iy, 0].set_xlabel(view[0])
                ax[iy, 0].set_ylabel(view[1])
        return f, ax

    def three_views(self, bg=[255] * 3):

        # convert to tuple
        bg = tuple((np.ones(3) * bg).astype(int))

        f = plt.figure(figsize=(6, 6))
        gs = gridspec.GridSpec(
            2, 2,
            width_ratios=[1, self.imgs.shape[2] /
                          self.dpi_z / (self.imgs.shape[1] / self.dpi_y)],
            height_ratios=[1, self.imgs.shape[2] / self.dpi_z / (self.imgs.shape[0] / self.dpi_x)])
        gs.update(wspace=0.0, hspace=0.0)

        ax1 = plt.subplot(gs[0, 0])
        self.show_view(bg=bg, view='xy', ax=ax1, backward=True)
        ax1.set_xticks([])
        ax1.text(0.02, 0.99, 'top', color='red', ha='left',
                 va='top', transform=ax1.transAxes)

        ax3 = plt.subplot(gs[1, 0])
        self.show_view(bg=bg, view='xz', ax=ax3)
        ax3.text(0.02, 0.99, 'front', color='red', ha='left',
                 va='top', transform=ax3.transAxes)

        # special treatment to rotate right figure
        ax2 = plt.subplot(gs[0, 1])
        image, extent, aspect = self.get_view(bg=bg, view='yz', backward=True)
        ax2.imshow(image[:, ::-1].astype(int),
                   extent=np.array(extent)[[3, 2, 0, 1]], origin='lower')
        ax2.set_aspect(1 / aspect)
        ax2.set_xlabel('z-axis')
        ax2.set_ylabel('y-axis')
        ax2.xaxis.set_label_position('top')
        ax2.xaxis.tick_top()
        ax2.yaxis.set_label_position('right')
        ax2.yaxis.tick_right()
        ax2.text(0.02, 0.99, 'right', color='red', ha='left',
                 va='top', transform=ax2.transAxes)

        return f, [ax1, ax2, ax3]

    def add_shell(self, thickness, level=200,
                  bottom=True,
                  top=True,
                  left=True,
                  right=True,
                  front=True,
                  back=True):
        """adds a constant width shell around the image cube.

        Parameters
        ----------
        thickness : float
            shell thickness in cm
        level : int, optional
            grey scale value of the shell material, by default 200
        bottom, top, left, right, front, back : bool, optional
            whether or not to add the bottom, top, ... side of the shell, by default True
        """

        n_x = int(thickness / 2.54 * self.dpi_x)
        n_y = int(thickness / 2.54 * self.dpi_y)
        n_z = int(thickness / 2.54 * self.dpi_z)

        self.imgs = np.pad(self.imgs, (
            (left * n_x, right * n_x),
            (front * n_y, back * n_y),
            (bottom * n_z, top * n_z),
            (0, 0)),
            mode='constant', constant_values=level)

        self.nx, self.ny, self.nz = self.imgs.shape[:-1]

        self._counts = None

    def add_logo(self, fname, pos, width, depth, plane='xz',
                 height=None, flip_x=False, flip_y=False, pal=None, threshold=None,
                 clear=None, clear_front=False):
        """adds a logo to the image stack based on an image file

        There are two ways to convert the image:

        - `threshold` given: the brightness is mapped to two colors, dark
          (light) pixels get the first (second) color of `pal`.
        - `threshold` not given: colors and transparency are dithered together
          with the palette `pal` plus the transparent material `clear`. A pixel
          that is 30% opaque becomes a colored voxel with 30% probability, and
          clear otherwise (see `_dither_rgba`).

        In both cases, fully transparent pixels of the image leave the stack unchanged.

        Parameters
        ----------
        fname : str | pathlib.Path | Image | array
            file name of the logo image or an image object / array
        pos : array
            position of the logo in x, y, z in units of cm
        width : float
            logo width in cm. Can be set to `None` if height is given instead.
            Then `height` and keeping the aspect ratio will determine the width.
        depth : float
            depth of the image in cm (how thick it is). We recommend something like
            7-10 * dx to make it optically thick.
        plane : str
            in which plane the image should be printed: 'xy', 'yz', or 'xz' (default)
        height : float, optional
            height of logo, by default None which will keep the aspect ratio given `width`
        flip_x, flip_y : bool
            if the logo should be flipped in (its) x or y direction
        pal : None | array
            palette to use for dithering the logo. Will default to the `Base` color pallete
            specified by Stratasys.
        threshold : None | float
            If the image should not be dithered, but a brightness threshold (0.0 ... 1.0)
            should be used instead to make a binary image, pass this here. For an image
            made of a single print material, this gets rid of the dithering noise.
            The the low (high) brightness value will be filled with the first (second) entry of `pal`
        clear : None | array
            RGB color of the transparent material, by default the first
            transparent color of the stack (`self.colors[self.empty_indices[0]]`).
        clear_front : bool
            if True, the material in front of the logo is made transparent (`clear`),
            so that nothing blocks the view onto it. This only affects the columns
            covered by the logo. "Front" is the side seen in `three_views`:
            small y for `plane='xz'` (front), large z for `'xy'` (top),
            large x for `'yz'` (right).
        """
        if plane not in ['xy', 'yz', 'xz']:
            raise ValueError('plane does not exist')

        if pal is None:
            pal = [BaseBlack, BaseWhite, BaseCyan, BaseMagenta, BaseYellow]

        if clear is None and len(self.empty_indices) > 0:
            clear = self.colors[self.empty_indices[0]]
        if clear_front and clear is None:
            raise ValueError('`clear_front` needs the color of the transparent material: '
                             'pass `clear` or set `stack.empty_indices`')

        # convert image
        im2 = _convert_image(fname, width,
                             getattr(self, 'd' + plane[0]),  # e.g. self.dx
                             getattr(self, 'd' + plane[1]),  # e.g. self.dy
                             height=height, pal=pal, threshold=threshold, clear=clear)

        alpha_mask = im2[:, :, 3]
        im2 = im2[:, :, :3]

        if flip_x:
            im2 = im2[::-1, :]
            alpha_mask = alpha_mask[::-1, :]
        if flip_y:
            im2 = im2[:, ::-1]
            alpha_mask = alpha_mask[:, ::-1]

        # convert position from cm to index
        # (rounded: truncating would turn e.g. 4.9999 into 4)
        p0 = np.round(np.asarray(pos) / np.array([self.dx, self.dy, self.dz])).astype(int)

        if plane == 'xy':
            ndepth = round(depth / self.dz)
            im_size = [im2.shape[0], im2.shape[1], ndepth]
            im2 = im2[:, :, None, :]
            alpha_mask = alpha_mask[:, :, None, None]
        elif plane == 'yz':
            ndepth = round(depth / self.dx)
            im_size = [ndepth, im2.shape[0], im2.shape[1]]
            im2 = im2[None, :, :, :]
            alpha_mask = alpha_mask[None, :, :, None]
        elif plane == 'xz':
            ndepth = round(depth / self.dy)
            im_size = [im2.shape[0], ndepth, im2.shape[1]]
            im2 = im2[:, None, :, :]
            alpha_mask = alpha_mask[:, None, :, None]

        if any(p0 + im_size > self.imgs.shape[:-1]):
            raise ValueError(
                f'image block of size {im_size} put at {p0} exceeds stack size {self.imgs.shape[:-1]}')

        x0, y0, z0 = p0
        x1, y1, z1 = p0 + im_size

        self._imgs.flags.writeable = True
        try:
            # define a matching-size view into the stack
            block = self.imgs[x0:x1, y0:y1, z0:z1]

            # assign this array to the original image stack
            block[...] = np.where(alpha_mask == 255, im2, block)

            if clear_front:
                # the region between the logo and the outside, on the viewing
                # side, and the logo's footprint in it (as boolean array)
                footprint = alpha_mask[..., 0] == 255
                if plane == 'xz':
                    front = self.imgs[x0:x1, :y0, z0:z1]
                elif plane == 'xy':
                    front = self.imgs[x0:x1, y0:y1, z1:]
                elif plane == 'yz':
                    front = self.imgs[x1:, y0:y1, z0:z1]
                front[np.broadcast_to(footprint, front.shape[:3])] = np.asarray(clear)[:3]
        finally:
            self._imgs.flags.writeable = False
        self.reset()

    def add_streamlines(self, streamlines, radius=None, x=None, y=None, z=None, color=[0, 0, 0]):
        """adds streamlines to the image stack.

        Parameters
        ----------
        x, y, z : array
            the coordinates (x, y, z) of the slice, defaults to positoin within the image stack (in cm)
        streamlines : list of arrays
            each element in the list is a `(n,3)` sized array with the 3D positions of `n` points of a streamline.
        radius : float, optional
            with of the streamline, by default 2.5 cells in x-direction
        color : 3-element array
            color that will used for the streamline

        """

        if x is None:
            x = np.arange(self.imgs.shape[0]) * self.dx
        if y is None:
            y = np.arange(self.imgs.shape[1]) * self.dy
        if z is None:
            z = np.arange(self.imgs.shape[2]) * self.dz

        radius = radius or 2.5 * self.dx

        color = np.array(color, ndmin=1)
        if color.ndim != 1 and len(color) != 3:
            raise ValueError('color needs to have 3 entries.')

        zmin = min([np.array(streamline[:, 2]).min()
                   for streamline in streamlines]) - radius
        zmax = max([np.array(streamline[:, 2]).max()
                   for streamline in streamlines]) + radius

        # make image stack writeable
        self._imgs.flags.writeable = True
        try:
            for iz in tqdm(range(self.imgs.shape[2])):
                if (z[iz] < zmin) or (z[iz] > zmax):
                    continue

                mask = np.zeros([len(x), len(y)], dtype=bool)
                for line in streamlines:
                    mask = mask | fmodule.mark_streamline(
                        x, y, z[iz], radius, line)

                self.imgs[:, :, iz, :] = np.where(
                    mask[:, :, None], color[None, None, :], self.imgs[:, :, iz, :])
        finally:
            self._imgs.flags.writeable = False

        self.reset()

    def add_scale(self, L, p0, plane='xz', bar_ratio=0.2, color=[255, 0, 0], radius=None):
        """add a scale bar

        Parameters
        ----------
        L : float
            length of bar in cm
        p0 : array
            x, y, z position in cm
        plane : str, optional
            which plane of 'xy', 'yz', 'xz', by default 'xz'
        bar_ratio : float, optional
            ratio of bar height by bar length, by default 0.2
        color : list, optional
            color of the line, by default [255, 0, 0]
        radius : float, optional
            radius passed to `add_streamline`

        Raises
        ------
        ValueError
            if plane does not exist
        """
        if plane == 'xy':
            vec_x = np.array([1, 0, 0])
            vec_y = np.array([0, 1, 0])
        elif plane == 'yz':
            vec_x = np.array([0, 1, 0])
            vec_y = np.array([0, 0, 1])
        elif plane == 'xz':
            vec_x = np.array([1, 0, 0])
            vec_y = np.array([0, 0, 1])
        else:
            raise ValueError('plane needs to be xy, yz, xz')

        p0 = np.array(p0, ndmin=1)

        bar = np.array([
            [p0, p0 + L * vec_x],
            [p0 + bar_ratio / 2 * L * vec_y, p0 - bar_ratio / 2 * L * vec_y],
            [p0 + L * vec_x + bar_ratio / 2 * L * vec_y, p0 + L * vec_x - bar_ratio / 2 * L * vec_y]])

        self.add_streamlines(bar, color=color, radius=radius)

    def add_box(self, pos, length=1.0, color=[255, 0, 0]):
        """draw the sides of a cube: two squares, and 4 lines connecting them

        Parameters
        ----------
        pos : 3-element array
            (x, y, z) position of the box
        length : float or array, optional
            side-length of the cube, by default 1.0, can be array (lx, ly, lz)
        color : list, optional
            color of the box, by default [255, 0, 0]
        """
        length = length * np.ones(3)
        path = np.array(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]])
        vert = np.array([[0, 0, 0], [0, 0, 0.5], [0, 0, 1]])
        box = [
            path,
            path + [0, 0, 1],
            vert,
            vert + [0, 1, 0],
            vert + [1, 0, 0],
            vert + [1, 1, 0]]

        box = [length * b + pos for b in box]

        # add box
        self.add_streamlines(box, color=color)

    def add_sphere(self, pos, radius=0.1, color=[255, 0, 0]):
        """draw a filled sphere of given radius centered around `pos`

        Parameters
        ----------
        pos : array | list
            (x, y, z) position of the center
        radius : float, optional
            radius in cm, by default 0.1
        color : list, optional
            color of the sphere, by default [255, 0, 0]
        """
        ix = self._x.searchsorted(pos[0])
        iy = self._y.searchsorted(pos[1])
        iz = self._z.searchsorted(pos[2])

        nx = int(np.ceil(radius / self.dx))
        ny = int(np.ceil(radius / self.dy))
        nz = int(np.ceil(radius / self.dz))

        x, y, z = np.meshgrid(
            self._x[ix - nx:ix + nx + 1],
            self._y[iy - ny:iy + ny + 1],
            self._z[iz - nz:iz + nz + 1], indexing='ij')
        mask = ((x - pos[0])**2 + (y - pos[1]) **
                2 + (z - pos[2])**2) < radius**2

        color = np.array(color, ndmin=1)

        try:
            self._imgs.flags.writeable = True
            slice = self._imgs[
                ix - nx:ix + nx + 1,
                iy - ny:iy + ny + 1,
                iz - nz:iz + nz + 1, :]
            res = np.where(mask[:, :, :, None],
                           color[None, None, None, :], slice)
            slice[...] = res
        finally:
            self._imgs.flags.writeable = False

        self.reset()

    def add_text(self, text, pos, width, depth, plane='xz', height=None, col=[0, 0, 0],
                 flip_x=False, flip_y=False, size=100, family='sans-serif', weight='regular', bg=255):
        """Adds text to the image stack

        Parameters
        ----------
        text : str
            string to be printed in the image
        pos : array
            position of the logo in x, y, z in units of cm
        width : float
            logo width in cm
        depth : float
            depth of the image in cm

        plane : str
            in which plane the image should be printed: 'xy', 'yz', or 'xz' (default)
        height : float, optional
            height of logo, by default None
        col : list, optional
            color to be assigned at dark parts of logo, by default [0, 0, 0]
        flip_x, flip_y : bool
            if the logo should be flipped in (its) x or y direction
        size : int, optional
            font size, by default 100
        family : str, optional
            font family, by default 'sans-serif'
        weight : str, optional
            font weight, by default 'regular'
        bg : int | color, optional
            background brightness, by default `255` = white.
            can also be a color specification like `[128, 128, 128]`.

        """
        img = _get_text_image(
            text, size=size, family=family, weight=weight, bg=255)

        pal = [col, (bg * np.ones(3)).astype(np.uint8)]

        self.add_logo(img, pos=pos, width=width, depth=depth, plane=plane,
                      height=height, flip_x=flip_x, flip_y=flip_y, pal=pal, threshold=0.5)

    def save(self, i, path='.'):
        """write image layer i to `path`

        Parameters
        ----------
        i : int
            z-index of the layer
        path : str, optional
            path to store image. Filename will be like `slice_0001.png`, by default '.'
        """
        path = Path(path)
        imageio.imwrite(
            path / f'slice_{i:04d}.png', np.uint8(self.imgs[:, ::-1, i, :].transpose(1, 0, 2)))

    def save_images(self, path, i0=None, i1=None):
        """save all images between `i0` and `i1` to the directory `path`.

        Parameters
        ----------
        path : str | pathlib.Path
            directory into which to write the images
        i0 : int, optional
            initial index, by default 0
        i1 : int, optional
            final index, by default nz
        """

        # make output directory available & clean
        path = Path(path)
        if not path.is_dir():
            path.mkdir()
        else:
            files = list(path.glob('slice*.png'))
            if len(files) > 0:
                print('directory exists, deleting old files')
                for file in files:
                    file.unlink()

        # determine which slices to print
        i0 = i0 or 0
        i1 = i1 or self.nz - 1

        if (i0 != 0) or (i1 != self.nz - 1):
            print(
                f'only printing from index {i0} to {i1} = {(i1 - i0) * 2.54 / self.dpi_z:.2f} cm of it')

        indices = np.arange(i0, i1 + 1)

        # write in parallel threads: the PNG compression releases the GIL
        with ThreadPoolExecutor() as pool:
            list(tqdm(
                pool.map(self.save, indices, repeat(path)),
                total=len(indices)))

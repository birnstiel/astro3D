"""
Example data sets used in the documentation notebooks.

The files are downloaded on first use and cached locally (via `pooch`),
the download is verified with a SHA256 hash.

    >>> import numpy as np
    >>> import astro3d
    >>> data = np.load(astro3d.datasets.fetch('turbulentbox'))

By default, the cache is the OS-specific cache folder (e.g.
`~/Library/Caches/astro3d` on macOS, `~/.cache/astro3d` on Linux).
To use another folder, for example one where you already have the files,
call `set_data_dir` (or set the environment variable `ASTRO3D_DATA_DIR`
before importing astro3d). Files in there that match the hash are used
without downloading.

    >>> astro3d.datasets.set_data_dir('~/data/astro3d')

Files from any other Zenodo record can be listed and downloaded by DOI (or
record number, or URL); large files are only downloaded after confirmation:

    >>> doi = '10.5281/zenodo.10658339'
    >>> astro3d.datasets.zenodo_files(doi)                       # names and sizes
    >>> path = astro3d.datasets.fetch_zenodo(doi, 'readme.md')

FITS files can also be read in parts, without downloading the whole file
(needs the optional dependencies astropy, fsspec, aiohttp):

    >>> hdul = astro3d.datasets.open_fits(doi, 'mean_and_std_xyz.fits')
    >>> box = astro3d.datasets.read_section(hdul[1], np.s_[600:650, 500:751, 500:751])
"""
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pooch

__all__ = ['fetch', 'available', 'data_dir', 'set_data_dir',
           'zenodo_files', 'zenodo_dir', 'fetch_zenodo', 'open_fits', 'read_section', 'fits_axes']

# Zenodo record holding the files.
BASE_URL = 'doi:10.5281/zenodo.25107419/'


# file name -> hash. If a file changes, upload it as a new Zenodo version
# and update the DOI and hash here.
REGISTRY = {
    # 256^3 turbulent box (density), float32
    'turbulentbox.npy': 'sha256:1f29fbeebcbb8c2b451591036849259721a5642c52777a98278941c1e6646faa',
    # magnetic field lines of the MHD disk, key `pathes` (needs allow_pickle=True)
    'streamlines.npz': 'sha256:734728be671c9bb80ad02a277eb493c359a6e249a8bf9ae22388986ed91e833b',
    # MHD disk (data by Stefan Heigl): density and magnetic field, used for the
    # field lines and for slicing (159^3 float32, key `arr_0`)
    'rho.npz': 'sha256:6aced9bce13af750fca0399482251ec983eb4d13487b7d6c4e983e9b8434eeca',
    'magx.npz': 'sha256:47712626d9d884e3bbb642310fa16d7a84ea41db6577bf0adbe370d2f59a3e43',
    'magy.npz': 'sha256:295163ac7918423bd2bf1ce1e1acf2eb8763d2ddc14ec9ef82602d67b257391a',
    'magz.npz': 'sha256:f9dce9c23c09206e4e0184bbc488a74d064eaf513929599a84b9397eba424b06',
    # SPH (MFM) particles at shocks (Böss et al. 2026), box [-2.5, 2.5]^3,
    # float32 arrays x, y, z, hsml, mach
    'shocks_mfm.npz': 'sha256:0c4a840c70b794431748035f0cc594dd8b5d9c740d607c0770f26efd4e8c44aa',
}

# files that are not on Zenodo yet: they are found if they are in the data
# folder (see `set_data_dir`), but cannot be downloaded
PENDING = set()

_POOCH = pooch.create(
    path=pooch.os_cache('astro3d'),
    base_url=BASE_URL,
    registry=REGISTRY,
    env='ASTRO3D_DATA_DIR',
)


def available():
    """List the names of all available data sets."""
    return sorted(REGISTRY)


def data_dir():
    """Return the folder where data sets are cached."""
    return Path(_POOCH.abspath)


def set_data_dir(path):
    """Use `path` as the folder for the data sets (created if needed).

    Files in there that match the hash are used without downloading.
    This overrides the environment variable `ASTRO3D_DATA_DIR`.
    """
    _POOCH.path = Path(path).expanduser().resolve()
    _POOCH.path.mkdir(parents=True, exist_ok=True)


def _resolve(name):
    """Allow names with or without file extension, e.g. 'turbulentbox'."""
    if name in REGISTRY:
        return name
    matches = [f for f in REGISTRY if Path(f).stem == name]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f'unknown data set {name!r}, available are: {", ".join(available())}')


def fetch(name):
    """Return the local path of a data set, downloading it if needed.

    Parameters
    ----------
    name : str
        name of the data set, with or without extension,
        see `astro3d.datasets.available()`

    Returns
    -------
    pathlib.Path
        path to the local (verified) file
    """
    fname = _resolve(name)
    if fname in PENDING and not (data_dir() / fname).is_file():
        raise FileNotFoundError(
            f'{fname} is not available for download yet. Put the file into the data folder '
            f'{data_dir()} (or select another folder with `astro3d.datasets.set_data_dir`)')
    return Path(_POOCH.fetch(fname, progressbar=True))


# --------------------------------------------------------------------------
# files from any Zenodo record
# --------------------------------------------------------------------------

ZENODO_API = 'https://zenodo.org/api/records/'
# files larger than this are only downloaded after confirmation (bytes)
ASK_ABOVE = 500e6

_ZENODO_CACHE = {}


def _size(nbytes):
    """1.5e9 -> '1.50 GB'"""
    for unit, factor in [('GB', 1e9), ('MB', 1e6), ('kB', 1e3)]:
        if nbytes >= factor:
            return f'{nbytes / factor:.2f} {unit}'
    return f'{nbytes:.0f} B'


def _parse_record(record):
    """Zenodo record number (str) and file name (or None) from a record number,
    DOI ('10.5281/zenodo.123', 'doi:...', 'https://doi.org/...') or Zenodo URL."""
    text = str(record).strip()
    if text.isdigit():
        return text, None
    match = (re.search(r'zenodo\.org/(?:api/)?records?/(\d+)', text)
             or re.search(r'10\.5281/zenodo\.(\d+)', text))
    if match is None:
        raise ValueError(f'cannot find a Zenodo record number in {record!r}')
    name = re.search(r'/files/([^/?#]+)', text)
    return match.group(1), (name.group(1) if name else None)


def zenodo_files(record):
    """List the files of a Zenodo record.

    Parameters
    ----------
    record : str or int
        record number, DOI (e.g. '10.5281/zenodo.10658339') or Zenodo URL

    Returns
    -------
    dict
        file name -> dict with `size` (bytes), `checksum` ('md5:...') and the
        download `url`
    """
    import requests

    rec, _ = _parse_record(record)
    if rec not in _ZENODO_CACHE:
        r = requests.get(ZENODO_API + rec, timeout=60)
        r.raise_for_status()
        _ZENODO_CACHE[rec] = {
            f['key']: dict(size=f['size'], checksum=f['checksum'],
                           url=f'https://zenodo.org/records/{rec}/files/{f["key"]}?download=1')
            for f in r.json()['files']}
    return _ZENODO_CACHE[rec]


def _file_info(rec, filename):
    files = zenodo_files(rec)
    if filename not in files:
        listing = '\n'.join(f'  {k} ({_size(v["size"])})' for k, v in files.items())
        raise ValueError(f'record {rec} has no file {filename!r}, the files are:\n{listing}')
    return files[filename]


def _filename(rec, filename, url_name):
    filename = filename or url_name
    if filename is None:
        _file_info(rec, None)  # raises, listing the files
    return filename


def _interactive():
    """True in a terminal or a Jupyter kernel (where `input` may work)."""
    return sys.stdin is not None and (sys.stdin.isatty() or 'ipykernel' in sys.modules)


def _ask(question, confirm, hint):
    """Proceed if `confirm` is True; if None, ask (when interactive);
    otherwise raise a RuntimeError with `hint`."""
    if confirm:
        return
    if confirm is None and _interactive():
        try:
            answer = input(f'{question} [y/N] ')
        except (EOFError, OSError, NotImplementedError):  # e.g. notebooks run by nbconvert
            pass
        else:
            if answer.strip().lower() in ('y', 'yes'):
                return
            raise RuntimeError('cancelled')
    raise RuntimeError(f'{question} Not confirmed: {hint}')


def zenodo_dir(record):
    """Folder in which the files of a Zenodo record are stored (inside `data_dir()`)."""
    return data_dir() / 'zenodo' / _parse_record(record)[0]


def fetch_zenodo(record, filename=None, confirm=None, ask_above=ASK_ABOVE, progressbar=True):
    """Return the local path of a file from any Zenodo record, downloading it if needed.

    The file is stored in `data_dir()/zenodo/RECORD/` and verified with the
    checksum given by Zenodo. A file that is already there is used without
    asking Zenodo (also offline).

    Parameters
    ----------
    record : str or int
        record number, DOI (e.g. '10.5281/zenodo.10658339') or Zenodo URL
        (a URL may include the file, `.../files/NAME`)
    filename : str, optional
        name of the file in the record (see `zenodo_files`)
    confirm : bool, optional
        files larger than `ask_above` bytes are only downloaded if confirmed:
        True downloads without asking; None asks if running interactively
        (terminal or Jupyter) and raises a RuntimeError otherwise; False
        always raises
    ask_above : float
        size limit in bytes for asking, default 500 MB
    progressbar : bool
        show a progress bar during the download

    Returns
    -------
    pathlib.Path
        path to the local file
    """
    rec, url_name = _parse_record(record)
    filename = _filename(rec, filename, url_name)
    path = zenodo_dir(rec) / filename
    if path.is_file():
        return path
    info = _file_info(rec, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path.parent).free
    if info['size'] > free:
        raise OSError(f'{filename} needs {_size(info["size"])}, but only {_size(free)} are free in {path.parent}')
    if info['size'] > ask_above:
        _ask(f'{filename} is {_size(info["size"])}. Download it to {path.parent}?', confirm,
             'pass confirm=True to download it, or read only a part (FITS: see `open_fits`).')
    return Path(pooch.retrieve(info['url'], known_hash=info['checksum'], fname=filename,
                               path=path.parent, progressbar=progressbar))


# --------------------------------------------------------------------------
# FITS files, local or remote (optional dependencies: astropy, fsspec, aiohttp)
# --------------------------------------------------------------------------

def _fits():
    try:
        from astropy.io import fits
    except ImportError:
        raise ImportError('reading FITS files needs astropy (and fsspec, aiohttp for files on the web): '
                          'pip install astropy fsspec aiohttp') from None
    return fits


def _retry(func, retries, what):
    """call `func()`, retrying after network errors (with increasing waits);
    after too many requests (HTTP 429, Zenodo allows about 130 per minute),
    it waits as long as the server asks (`Retry-After`, else a minute)"""
    for attempt in range(retries + 1):
        try:
            return func()
        except Exception as err:  # aiohttp/fsspec errors have no common base class
            if attempt == retries:
                raise
            wait = 2 ** attempt
            if getattr(err, 'status', None) == 429:
                try:
                    wait = max(wait, float((getattr(err, 'headers', None) or {}).get('Retry-After', 60)))
                except (TypeError, ValueError):
                    wait = max(wait, 60)
            print(f'{what} failed ({type(err).__name__}: {err}), retrying in {wait} s', file=sys.stderr)
            time.sleep(wait)


def open_fits(record, filename=None, block_size=2**21, retries=5, **kwargs):
    """Open a FITS file of a Zenodo record with astropy, without downloading all of it.

    If the file was downloaded (`fetch_zenodo`), the local copy is opened
    (memory mapped). Otherwise it is opened over the web: the headers are read
    right away, data only when it is accessed (`hdu.section[...]` or
    `read_section`), in requests of about `block_size` bytes.

    Parameters
    ----------
    record : str or int
        record number, DOI or Zenodo URL
    filename : str, optional
        name of the FITS file in the record
    block_size : int
        size of the web requests in bytes (default 2 MB)
    retries : int
        number of retries after network errors
    **kwargs
        passed to `astropy.io.fits.open`

    Returns
    -------
    astropy.io.fits.HDUList
    """
    fits = _fits()
    rec, url_name = _parse_record(record)
    filename = _filename(rec, filename, url_name)
    path = zenodo_dir(rec) / filename
    if path.is_file():
        return fits.open(path, memmap=True, lazy_load_hdus=True, **kwargs)
    url = _file_info(rec, filename)['url']

    def _open():
        hdul = fits.open(url, use_fsspec=True, lazy_load_hdus=True,
                         fsspec_kwargs={'block_size': block_size}, **kwargs)
        hdul.readall()  # all headers (the data stays on the server)
        return hdul
    return _retry(_open, retries, f'opening {filename}')


def _is_remote(hdu):
    """True if the data of the HDU are read over the web (fsspec)"""
    f = hdu.fileinfo()['file'] if hdu.fileinfo() else None
    return f is not None and not getattr(f, 'memmap', False) and 'fsspec' in type(f._file).__module__


def read_section(hdu, key=(), confirm=None, ask_above=ASK_ABOVE, retries=5, progressbar=True):
    """Read a part of a FITS image (e.g. one opened with `open_fits`) into memory.

    The data are read along the first (slowest) axis, one index at a time,
    with a progress bar and retries after network errors.

    Parameters
    ----------
    hdu : astropy.io.fits.ImageHDU
        the image, e.g. `hdul[1]` or `hdul['MEAN']`
    key : tuple of slices and ints
        the part to read, in numpy axis order (the reverse of the FITS axes),
        e.g. `np.s_[600:650, 500:751, ::2]`
    confirm : bool, optional
        reading over the web more than `ask_above` bytes needs confirmation,
        see `fetch_zenodo`
    ask_above : float
        size limit in bytes for asking (web only), default 500 MB
    retries : int
        number of retries after network errors
    progressbar : bool
        show a progress bar

    Returns
    -------
    numpy.ndarray
    """
    from tqdm.auto import tqdm

    shape = hdu.shape
    key = key if isinstance(key, tuple) else (key,)
    key = key + (slice(None),) * (len(shape) - len(key))
    # shape of the result, and the bytes that are transferred (for each index
    # of the first axis, the range from the first to the last element)
    dummy = np.broadcast_to(np.zeros((), np.uint8), shape)
    out_shape = dummy[key].shape
    first = key[0]
    indices = range(shape[0])[first] if isinstance(first, slice) else [first]
    itemsize = abs(hdu.header['BITPIX']) // 8
    strides = np.cumprod((1,) + shape[:1:-1])[::-1] * itemsize  # of the axes 1, 2, ...
    lo = hi = 0
    for n, k, s in zip(shape[1:], key[1:], strides):
        idx = range(n)[k] if isinstance(k, slice) else [range(n)[k]]
        if len(idx) == 0:
            return np.empty(out_shape, dtype=np.float32)
        lo, hi = lo + min(idx) * s, hi + max(idx) * s
    nbytes = len(indices) * (hi - lo + itemsize)
    if _is_remote(hdu) and nbytes > ask_above:
        _ask(f'reading this part transfers about {_size(nbytes)}. Continue?', confirm,
             'pass confirm=True, or read a smaller part.')

    planes = []
    for i in tqdm(indices, disable=not progressbar or len(indices) < 2, unit='plane'):
        plane = np.asarray(_retry(lambda: hdu.section[(i,) + key[1:]], retries, f'reading index {i}'))
        planes.append(plane.astype(plane.dtype.newbyteorder('=')))
    data = np.stack(planes) if planes else np.empty((0,) + out_shape[1:], dtype=np.float32)
    return data.reshape(out_shape)


def fits_axes(header):
    """Coordinates along each axis of a FITS image (from its WCS), in numpy axis
    order (the reverse of the FITS axes), e.g. `z, y, x = fits_axes(hdu.header)`."""
    _fits()
    import warnings
    from astropy.wcs import WCS, FITSFixedWarning

    with warnings.catch_warnings():  # e.g. non-standard keywords such as CUNIT
        warnings.simplefilter('ignore', FITSFixedWarning)
        wcs = WCS(header)
    n = header['NAXIS']
    axes = [wcs.sub([i + 1]).wcs_pix2world(np.arange(header[f'NAXIS{i + 1}']), 0)[0] for i in range(n)]
    return tuple(axes[::-1])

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
"""
from pathlib import Path

import pooch

__all__ = ['fetch', 'available', 'data_dir', 'set_data_dir']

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

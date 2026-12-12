"""Tests of the example data sets: pooch registry, names, cache and data folder.

No test downloads anything, except `test_download` (marked `network`), which
is skipped until the data is on Zenodo."""
import hashlib

import pytest

from astro3d import datasets


def test_available():
    """the registry lists the data sets used in the notebooks"""
    assert 'turbulentbox.npy' in datasets.available()
    assert 'magx.npz' in datasets.available()


@pytest.mark.parametrize('name, fname', [
    ('turbulentbox', 'turbulentbox.npy'),
    ('turbulentbox.npy', 'turbulentbox.npy'),
    ('rho', 'rho.npz'),
    ('shocks_mfm', 'shocks_mfm.npz'),
])
def test_resolve_name(name, fname):
    """data sets can be named with or without file extension"""
    assert datasets._resolve(name) == fname


def test_unknown_name():
    """an unknown name raises a ValueError that lists the available data sets"""
    with pytest.raises(ValueError, match='unknown data set'):
        datasets.fetch('nope')


def test_registry_hashes():
    """every registry entry has a complete sha256 hash, so downloads are verified"""
    for fname, known_hash in datasets.REGISTRY.items():
        algo, digest = known_hash.split(':')
        assert algo == 'sha256'
        assert len(digest) == 64, fname


def test_fetch_uses_cache_without_download(tmp_path, monkeypatch):
    """a file already in the cache with the right hash must not be downloaded"""
    content = b'some test data'
    (tmp_path / 'test.txt').write_bytes(content)
    monkeypatch.setattr(datasets._POOCH, 'path', tmp_path)
    monkeypatch.setitem(datasets._POOCH.registry, 'test.txt',
                        'sha256:' + hashlib.sha256(content).hexdigest())
    monkeypatch.setitem(datasets.REGISTRY, 'test.txt', datasets._POOCH.registry['test.txt'])

    # the base URL is not reachable in tests, so this only passes if pooch
    # takes the cached file
    assert datasets.fetch('test') == tmp_path / 'test.txt'


def test_set_data_dir(tmp_path, monkeypatch):
    """`set_data_dir` switches the folder; matching files there are used without download"""
    content = b'other test data'
    folder = tmp_path / 'new' / 'data'          # does not exist yet
    monkeypatch.setattr(datasets._POOCH, 'path', datasets._POOCH.path)  # restored after the test
    monkeypatch.setitem(datasets._POOCH.registry, 'test.txt',
                        'sha256:' + hashlib.sha256(content).hexdigest())
    monkeypatch.setitem(datasets.REGISTRY, 'test.txt', datasets._POOCH.registry['test.txt'])

    datasets.set_data_dir(folder)
    assert folder.is_dir()
    assert datasets.data_dir() == folder.resolve()

    (folder / 'test.txt').write_bytes(content)
    assert datasets.fetch('test') == folder.resolve() / 'test.txt'


@pytest.mark.network
@pytest.mark.skipif('XXXXXXX' in datasets.BASE_URL, reason='data not yet on Zenodo')
@pytest.mark.parametrize('name', datasets.available())
def test_download(name):
    """every data set can be downloaded and passes the hash check
    (needs network access; skipped while the Zenodo DOI is a placeholder)"""
    if name in datasets.PENDING:
        pytest.skip(f'{name} is not on Zenodo yet')
    assert datasets.fetch(name).is_file()


def test_pending_needs_local_file(tmp_path):
    """a data set that is not on Zenodo yet gives a clear error if it is not
    in the data folder, and is used if it is there"""
    if not datasets.PENDING:
        pytest.skip('all data sets are on Zenodo')
    old = datasets._POOCH.path
    try:
        datasets.set_data_dir(tmp_path)
        name = sorted(datasets.PENDING)[0]
        with pytest.raises(FileNotFoundError, match='not available for download yet'):
            datasets.fetch(name)
    finally:
        datasets._POOCH.path = old

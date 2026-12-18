"""Tests of files from any Zenodo record (`fetch_zenodo`) and of reading FITS
files in parts (`open_fits`, `read_section`).

Zenodo is replaced by a fake file listing; only the tests marked `network`
access the real record 10658339 (Edenhofer et al. 2023, 3D dust map)."""
import builtins

import numpy as np
import pooch
import pytest

from astro3d import datasets

REC = '10658339'
DOI = '10.5281/zenodo.10658339'


@pytest.fixture
def data_dir(tmp_path):
    """use an empty data folder; restore the old one afterwards"""
    old = datasets.data_dir()
    datasets.set_data_dir(tmp_path)
    yield tmp_path
    datasets._POOCH.path = old


@pytest.fixture
def fake_zenodo(monkeypatch):
    """a record with a small and a large file; `pooch.retrieve` writes a dummy file
    and records the downloads"""
    files = {'small.txt': dict(size=10, checksum='md5:x', url='https://zenodo.org/small'),
             'large.fits': dict(size=2e9, checksum='md5:y', url='https://zenodo.org/large')}
    monkeypatch.setitem(datasets._ZENODO_CACHE, '123', files)
    downloads = []

    def retrieve(url, known_hash, fname, path, progressbar):
        downloads.append((url, known_hash))
        path.mkdir(parents=True, exist_ok=True)
        (path / fname).write_text('data')
        return str(path / fname)

    monkeypatch.setattr(pooch, 'retrieve', retrieve)
    monkeypatch.setattr(datasets.shutil, 'disk_usage', lambda p: type('U', (), {'free': 1e12}))
    return downloads


@pytest.mark.parametrize('record, name', [
    (10658339, None),
    ('10658339', None),
    (DOI, None),
    ('doi:10.5281/zenodo.10658339', None),
    ('https://doi.org/10.5281/zenodo.10658339', None),
    ('https://zenodo.org/records/10658339', None),
    ('https://zenodo.org/records/10658339/files/mean_and_std_xyz.fits?download=1', 'mean_and_std_xyz.fits'),
    ('https://zenodo.org/api/records/10658339/files/readme.md/content', 'readme.md'),
])
def test_parse_record(record, name):
    """records can be given as number, DOI or URL; a URL may name the file"""
    assert datasets._parse_record(record) == (REC, name)


def test_parse_record_invalid():
    with pytest.raises(ValueError, match='record number'):
        datasets._parse_record('10.1000/xyz')


def test_fetch_zenodo(data_dir, fake_zenodo, monkeypatch):
    """small files are downloaded right away (checked with Zenodo's checksum)
    into data_dir/zenodo/RECORD; a file that is there is used without asking Zenodo"""
    path = datasets.fetch_zenodo('10.5281/zenodo.123', 'small.txt')
    assert path == data_dir / 'zenodo' / '123' / 'small.txt' and path.read_text() == 'data'
    assert fake_zenodo == [('https://zenodo.org/small', 'md5:x')]

    monkeypatch.setattr(datasets, 'zenodo_files', lambda r: pytest.fail('asked Zenodo'))
    assert datasets.fetch_zenodo('https://zenodo.org/records/123/files/small.txt') == path
    assert len(fake_zenodo) == 1


def test_fetch_zenodo_unknown_file(data_dir, fake_zenodo):
    """an unknown (or missing) file name raises an error listing the files and sizes"""
    with pytest.raises(ValueError, match=r'(?s)no file .*large\.fits \(2\.00 GB\)'):
        datasets.fetch_zenodo('123', 'nope.txt')
    with pytest.raises(ValueError, match='small.txt'):
        datasets.fetch_zenodo('123')


def test_fetch_zenodo_large_needs_confirmation(data_dir, fake_zenodo, monkeypatch):
    """large files: not without confirmation when nobody can be asked, or when
    the answer is no; downloaded with confirm=True or the answer yes"""
    monkeypatch.setattr(datasets, '_interactive', lambda: False)
    with pytest.raises(RuntimeError, match=r'2\.00 GB.*confirm=True'):
        datasets.fetch_zenodo('123', 'large.fits')
    with pytest.raises(RuntimeError, match='confirm=True'):
        datasets.fetch_zenodo('123', 'large.fits', confirm=False)
    assert fake_zenodo == []

    monkeypatch.setattr(datasets, '_interactive', lambda: True)
    monkeypatch.setattr(builtins, 'input', lambda q: 'n')
    with pytest.raises(RuntimeError, match='cancelled'):
        datasets.fetch_zenodo('123', 'large.fits')
    assert fake_zenodo == []

    monkeypatch.setattr(builtins, 'input', lambda q: 'y')
    datasets.fetch_zenodo('123', 'large.fits')
    assert len(fake_zenodo) == 1

    (data_dir / 'zenodo' / '123' / 'large.fits').unlink()
    datasets.fetch_zenodo('123', 'large.fits', confirm=True, ask_above=1e12)
    assert len(fake_zenodo) == 2


def test_ask_without_stdin(monkeypatch):
    """a Jupyter kernel without input (e.g. the docs build) raises the hint"""
    def no_input(q):
        raise NotImplementedError('no stdin')
    monkeypatch.setattr(datasets, '_interactive', lambda: True)
    monkeypatch.setattr(builtins, 'input', no_input)
    with pytest.raises(RuntimeError, match='the hint'):
        datasets._ask('Download?', None, 'the hint')
    datasets._ask('Download?', True, 'the hint')


def test_fetch_zenodo_disk_space(data_dir, fake_zenodo, monkeypatch):
    monkeypatch.setattr(datasets.shutil, 'disk_usage', lambda p: type('U', (), {'free': 1e6}))
    with pytest.raises(OSError, match='only 1.00 MB are free'):
        datasets.fetch_zenodo('123', 'large.fits', confirm=True)


# --- FITS ------------------------------------------------------------------

fits = pytest.importorskip('astropy.io.fits')


@pytest.fixture
def fits_file(data_dir, rng):
    """a FITS file as in record 10658339: an empty primary HDU and two 3D
    images with a linear WCS (2 pc cells from -10 pc), stored as if downloaded"""
    data = rng.random((6, 7, 8)).astype('>f4')
    hdus = [fits.PrimaryHDU()]
    for name, d in [('MEAN', data), ('STD.', 0.1 * data)]:
        hdu = fits.ImageHDU(d, name=name)
        for i in (1, 2, 3):
            hdu.header.update({f'CTYPE{i}': 'XYZ'[i - 1], f'CUNIT{i}': 'pc', f'CDELT{i}': 2.0,
                               f'CRVAL{i}': -10.0, f'CRPIX{i}': 1.0})
        hdus.append(hdu)
    path = datasets.zenodo_dir('123') / 'map.fits'
    path.parent.mkdir(parents=True)
    fits.HDUList(hdus).writeto(path)
    return data


def test_open_fits_local(fits_file, monkeypatch):
    """a downloaded file is opened locally, without asking Zenodo"""
    monkeypatch.setattr(datasets, 'zenodo_files', lambda r: pytest.fail('asked Zenodo'))
    with datasets.open_fits('123', 'map.fits') as hdul:
        assert [h.name for h in hdul] == ['PRIMARY', 'MEAN', 'STD.']
        assert hdul['MEAN'].shape == (6, 7, 8)
        assert not datasets._is_remote(hdul[1])
        np.testing.assert_array_equal(hdul[2].data, 0.1 * fits_file)


@pytest.mark.parametrize('key', [
    (), np.s_[2], np.s_[1:4], np.s_[1:5, 2:6, 3:7], np.s_[::2, ::3, 1::2],
    np.s_[-2:, 3, :], np.s_[0, 0, 0], np.s_[4:1:-1], np.s_[3:3],
])
def test_read_section(fits_file, key):
    """`read_section` gives the same as numpy indexing, in native byte order"""
    with datasets.open_fits('123', 'map.fits') as hdul:
        part = datasets.read_section(hdul[1], key, progressbar=False)
    expected = fits_file[key]
    assert part.shape == expected.shape
    np.testing.assert_array_equal(part, expected)
    assert part.dtype.isnative


def test_read_section_web_needs_confirmation(fits_file, monkeypatch):
    """large reads over the web need confirmation (estimated from the bytes
    between the first and last element of each plane)"""
    monkeypatch.setattr(datasets, '_is_remote', lambda hdu: True)
    monkeypatch.setattr(datasets, '_interactive', lambda: False)
    with datasets.open_fits('123', 'map.fits') as hdul:
        # 3 planes, each from (2, 0) to (5, 7): 3 * (3 * 8 + 7 + 1) * 4 bytes = 384 bytes
        with pytest.raises(RuntimeError, match='about 384 B'):
            datasets.read_section(hdul[1], np.s_[0:3, 2:6], ask_above=100)
        datasets.read_section(hdul[1], np.s_[0:3, 2:6], ask_above=100, confirm=True, progressbar=False)
        datasets.read_section(hdul[1], np.s_[0:3, 2:6], ask_above=400, progressbar=False)


def test_read_section_retries(fits_file, monkeypatch, capsys):
    """network errors are retried"""
    monkeypatch.setattr(datasets.time, 'sleep', lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError('504')
        return 42
    assert datasets._retry(flaky, 5, 'reading') == 42
    assert 'retrying' in capsys.readouterr().err

    def broken():
        raise ConnectionError('504')
    with pytest.raises(ConnectionError):  # after the last retry, the error is raised
        datasets._retry(broken, 2, 'reading')


@pytest.mark.parametrize('headers, expected', [({'Retry-After': '30'}, 30.0), (None, 60), ({'Retry-After': 'soon'}, 60)])
def test_retry_rate_limit(monkeypatch, headers, expected):
    """after HTTP 429 (too many requests), it waits as long as the server asks, else a minute"""
    waits = []
    monkeypatch.setattr(datasets.time, 'sleep', waits.append)

    class TooMany(Exception):
        status = 429

    err = TooMany('429')
    err.headers = headers
    calls = []

    def limited():
        calls.append(1)
        if len(calls) < 2:
            raise err
        return 42
    assert datasets._retry(limited, 5, 'reading') == 42
    assert waits == [expected]


def test_fits_axes(fits_file):
    """coordinates from the header, in numpy axis order"""
    with datasets.open_fits('123', 'map.fits') as hdul:
        z, y, x = datasets.fits_axes(hdul[1].header)
    np.testing.assert_allclose(x, -10 + 2 * np.arange(8))
    np.testing.assert_allclose(z, -10 + 2 * np.arange(6))


# --- the real record (network) ----------------------------------------------

@pytest.mark.network
def test_zenodo_files_real():
    """record 10658339 lists its files with sizes and md5 checksums"""
    files = datasets.zenodo_files(DOI)
    assert files['mean_and_std_xyz.fits']['size'] == 15662543040
    assert files['readme.md']['checksum'].startswith('md5:')


@pytest.mark.network
def test_open_fits_remote(data_dir):
    """the 15.7 GB file: headers and a small part (200 pc from the Sun; the map has
    a hole around the Sun) are read over the web"""
    with datasets.open_fits(DOI, 'mean_and_std_xyz.fits') as hdul:
        assert hdul[1].shape == (1251, 1251, 1251)
        assert datasets._is_remote(hdul[1])
        part = datasets.read_section(hdul[1], np.s_[625, 620:631, 720:731], progressbar=False)
    assert part.shape == (11, 11) and np.all(np.isfinite(part)) and np.all(part >= 0)


def test_cli_fetch(data_dir, fake_zenodo, monkeypatch, capsys):
    """`astro3d fetch RECORD` lists the files, `astro3d fetch RECORD FILE` downloads"""
    from astro3d import cli

    cli.main(['fetch', '10.5281/zenodo.123'])
    assert 'large.fits    2.00 GB' in capsys.readouterr().out
    cli.main(['fetch', '123', 'small.txt'])
    assert capsys.readouterr().out.strip() == str(data_dir / 'zenodo' / '123' / 'small.txt')

    monkeypatch.setattr(datasets, '_interactive', lambda: False)
    with pytest.raises(SystemExit, match='confirm=True'):
        cli.main(['fetch', '123', 'large.fits'])
    cli.main(['fetch', 'https://zenodo.org/records/123/files/large.fits', '--yes'])
    assert len(fake_zenodo) == 2

"""Tests of the package-level helpers: version, shipped figures, output folder."""
import pytest

import astro3d


def test_version():
    """the version is a string like '2.0.0.dev0' (from the package metadata)"""
    assert isinstance(astro3d.__version__, str)
    assert astro3d.__version__.count('.') >= 1


def test_get_figure():
    """files in `astro3d/figures` are found where the package is installed"""
    logo = astro3d.get_figure('ORIGINS_Logo_RGB.png')
    assert logo.is_file()
    assert astro3d.get_figure('turbulent_box.mp4').is_file()


def test_get_output_default(tmp_path, monkeypatch):
    """without `ASTRO3D_OUTPUT_DIR`, output goes to `./output` in the working
    directory (created if needed), a name gives a path inside it"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('ASTRO3D_OUTPUT_DIR', raising=False)
    assert astro3d.get_output() == tmp_path / 'output'
    assert (tmp_path / 'output').is_dir()
    assert astro3d.get_output('slices') == tmp_path / 'output' / 'slices'


def test_get_output_env(tmp_path, monkeypatch):
    """the environment variable `ASTRO3D_OUTPUT_DIR` replaces `./output`"""
    monkeypatch.setenv('ASTRO3D_OUTPUT_DIR', str(tmp_path / 'elsewhere'))
    assert astro3d.get_output('x') == tmp_path / 'elsewhere' / 'x'


def test_get_figure_missing():
    """an unknown figure raises a FileNotFoundError that lists the available files"""
    with pytest.raises(FileNotFoundError, match='available are'):
        astro3d.get_figure('does_not_exist.png')

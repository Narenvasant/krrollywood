"""
Tests for :mod:`krrollywood.cache`: where the kept pictures and readings lie.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from krrollywood.cache import EnvironmentVariable, SceneCache
from krrollywood.frame import Resolution

# %% where the cache lies


def test_the_cache_lies_where_the_environment_says(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    A cache made without a root takes it from :attr:`EnvironmentVariable.CACHE_ROOT`.
    """
    monkeypatch.setenv(EnvironmentVariable.CACHE_ROOT, str(tmp_path))
    assert SceneCache(name="scene").root == tmp_path


def test_the_cache_lies_at_the_fallback_when_the_environment_is_silent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    Without :attr:`EnvironmentVariable.CACHE_ROOT`, the configured root is the fallback.
    """
    monkeypatch.delenv(EnvironmentVariable.CACHE_ROOT, raising=False)
    assert SceneCache.configured_root(fallback=tmp_path) == tmp_path


# %% what is kept


def test_a_kept_picture_reads_back_the_same(tmp_path: Path) -> None:
    """
    A picture survives the round trip through a PNG file byte for byte, its channels
    in their red, green and blue order.
    """
    cache = SceneCache(name="scene", root=tmp_path)
    picture = Resolution(width=8, height=4).blank(grey=90)
    cache.keep_picture(key="still", picture=picture)
    assert (cache.picture(key="still").pixels == picture.pixels).all()


def test_a_picture_never_kept_reads_back_as_none(tmp_path: Path) -> None:
    """
    Asking for a key nothing was kept under is not an error: the scene computes the
    picture instead.
    """
    assert SceneCache(name="scene", root=tmp_path).picture(key="never kept") is None

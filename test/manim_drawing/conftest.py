"""
The tests that draw with Manim: skipped where Manim is not installed, and kept from
writing into the checkout.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from typing_extensions import Iterator


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """
    :param collection_path: A path pytest is about to collect.
    :param config: The test run's configuration.
    :return: True, leaving the test out, where Manim, which needs cairo and pango on
        the machine, is not installed; else None, for pytest to decide.
    """
    if importlib.util.find_spec("manim") is None:
        return True
    return None


@pytest.fixture(autouse=True, scope="module")
def drawing_kept_out_of_the_checkout(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Path]:
    """
    Run each module from a directory of its own: Manim writes the pictures it makes of a
    piece of text beside wherever it is run from, as soon as the text is built.

    :return: The directory.
    """
    written_to = tmp_path_factory.mktemp("manim_media")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(written_to)
        yield written_to

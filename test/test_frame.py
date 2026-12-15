"""
Tests for :mod:`krrollywood.frame`: the size of a video's frames and the room its
scenes leave.
"""

from __future__ import annotations

import pytest

from krrollywood.frame import Resolution

FRAME_SIZE = Resolution(width=200, height=100)

# %% the size of a frame


def test_the_standard_resolution_is_720_rows_by_1280_columns() -> None:
    """
    The standard resolution is 720p, the size every scene is drawn at by default.
    """
    standard = Resolution.standard()
    assert (standard.height, standard.width) == (720, 1280)


def test_a_scene_may_draw_down_to_the_band_left_for_subtitles() -> None:
    """
    The stage ends where the subtitle band's share of the height begins.
    """
    resolution = Resolution(width=1600, height=900)
    assert resolution.stage_height == pytest.approx(
        resolution.height * (1 - resolution.subtitle_band_share)
    )


def test_a_blank_frame_is_one_grey_and_has_the_resolution_it_was_made_at() -> None:
    """
    A blank frame is filled with the grey asked for and keeps the resolution's size.
    """
    grey = 77
    blank = FRAME_SIZE.blank(grey=grey)
    assert blank.pixels.shape == FRAME_SIZE.shape
    assert (blank.pixels == grey).all()
    assert Resolution.from_image(image=blank) == FRAME_SIZE

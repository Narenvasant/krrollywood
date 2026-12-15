"""
Tests for :mod:`krrollywood.overlays`: the progress bar drawn over the whole video.
"""

from __future__ import annotations


from datetime import timedelta

import numpy as np
import pytest

from krrollywood.frame import Resolution
from krrollywood.overlays import ProgressBar
from krrollywood.theme import VideoTheme
from krrollywood.slides import SingleFrameSlide
from krrollywood.timeline import TimelineScene, TimelineStyle, VideoTimeline

FRAME_SIZE = Resolution(width=200, height=100)
RUNS_FOR = timedelta(seconds=4)


@pytest.mark.parametrize("played_seconds", [0.0, 1.0, 2.0, 4.0])
def test_the_progress_bar_fills_the_top_of_the_frame_as_far_as_the_video_has_played(
    played_seconds: float,
) -> None:
    """
    The bar's accent part is as long as the share of the video played, the rest of the
    bar is the panel colour, and the page below is untouched.
    """
    theme = VideoTheme.dark()
    bar = ProgressBar(theme=theme)
    drawn = bar.drawn_over(
        frame=theme.blank_page(resolution=FRAME_SIZE),
        moment=timedelta(seconds=played_seconds),
        runs_for=RUNS_FOR,
    ).pixels
    played = round(FRAME_SIZE.width * played_seconds / RUNS_FOR.total_seconds())
    assert (
        drawn[: bar.thickness, :played] == tuple(theme.accent.to_red_green_blue_bytes())
    ).all()
    assert (
        drawn[: bar.thickness, played:] == tuple(theme.panel.to_red_green_blue_bytes())
    ).all()
    assert (drawn[bar.thickness :] == tuple(theme.page.to_red_green_blue_bytes())).all()


def test_the_progress_bar_runs_on_across_the_scenes_of_a_timeline() -> None:
    """
    Drawn by a timeline, the bar measures the whole video, not the scene it is in.
    """
    theme = VideoTheme.dark()
    page = theme.blank_page(resolution=FRAME_SIZE)
    hold = timedelta(seconds=2)
    moment = timedelta(seconds=3)
    timeline = VideoTimeline(
        scenes=[
            TimelineScene(role_taker=SingleFrameSlide(picture=page, held_for=hold)),
            TimelineScene(role_taker=SingleFrameSlide(picture=page, held_for=hold)),
        ],
        style=TimelineStyle(
            frames_per_second=10,
            dissolve=timedelta(0),
            overlays=[ProgressBar(theme=theme)],
        ),
    )
    top_row = timeline.frame_at(moment=moment).pixels[0]
    accent_columns = np.flatnonzero(
        (top_row == tuple(theme.accent.to_red_green_blue_bytes())).all(axis=1)
    )
    assert len(accent_columns) == round(FRAME_SIZE.width * moment / timeline.duration)

"""
Tests for :mod:`krrollywood.manim_drawing` and :mod:`krrollywood.manim_paintings`: a theme read as
Manim colours, the drawing builders, and a small animated scene rendered at low quality.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from manim import FadeIn

from krrollywood.animation import AnimatedScene
from krrollywood.cache import SceneCache
from krrollywood.manim_drawing import (
    ManimAnimationStep,
    ManimBarChart,
    ManimBoxNode,
    ManimChip,
    ManimCrossMark,
    ManimHeadline,
    ManimHorizontalBarChart,
    ManimRenderer,
    ManimRenderQuality,
    ManimScenePoint,
    ManimTickMark,
)
from krrollywood.exceptions import BeatMiscount
from krrollywood.frame import Resolution
from krrollywood.narration import NarratedLine
from krrollywood.manim_paintings import NumberedCard, ManimNumberedCards, ManimTitleCard
from krrollywood.theme import VideoTheme

from ..voices import EvenlyPacedTextToSpeech

SMALL = Resolution(width=320, height=180)
"""
A frame small enough that a test renders in seconds.
"""

VOICE = EvenlyPacedTextToSpeech(time_per_word=timedelta(seconds=0.2))
"""
A voice short enough to keep a rendering quick.
"""

PAUSE = timedelta(seconds=0.2)
"""
The silence between two lines of a scene.
"""


@pytest.fixture
def theme() -> VideoTheme:
    """
    The dark theme.
    """
    return VideoTheme.dark()


# %% positions and colours as Manim takes them


def test_a_scene_point_is_placed_where_manim_places_it() -> None:
    """
    A point is placed at its across and up, at no depth.
    """
    point = ManimScenePoint(x=1.5, y=-2.0)

    assert point.to_manim_point().tolist() == [point.x, point.y, 0.0]


def test_a_headline_is_written_in_the_themes_text_colour(theme: VideoTheme) -> None:
    """
    Without a colour of its own, text takes the theme's text colour.
    """
    drawn = ManimHeadline(words="Coloured", theme=theme).built()

    assert drawn.get_color().to_hex().upper() == theme.text.to_hexadecimal()


# %% the drawing builders


def test_a_headline_is_drawn(theme: VideoTheme) -> None:
    """
    A headline is drawn as text that takes up room.
    """
    drawn = ManimHeadline(words="A heading", size=28, theme=theme).built()

    assert drawn.height > 0
    assert drawn.width > 0


def test_a_chip_wraps_its_label(theme: VideoTheme) -> None:
    """
    A chip's outline is larger than its label every way.
    """
    box, label = ManimChip(words="ready", color=theme.accent, theme=theme).built()

    assert box.width > label.width
    assert box.height > label.height


def test_a_box_node_given_a_width_takes_it(theme: VideoTheme) -> None:
    """
    A box node given a width is drawn that wide, whatever its label needs.
    """
    node = ManimBoxNode(words="step", color=theme.accent, theme=theme, width=4.0)

    assert node.built()[0].width == pytest.approx(node.width)


def test_a_tick_and_a_cross_are_drawn(theme: VideoTheme) -> None:
    """
    A tick and a cross are drawn as marks that take up room.
    """
    tick = ManimTickMark(color=theme.accent, size=0.4).built()
    cross = ManimCrossMark(color=theme.accent, size=0.4).built()

    assert tick.width > 0
    assert cross.width > 0


def test_a_step_carries_what_it_draws(theme: VideoTheme) -> None:
    """
    A step keeps what Manim plays for it.
    """
    shown = FadeIn(ManimHeadline(words="Step", theme=theme).built())

    assert ManimAnimationStep(drawn=(shown,)).drawn == (shown,)


# %% charts draw once, so a caller grows the bars it shows


def test_a_bar_chart_shows_the_bars_it_drew(theme: VideoTheme) -> None:
    """
    The chart as one piece holds the very bars it drew, one per value.
    """
    chart = ManimBarChart(
        values=(0.4, 0.8),
        labels=("first", "second"),
        colors=(theme.accent, theme.muted),
        origin=ManimScenePoint(x=0.0, y=0.0),
        theme=theme,
    )

    drawn = chart.drawn()

    assert len(drawn.bars) == len(chart.values)
    assert drawn.bars in drawn.whole.submobjects


def test_a_horizontal_bar_chart_places_its_names_left_of_its_own_bars(
    theme: VideoTheme,
) -> None:
    """
    Each name ends where its bar begins, or before.
    """
    drawn = ManimHorizontalBarChart(
        values=(1.0, 2.0),
        labels=("first", "second"),
        colors=(theme.accent, theme.muted),
        origin=ManimScenePoint(x=0.0, y=0.0),
        scale=1.0,
        theme=theme,
    ).drawn()

    for bar, name in zip(drawn.bars, drawn.names):
        assert name.get_right()[0] <= bar.get_left()[0] + 1e-6


# %% a scene rendered at low quality


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> AnimatedScene:
    """
    A two beat title card rendered once, small and at a low rate.
    """
    scene = AnimatedScene(
        renderer=ManimRenderer(
            painting=ManimTitleCard(
                heading="A rendered title", standfirst="drawn by a test"
            ),
            theme=VideoTheme.dark(),
            cache=SceneCache(
                name="test_title_card", root=tmp_path_factory.mktemp("animation")
            ),
            quality=ManimRenderQuality.LOW,
        ),
        lines=(
            NarratedLine(written="First beat."),
            NarratedLine(written="Second beat."),
        ),
        voice=VOICE,
        pause=PAUSE,
        resolution=SMALL,
        frames_per_second=10,
    )
    scene.frames
    return scene


def test_a_rendered_scene_lasts_at_least_as_long_as_its_beats(
    rendered: AnimatedScene,
) -> None:
    """
    Manim draws every step and wait in whole frames, rounding each up, so a rendering
    runs a little over its beats. It must never run under them, or the narration would
    be cut off.
    """
    assert rendered.duration >= rendered.schedule.duration


def test_a_rendered_scene_draws_frames_of_the_size_it_was_given(
    rendered: AnimatedScene,
) -> None:
    """
    Every frame is drawn at the scene's resolution.
    """
    frame = rendered.frame_at(moment=timedelta(0))

    assert Resolution.from_image(image=frame) == SMALL


def test_a_rendered_scene_changes_over_time(rendered: AnimatedScene) -> None:
    """
    The title is written on after the first frame, so a later frame differs.
    """
    first = rendered.frame_at(moment=timedelta(0))
    later = rendered.frame_at(moment=rendered.duration * 0.75)

    assert not np.array_equal(first.pixels, later.pixels)


def test_a_rendered_scene_is_read_back_from_the_cache(
    rendered: AnimatedScene,
) -> None:
    """
    A second drawing of the same beats reads back the frames the first one kept.
    """
    again = rendered.renderer.drawn_frames(
        schedule=rendered.schedule,
        resolution=rendered.resolution,
        frames_per_second=rendered.frames_per_second,
    )

    assert len(again) == len(rendered.frames)
    assert all(
        np.array_equal(kept.pixels, drawn.pixels)
        for kept, drawn in zip(again, rendered.frames)
    )


# %% a scene that plays the wrong number of beats


def test_a_painting_that_plays_more_beats_than_there_are_lines_is_refused(
    theme: VideoTheme,
) -> None:
    """
    Three cards revealed one per beat over one line is refused.
    """
    scene = AnimatedScene(
        renderer=ManimRenderer(
            painting=ManimNumberedCards(
                heading="Three cards",
                cards=tuple(
                    NumberedCard(number=f"0{index}", words=words)
                    for index, words in enumerate(("One", "Two", "Three"), start=1)
                ),
            ),
            theme=theme,
            quality=ManimRenderQuality.LOW,
        ),
        lines=(NarratedLine(written="Only one line."),),
        voice=VOICE,
        pause=PAUSE,
        resolution=SMALL,
        frames_per_second=10,
    )

    with pytest.raises(BeatMiscount):
        scene.frames

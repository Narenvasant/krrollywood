"""
Tests for :mod:`krrollywood.drawing` and :mod:`krrollywood.paintings`: a theme read as
Manim colours, the drawing builders, and a small animated scene rendered at low quality.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from manim import FadeIn

from krrollywood.animation import AnimatedScene, AnimationStep
from krrollywood.cache import SceneCache
from krrollywood.drawing import (
    AnimationPalette,
    BarChart,
    BoxNode,
    Chip,
    CrossMark,
    Headline,
    HorizontalBarChart,
    ManimRenderer,
    RenderQuality,
    TickMark,
)
from krrollywood.exceptions import BeatMiscount
from krrollywood.frame import Resolution
from krrollywood.narration import NarratedLine
from krrollywood.paintings import NumberedCard, NumberedCards, TitleCard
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
def palette() -> AnimationPalette:
    """
    The dark theme read as Manim colours.
    """
    return AnimationPalette.from_theme(theme=VideoTheme.dark())


# %% a theme read as Manim colours


def test_a_palette_carries_the_colours_of_its_theme(
    palette: AnimationPalette,
) -> None:
    """
    Every colour of the palette is its theme's, written as Manim takes it.
    """
    theme = VideoTheme.dark()

    assert palette.page == theme.page.to_hexadecimal()
    assert palette.text == theme.text.to_hexadecimal()
    assert palette.accent == theme.accent.to_hexadecimal()
    assert palette.typeface == theme.typeface.regular


def test_a_palette_of_another_theme_differs_from_the_dark_one(
    palette: AnimationPalette,
) -> None:
    """
    The neutral theme's page is not the dark theme's.
    """
    neutral = AnimationPalette.from_theme(theme=VideoTheme.neutral())

    assert neutral.page != palette.page


# %% the drawing builders


def test_a_headline_is_drawn(palette: AnimationPalette) -> None:
    """
    A headline is drawn as text that takes up room.
    """
    drawn = Headline(words="A heading", size=28, palette=palette).built()

    assert drawn.height > 0
    assert drawn.width > 0


def test_a_chip_wraps_its_label(palette: AnimationPalette) -> None:
    """
    A chip's outline is larger than its label every way.
    """
    box, label = Chip(words="ready", color=palette.accent, palette=palette).built()

    assert box.width > label.width
    assert box.height > label.height


def test_a_box_node_given_a_width_takes_it(palette: AnimationPalette) -> None:
    """
    A box node given a width is drawn that wide, whatever its label needs.
    """
    node = BoxNode(words="step", color=palette.accent, palette=palette, width=4.0)

    assert node.built()[0].width == pytest.approx(node.width)


def test_a_tick_and_a_cross_are_drawn(palette: AnimationPalette) -> None:
    """
    A tick and a cross are drawn as marks that take up room.
    """
    tick = TickMark(color=palette.accent, size=0.4).built()
    cross = CrossMark(color=palette.accent, size=0.4).built()

    assert tick.width > 0
    assert cross.width > 0


def test_a_step_carries_what_it_draws(palette: AnimationPalette) -> None:
    """
    A step keeps what Manim plays for it.
    """
    shown = FadeIn(Headline(words="Step", palette=palette).built())

    assert AnimationStep(drawn=(shown,)).drawn == (shown,)


# %% charts draw once, so a caller grows the bars it shows


def test_a_bar_chart_shows_the_bars_it_drew(palette: AnimationPalette) -> None:
    """
    The chart as one piece holds the very bars it drew, one per value.
    """
    chart = BarChart(
        values=(0.4, 0.8),
        labels=("first", "second"),
        colors=(palette.accent, palette.muted),
        origin=(0.0, 0.0),
        palette=palette,
    )

    drawn = chart.drawn()

    assert len(drawn.bars) == len(chart.values)
    assert drawn.bars in drawn.whole.submobjects


def test_a_horizontal_bar_chart_places_its_names_left_of_its_own_bars(
    palette: AnimationPalette,
) -> None:
    """
    Each name ends where its bar begins, or before.
    """
    drawn = HorizontalBarChart(
        values=(1.0, 2.0),
        labels=("first", "second"),
        colors=(palette.accent, palette.muted),
        origin=(0.0, 0.0),
        scale=1.0,
        palette=palette,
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
            painting=TitleCard(
                heading="A rendered title", standfirst="drawn by a test"
            ),
            palette=AnimationPalette.from_theme(theme=VideoTheme.dark()),
            cache=SceneCache(
                name="test_title_card", root=tmp_path_factory.mktemp("animation")
            ),
            quality=RenderQuality.LOW,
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
    palette: AnimationPalette,
) -> None:
    """
    Three cards revealed one per beat over one line is refused.
    """
    scene = AnimatedScene(
        renderer=ManimRenderer(
            painting=NumberedCards(
                heading="Three cards",
                cards=tuple(
                    NumberedCard(number=f"0{index}", words=words)
                    for index, words in enumerate(("One", "Two", "Three"), start=1)
                ),
            ),
            palette=palette,
            quality=RenderQuality.LOW,
        ),
        lines=(NarratedLine(written="Only one line."),),
        voice=VOICE,
        pause=PAUSE,
        resolution=SMALL,
        frames_per_second=10,
    )

    with pytest.raises(BeatMiscount):
        scene.frames

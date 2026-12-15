"""
Tests for :mod:`krrollywood.theme`: the colours and fonts scenes draw in.
"""

from __future__ import annotations


from krrood_spatial_math.spatial_types import Point2

from krrollywood.frame import Frame, Resolution, red_green_blue_bytes
from krrollywood.lettering import FontFace
from krrollywood.theme import VideoTheme

FRAME_SIZE = Resolution(width=200, height=100)
TEXT_SIZE = 24


def test_a_theme_fills_a_page_with_its_page_colour() -> None:
    theme = VideoTheme.dark()
    page = theme.page_of(resolution=FRAME_SIZE)
    assert page.resolution == FRAME_SIZE
    assert (page.pixels == red_green_blue_bytes(theme.page)).all()


def test_text_set_in_a_theme_is_written_in_its_text_colour_and_typeface() -> None:
    theme = VideoTheme.dark()
    lettering = theme.typesetting(size=TEXT_SIZE, face=FontFace.BOLD)
    assert lettering.typeface == theme.typeface
    written = lettering.written(
        frame=theme.page_of(resolution=FRAME_SIZE), text="VideoTheme", at=Point2(10, 50)
    )
    inks = {tuple(pixel) for pixel in written.pixels.reshape(-1, 3)}
    assert red_green_blue_bytes(theme.text) in inks


def test_the_neutral_theme_is_dark_on_light_and_the_dark_theme_light_on_dark() -> None:
    neutral, dark = VideoTheme.neutral(), VideoTheme.dark()
    assert sum(neutral.page.to_rgb()) > sum(neutral.text.to_rgb())
    assert sum(dark.page.to_rgb()) < sum(dark.text.to_rgb())


def test_footage_colours_do_not_depend_on_the_theme() -> None:
    neutral, dark = VideoTheme.neutral(), VideoTheme.dark()
    assert neutral.footage_text == dark.footage_text
    assert neutral.footage_badge == dark.footage_badge

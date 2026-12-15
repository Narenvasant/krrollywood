"""
Tests for :mod:`krrollywood.theme`: the colours and fonts scenes draw in.
"""

from __future__ import annotations


from krrood_image.coordinates import ImagePoint

from krrollywood.frame import Resolution
from krrollywood.lettering import FontFace
from krrollywood.theme import VideoTheme

FRAME_SIZE = Resolution(width=200, height=100)
TEXT_SIZE = 24


def test_a_theme_fills_a_page_with_its_page_colour() -> None:
    """
    A blank page has the resolution asked for and is the theme's page colour all over.
    """
    theme = VideoTheme.dark()
    page = theme.blank_page(resolution=FRAME_SIZE)
    assert Resolution.from_image(image=page) == FRAME_SIZE
    assert (page.pixels == tuple(theme.page.to_red_green_blue_bytes())).all()


def test_text_set_in_a_theme_is_written_in_its_text_colour_and_typeface() -> None:
    """
    Typesetting from a theme uses its typeface and writes in its text colour.
    """
    theme = VideoTheme.dark()
    lettering = theme.typesetting(size=TEXT_SIZE, face=FontFace.BOLD)
    assert lettering.typeface == theme.typeface
    written = lettering.written(
        frame=theme.blank_page(resolution=FRAME_SIZE),
        text="VideoTheme",
        at=ImagePoint(x=10, y=50),
    )
    inks = {tuple(pixel) for pixel in written.pixels.reshape(-1, 3)}
    assert tuple(theme.text.to_red_green_blue_bytes()) in inks


def test_the_neutral_theme_is_dark_on_light_and_the_dark_theme_light_on_dark() -> None:
    """
    The neutral theme writes dark text on a light page; the dark theme the reverse.
    """
    neutral, dark = VideoTheme.neutral(), VideoTheme.dark()
    assert sum(neutral.page.to_red_green_blue()) > sum(neutral.text.to_red_green_blue())
    assert sum(dark.page.to_red_green_blue()) < sum(dark.text.to_red_green_blue())


def test_footage_colours_do_not_depend_on_the_theme() -> None:
    """
    Badges and captions over footage look alike in every theme.
    """
    neutral, dark = VideoTheme.neutral(), VideoTheme.dark()
    assert neutral.footage_text == dark.footage_text
    assert neutral.footage_badge == dark.footage_badge

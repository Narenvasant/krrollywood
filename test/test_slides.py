"""
Tests for :mod:`krrollywood.slides`: a table of data and a text card, drawn in greyscale
on white and held as long as they are told.
"""

from __future__ import annotations


from datetime import timedelta

import numpy as np
from numpy.typing import NDArray


from krrood_image.image import ColorImage
from krrollywood.slides import TabularDataRow, TabularDataSlide, HeldSlide, TextCard
from krrollywood.theme import VideoTheme

ROWS = (
    TabularDataRow(row_name="Trials that succeeded", value="4 of 4"),
    TabularDataRow(row_name="Questions answered", value="213 of 213"),
)
MOMENT = timedelta(seconds=1)
TABLE_HOLD = timedelta(seconds=4)
CARD_HOLD = timedelta(seconds=5)
EDGE_WIDTH = 120
CARD_TOP_BLANK_ROWS = 200
THEME_TOP_BLANK_ROWS = 120
GREY_TOLERANCE = 16
WHITE = 255
DARK = 128


def coloured_pixels(frame: ColorImage) -> NDArray[np.uint8]:
    """
    :return: The pixels of a frame whose channels differ: any that are not grey.
    """
    pixels = frame.pixels
    return pixels[(pixels.max(axis=2) - pixels.min(axis=2)) > GREY_TOLERANCE]


def test_the_table_is_drawn_centred_on_white_with_hairlines_only() -> None:
    """
    A table slide is held for its time and drawn in greys only, with white margins at
    both sides.
    """
    table = TabularDataSlide(title="On the real robot", rows=ROWS, held_for=TABLE_HOLD)
    assert isinstance(table, HeldSlide) and table.duration == TABLE_HOLD
    pixels = table.frame_at(moment=MOMENT).pixels
    assert pixels.shape == table.resolution.shape
    assert coloured_pixels(ColorImage(pixels=pixels)).size == 0
    assert (pixels[:, :EDGE_WIDTH] == WHITE).all()
    assert (pixels[:, -EDGE_WIDTH:] == WHITE).all()
    assert pixels.min() < DARK


def test_a_text_card_writes_its_heading_and_line_above_the_subtitle_band() -> None:
    """
    A text card writes on the stage and leaves the top and the subtitle band blank.
    """
    card = TextCard(
        heading="The code", line="https://example.org/code", held_for=CARD_HOLD
    )
    assert isinstance(card, HeldSlide) and card.duration == CARD_HOLD
    pixels = card.frame_at(moment=MOMENT).pixels
    assert pixels.min() < DARK
    assert (pixels[int(card.resolution.stage_height) :] == WHITE).all()
    assert (pixels[:CARD_TOP_BLANK_ROWS] == WHITE).all()


def test_a_text_card_writes_both_its_texts() -> None:
    """
    The line under the heading changes the card; it is not dropped.
    """
    both = TextCard(heading="The code", line="a line").frame_at(moment=timedelta(0))
    heading_alone = TextCard(heading="The code", line="").frame_at(moment=timedelta(0))
    assert not np.array_equal(both.pixels, heading_alone.pixels)


def test_slides_are_drawn_on_the_page_of_their_theme_in_its_text_colour() -> None:
    """
    Every kind of slide takes its page and text colours from its theme.
    """
    theme = VideoTheme.dark()
    for slide in (
        TextCard(heading="The code", line="a line", theme=theme),
        TabularDataSlide(title="On the real robot", rows=ROWS, theme=theme),
    ):
        pixels = slide.frame_at(moment=timedelta(0)).pixels
        assert (
            pixels[:THEME_TOP_BLANK_ROWS] == tuple(theme.page.to_red_green_blue_bytes())
        ).all()
        inks = {tuple(pixel) for pixel in pixels.reshape(-1, 3)}
        assert tuple(theme.text.to_red_green_blue_bytes()) in inks

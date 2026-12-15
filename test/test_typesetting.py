"""
Tests for :mod:`krrollywood.typesetting`: text written where asked and broken to fit a
width.
"""

from __future__ import annotations

import numpy as np
from krrood_image.coordinates import ImagePoint

from krrollywood.frame import Resolution
from krrollywood.typesetting import Anchor, TextSize, Typesetting

FRAME_SIZE = Resolution(width=200, height=100)
TEXT_SIZE = 20


def test_text_is_written_where_asked() -> None:
    """
    Text anchored at its left middle starts at the point and is centred on it
    vertically.
    """
    left, middle = 10, 50
    written = Typesetting(size=TEXT_SIZE).written(
        frame=FRAME_SIZE.blank(grey=255),
        text="ab",
        at=ImagePoint(x=left, y=middle),
        anchor=Anchor.LEFT_MIDDLE,
    )
    rows, columns = np.nonzero(written.pixels[:, :, 0] < 128)
    assert left <= columns.min() < left + 5
    assert middle - 10 <= rows.min() < middle <= rows.max() < middle + 12


def test_several_rows_centred_on_a_point_hang_half_their_height_each_side() -> None:
    """
    Rows of text centred on a point are centred as a block, not by their first row.
    """
    centre = ImagePoint(x=100, y=50)
    written = Typesetting(size=TEXT_SIZE).written(
        frame=FRAME_SIZE.blank(grey=255),
        text="a\nb",
        at=centre,
        anchor=Anchor.CENTRE_MIDDLE,
    )
    rows = np.nonzero(written.pixels[:, :, 0].min(axis=1) < 128)[0]
    assert abs((rows.min() + rows.max()) / 2 - float(centre.y)) < TEXT_SIZE / 2


def test_wrapping_breaks_at_spaces_to_fit_the_width() -> None:
    """
    Wrapping breaks between words so every row fits the width, and loses no word.
    """
    setting = Typesetting(size=TEXT_SIZE)
    text = "one two three four"
    narrow = setting.text_width(text=text) / 2
    wrapped = setting.wrapped(text=text, width=narrow)
    assert wrapped.count("\n") >= 1
    assert all(setting.text_width(text=line) <= narrow for line in wrapped.split("\n"))
    assert wrapped.replace("\n", " ") == text


def test_the_text_sizes_are_ordered_from_label_to_claim() -> None:
    """
    A label is set smaller than body text, and body text smaller than a claim.
    """
    assert TextSize.LABEL < TextSize.BODY < TextSize.CLAIM

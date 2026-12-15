"""
Tests for :mod:`krrollywood.code`: a line of Python cut into pieces, compared with an
earlier line, and written in colour.
"""

from __future__ import annotations


from krrood_image.coordinates import ImagePoint

from krrood_image.image import ColorImage
from krrollywood.code import CodeLine, CodeTypesetting, LineSpan, Token
from krrollywood.frame import Resolution
from krrollywood.lettering import FontFace
from krrollywood.theme import VideoTheme
from krrollywood.typesetting import Typesetting

FRAME_SIZE = Resolution(width=600, height=100)
CODE_SIZE = 24
QUERY = 'an(entity(trial.episode).where(contains(name, "cube"), 3))'


def ink_colors(frame: ColorImage) -> set:
    """
    :return: The colours a frame holds, as bytes.
    """
    return {tuple(pixel) for pixel in frame.pixels.reshape(-1, 3)}


def test_a_line_of_code_comes_apart_into_calls_classes_names_strings_and_numbers() -> (
    None
):
    pieces = CodeLine(text=QUERY).pieces
    kinds = {piece.text: piece.token for piece in pieces}
    assert kinds["an"] is Token.CALL and kinds["where"] is Token.CALL
    assert kinds["trial"] is Token.NAME and kinds["episode"] is Token.NAME
    assert kinds['"cube"'] is Token.STRING and kinds["3"] is Token.NUMBER
    assert kinds["("] is Token.PUNCTUATION
    assert CodeLine(text="a(MotionEvent)").pieces[2].token is Token.CLASS
    assert "".join(piece.text for piece in pieces) == QUERY


def test_keywords_and_comments_are_pieces_of_their_own() -> None:
    kinds = {
        piece.text: piece.token
        for piece in CodeLine(text="for event in events:  # every event").pieces
    }
    assert kinds["for"] is Token.KEYWORD and kinds["in"] is Token.KEYWORD
    assert kinds["# every event"] is Token.COMMENT


def test_a_formatted_string_is_coloured_as_a_string_around_its_names() -> None:
    kinds = {piece.text: piece.token for piece in CodeLine(text='f"{name}!"').pieces}
    assert kinds['f"{'] is Token.STRING and kinds['}!"'] is Token.STRING
    assert kinds["name"] is Token.NAME


def test_the_changed_spans_of_a_line_are_the_pieces_that_differ_from_the_earlier_line() -> (
    None
):
    before = CodeLine(text="    contains(tick.events, motion := a(MotionEvent)()),")
    after = CodeLine(text="    contains(tick.events, pickup := a(PickUpEvent)()),")
    spans = after.changed_spans(earlier=before)
    assert [after.text[span.first : span.after_last] for span in spans] == [
        "pickup",
        "PickUpEvent",
    ]
    assert after.changed_spans(earlier=after) == []
    new_line = CodeLine(text="a(Tick)()")
    assert new_line.changed_spans(earlier=CodeLine(text="")) == [
        LineSpan(first=0, after_last=len(new_line.text))
    ]


def test_coloured_code_is_as_wide_as_the_same_line_in_one_colour_and_carries_its_colours() -> (
    None
):
    line = CodeLine(text='a(MotionEvent)("x")')
    code = CodeTypesetting(size=CODE_SIZE)
    assert code.text_width(text=line.text) == Typesetting(
        size=CODE_SIZE, face=FontFace.MONO
    ).text_width(text=line.text)
    blank = ColorImage.uniform(resolution=FRAME_SIZE, color=VideoTheme.neutral().page)
    inks = ink_colors(code.written(frame=blank, line=line, at=ImagePoint(x=10, y=30)))
    for token in (Token.CLASS, Token.STRING, Token.CALL):
        assert tuple(code.token_color(token=token).to_red_green_blue_bytes()) in inks


def test_a_marked_stretch_of_code_is_filled_behind_in_the_marker_and_nothing_else_is() -> (
    None
):
    line = CodeLine(text="pickup := a(PickUpEvent)()")
    code = CodeTypesetting(size=CODE_SIZE)
    marker = tuple(code.theme.marker.to_red_green_blue_bytes())
    blank = ColorImage.uniform(resolution=FRAME_SIZE, color=code.theme.page)
    start = ImagePoint(x=10, y=30)
    marked = code.written(
        frame=blank, line=line, at=start, marked=[LineSpan(first=10, after_last=24)]
    )
    plain = code.written(frame=blank, line=line, at=start)
    assert marker in ink_colors(marked)
    assert marker not in ink_colors(plain)
    before_the_mark = int(10 + code.text_width(text=line.text[:2]) + 1)
    assert tuple(marked.pixels[30, before_the_mark]) != marker


def test_code_is_coloured_in_the_colours_of_its_theme() -> None:
    dark = CodeTypesetting(size=CODE_SIZE, theme=VideoTheme.dark())
    neutral = CodeTypesetting(size=CODE_SIZE)
    line = CodeLine(text='Tick(name="pick")')
    written = dark.written(
        frame=dark.theme.blank_page(resolution=FRAME_SIZE),
        line=line,
        at=ImagePoint(x=10, y=30),
    )
    inks = ink_colors(written)
    assert tuple(dark.token_color(token=Token.CLASS).to_red_green_blue_bytes()) in inks
    assert tuple(dark.token_color(token=Token.STRING).to_red_green_blue_bytes()) in inks
    assert (
        tuple(neutral.token_color(token=Token.CLASS).to_red_green_blue_bytes())
        not in inks
    )

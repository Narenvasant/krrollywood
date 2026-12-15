"""
Tests for :mod:`krrollywood.lettering`: the fonts a typeface sets each face in.
"""

from __future__ import annotations

from krrollywood.lettering import FontFace, FontName, FontStyle, Typeface

FONT_SIZE = 20


def test_a_typeface_sets_each_face_in_its_own_font() -> None:
    """
    The regular, bold and mono faces each load the font and style the typeface names
    for them.
    """
    typeface = Typeface()
    assert typeface.font(face=FontFace.REGULAR, size=FONT_SIZE).getname() == (
        FontName.SANS,
        FontStyle.BOOK,
    )
    assert typeface.font(face=FontFace.BOLD, size=FONT_SIZE).getname() == (
        FontName.SANS,
        FontStyle.BOLD,
    )
    assert typeface.font(face=FontFace.MONO, size=FONT_SIZE).getname() == (
        FontName.SANS_MONO,
        FontStyle.BOOK,
    )


def test_a_face_is_set_at_the_size_asked_for() -> None:
    """
    The font is loaded at the letter height asked for.
    """
    size = 31
    assert Typeface().font(face=FontFace.REGULAR, size=size).size == size

"""
Tests for :mod:`krrollywood.subtitles`: a line cut into pieces that fit the room a player
gives them, and the SubRip text written from them.
"""

from __future__ import annotations

from datetime import timedelta

from krrollywood.subtitles import (
    EvenCuts,
    SubRipFile,
    SubtitleCue,
    SubtitleRoom,
    WordCuts,
)

PLAYER_ROOM = SubtitleRoom.player_rendered()
TWO_ROWS = SubtitleRoom(characters_per_row=PLAYER_ROOM.characters_per_row, rows=2)
LONG_SENTENCE = (
    "The working-memory backend evaluates the support condition again in "
    "simulation: a geometric check confirms that the cube rests on the lid."
)


def seconds(amount: float) -> timedelta:
    """
    :return: That many seconds.
    """
    return timedelta(seconds=amount)


def test_words_are_cut_into_parts_after_each_cut_word() -> None:
    """
    Cutting after the words at the given indices splits the words into one more part
    than there are cuts.
    """
    words = ["one", "two", "three", "four"]
    assert WordCuts(last_words=[0, 2]).parts(words=words) == [
        "one",
        "two three",
        "four",
    ]


def test_every_even_cut_cuts_a_line_into_the_parts_asked_for() -> None:
    """
    Every way of cutting a sentence evenly yields as many parts as asked.
    """
    words = LONG_SENTENCE.split()
    parts = 3
    for cuts in EvenCuts(words=words, parts=parts, room=TWO_ROWS):
        assert len(cuts.parts(words=words)) == parts


def test_the_rooms_of_a_player_and_of_the_picture_differ_in_rows_and_width() -> None:
    """
    Burned-in subtitles have more and wider rows than a player's own text.
    """
    burned_in = SubtitleRoom.burned_in()
    assert burned_in.rows > PLAYER_ROOM.rows
    assert burned_in.characters_per_row > PLAYER_ROOM.characters_per_row


def test_a_sentence_too_long_for_a_subtitle_is_cut_evenly_at_a_clause_end_where_one_lies_near() -> (
    None
):
    """
    A long sentence is cut into parts that fit the room, preferring the end of a
    clause near an even cut; a short one stays whole.
    """
    parts = TWO_ROWS.evenly(text=LONG_SENTENCE)
    assert " ".join(parts) == LONG_SENTENCE
    assert all(TWO_ROWS.holds(text=part) for part in parts)
    assert parts[0].endswith("simulation:")
    assert TWO_ROWS.evenly(text="short") == ["short"]


def test_short_sentences_are_joined_where_they_fit_together() -> None:
    """
    Short sentences share a subtitle where they fit together; a long one that follows
    is cut on its own.
    """
    joined = "It holds. It does."
    pieces = TWO_ROWS.pieces(written=f"{joined} {LONG_SENTENCE}")
    assert pieces[0] == joined
    assert pieces[1] == TWO_ROWS.evenly(text=LONG_SENTENCE)[0]


def test_a_cue_is_written_on_two_even_rows_when_it_needs_two() -> None:
    """
    A cue too long for one row is broken into two rows of about even length.
    """
    cue = SubtitleCue(
        start=seconds(0),
        end=seconds(1),
        text="The framework provides a common query interface over heterogeneous",
    )
    rows = cue.rows(room=PLAYER_ROOM)
    rows_allowed, balance = 2, 12
    assert len(rows) == rows_allowed
    assert abs(len(rows[0]) - len(rows[1])) < balance
    assert all(len(row) <= PLAYER_ROOM.characters_per_row for row in rows)


def test_a_cue_that_fits_one_row_is_written_on_one() -> None:
    """
    A short cue is not broken.
    """
    text = "short"
    assert SubtitleCue(start=seconds(0), end=seconds(1), text=text).rows(
        room=PLAYER_ROOM
    ) == [text]


def test_cues_are_written_as_subrip() -> None:
    """
    A SubRip file numbers its cues from one, each with its timestamps, text and a blank
    line after.
    """
    cues = [
        SubtitleCue(start=seconds(1), end=seconds(2.5), text="One."),
        SubtitleCue(start=seconds(61.25), end=seconds(63.25), text="Two."),
    ]
    assert SubRipFile(cues=cues, room=PLAYER_ROOM).text == (
        f"1\n{cues[0].timestamps}\nOne.\n\n2\n{cues[1].timestamps}\nTwo.\n\n"
    )


def test_a_cue_names_its_moments_as_hours_minutes_seconds_and_milliseconds() -> None:
    """
    SubRip timestamps are hours, minutes, seconds and milliseconds, the milliseconds
    after a comma.
    """
    cue = SubtitleCue(start=seconds(3661.5), end=seconds(3662.25), text="x")
    assert cue.timestamps == "01:01:01,500 --> 01:01:02,250"

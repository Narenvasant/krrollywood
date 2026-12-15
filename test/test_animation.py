"""
Tests for :mod:`krrollywood.animation`: the beats an animated scene plays its steps
against, how a wrong number of beats is refused, and the scene read back from the frames
its renderer drew.
"""

from __future__ import annotations

from datetime import timedelta
from itertools import accumulate

import pytest

from krrollywood.animation import (
    AnimatedScene,
    AnimationStep,
    BeatSchedule,
)
from krrollywood.exceptions import BeatMiscount
from krrollywood.frame import Resolution
from krrollywood.narration import NarratedLine, Storyboard

from .renderers import NumberedFramesRenderer
from .voices import EvenlyPacedTextToSpeech


@pytest.fixture
def voice() -> EvenlyPacedTextToSpeech:
    """
    A voice that says every word in the same time.
    """
    return EvenlyPacedTextToSpeech(time_per_word=timedelta(seconds=0.5))


@pytest.fixture
def pause() -> timedelta:
    """
    The silence a storyboard leaves between two lines of one scene.
    """
    return Storyboard(scenes=[]).pause


@pytest.fixture
def lines() -> tuple[NarratedLine, ...]:
    """
    Three lines of different lengths, so the beats of a schedule differ in length.
    """
    return (
        NarratedLine(written="One word"),
        NarratedLine(written="Two words said here"),
        NarratedLine(written="Three"),
    )


@pytest.fixture
def schedule(
    lines: tuple[NarratedLine, ...],
    voice: EvenlyPacedTextToSpeech,
    pause: timedelta,
) -> BeatSchedule:
    """
    The schedule an animation of those lines plays against.
    """
    return BeatSchedule.from_lines(lines=lines, voice=voice, pause=pause)


# %% the beats a schedule holds


def test_a_schedule_holds_one_beat_per_line(
    schedule: BeatSchedule, lines: tuple[NarratedLine, ...]
) -> None:
    """
    Every line gets a beat, in the order the lines are said.
    """
    assert [beat.line for beat in schedule.beats] == list(lines)


def test_a_beat_lasts_its_line_plus_the_pause(
    schedule: BeatSchedule,
    lines: tuple[NarratedLine, ...],
    voice: EvenlyPacedTextToSpeech,
    pause: timedelta,
) -> None:
    """
    A beat is as long as the voice takes over its line, and the pause after it.
    """
    for beat, line in zip(schedule.beats, lines):
        assert beat.duration == line.spoken_by(voice=voice).duration + pause


def test_a_beat_starts_where_its_line_starts(
    schedule: BeatSchedule,
    lines: tuple[NarratedLine, ...],
    voice: EvenlyPacedTextToSpeech,
    pause: timedelta,
) -> None:
    """
    The beats laid end to end start when the lines said one after the other start.
    """
    starts = [timedelta(0)] + list(
        accumulate(beat.duration for beat in schedule.beats[:-1])
    )

    assert starts == NarratedLine.start_times(lines=lines, voice=voice, pause=pause)


def test_a_schedule_lasts_as_long_as_its_beats_together(
    schedule: BeatSchedule,
) -> None:
    """
    The schedule's length is the sum of its beats'.
    """
    assert schedule.duration == sum(
        (beat.duration for beat in schedule.beats), timedelta(0)
    )


# %% steps are scaled down to fit a beat, never stretched


def test_steps_longer_than_their_beat_are_scaled_down_to_fit(
    schedule: BeatSchedule,
) -> None:
    """
    Steps asking for more than the beat has share what it has, in their proportion.
    """
    beat = schedule.beats[2]
    steps = (
        AnimationStep(length=timedelta(seconds=10)),
        AnimationStep(length=timedelta(seconds=10)),
    )

    lengths = beat.step_lengths(steps=steps)

    assert sum(lengths, timedelta(0)) <= beat.duration
    assert lengths[0] == lengths[1]


def test_steps_shorter_than_their_beat_keep_their_length(
    schedule: BeatSchedule,
) -> None:
    """
    Steps that fit run as long as they ask, and are not stretched to fill the beat.
    """
    beat = schedule.beats[1]
    steps = (
        AnimationStep(length=timedelta(seconds=0.2)),
        AnimationStep(length=timedelta(seconds=0.3)),
    )

    assert beat.step_lengths(steps=steps) == [step.length for step in steps]


def test_a_step_never_runs_shorter_than_the_shortest_a_beat_allows(
    schedule: BeatSchedule,
) -> None:
    """
    However many steps a beat holds, each still runs for the shortest step.
    """
    beat = schedule.beats[2]
    many = tuple(AnimationStep() for _ in range(100))

    assert min(beat.step_lengths(steps=many)) == beat.shortest_step


def test_the_rest_of_a_beat_is_waited_out(schedule: BeatSchedule) -> None:
    """
    What the steps leave of the beat is waited out, so the next beat starts with its
    line.
    """
    beat = schedule.beats[1]
    step = AnimationStep(length=timedelta(seconds=0.2))

    assert beat.time_left(steps=(step,)) == beat.duration - step.length


def test_a_beat_its_steps_fill_waits_out_only_its_headroom(
    schedule: BeatSchedule,
) -> None:
    """
    Steps scaled down to fit leave exactly the headroom free at the end of the beat.
    """
    beat = schedule.beats[0]
    steps = (AnimationStep(length=timedelta(seconds=100)),)

    assert beat.time_left(steps=steps) == pytest.approx(
        beat.headroom, abs=timedelta(microseconds=1)
    )


# %% playing a different number of beats than there are lines


@pytest.mark.parametrize("offset", [-1, 1])
def test_playing_another_number_of_beats_than_there_are_lines_is_refused(
    schedule: BeatSchedule, lines: tuple[NarratedLine, ...], offset: int
) -> None:
    """
    Playing fewer or more beats than there are lines is refused, naming both counts.
    """
    with pytest.raises(BeatMiscount) as refused:
        schedule.check_played(played_beats=len(lines) + offset)

    assert refused.value.played_beats == len(lines) + offset
    assert refused.value.line_count == len(lines)


def test_playing_one_beat_per_line_is_accepted(
    schedule: BeatSchedule, lines: tuple[NarratedLine, ...]
) -> None:
    """
    Playing exactly one beat per line raises nothing.
    """
    schedule.check_played(played_beats=len(lines))


# %% the scene read back from its frames


@pytest.fixture
def scene(
    lines: tuple[NarratedLine, ...],
    voice: EvenlyPacedTextToSpeech,
    pause: timedelta,
) -> AnimatedScene:
    """
    The lines' scene, drawn small at ten frames a second by the numbering renderer.
    """
    return AnimatedScene(
        renderer=NumberedFramesRenderer(),
        lines=lines,
        voice=voice,
        pause=pause,
        resolution=Resolution(width=16, height=9),
        frames_per_second=10,
    )


def test_a_scene_lasts_as_long_as_the_frames_drawn_for_its_beats(
    scene: AnimatedScene,
) -> None:
    """
    The scene plays as long as its frames take at its rate: here, its beats.
    """
    assert scene.duration == scene.schedule.duration


def test_a_scene_shows_the_frame_drawn_for_a_moment(scene: AnimatedScene) -> None:
    """
    A moment is shown as the frame drawn for it, and the last moment as the last frame.
    """
    assert scene.frame_at(moment=timedelta(seconds=0.75)) is scene.frames[7]
    assert scene.frame_at(moment=scene.duration) is scene.frames[-1]


def test_a_scene_is_drawn_once_however_often_it_is_read(
    scene: AnimatedScene,
) -> None:
    """
    The frames are drawn on the first reading and kept for every reading after.
    """
    scene.frame_at(moment=timedelta(0))
    scene.frame_at(moment=scene.duration / 2)

    assert scene.renderer.drawings == 1

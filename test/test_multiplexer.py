"""
Tests for :mod:`krrollywood.multiplexer`: the tracks a video, its narration and its
subtitles are joined into.
"""

from __future__ import annotations

import subprocess
from datetime import timedelta
from pathlib import Path

import pytest

from krrollywood.encoding import FfmpegEncoderProgram, VideoFile
from krrollywood.language import Language
from krrollywood.multiplexer import (
    MediaMultiplexer,
    NarrationTrack,
    PictureTrack,
    SubtitleTrack,
    Track,
)
from krrood.units import BitRate, DataSize

TRACK_FILE = Path("track")
INPUT_INDEX = 2
NARRATION_BIT_RATE = BitRate(amount_per_second=DataSize(magnitude=48_000))

# %% the tracks


@pytest.mark.parametrize(
    "track, stream_kind",
    [
        (PictureTrack(path=TRACK_FILE), "v"),
        (NarrationTrack(path=TRACK_FILE, bit_rate=NARRATION_BIT_RATE), "a"),
        (SubtitleTrack(path=TRACK_FILE), "s"),
    ],
)
def test_a_track_takes_its_stream_from_its_own_input(
    track: Track, stream_kind: str
) -> None:
    """
    Each kind of track maps the first stream of its kind from the input it was read
    from.
    """
    options = track.options(input_index=INPUT_INDEX)
    assert options[:2] == ["-map", f"{INPUT_INDEX}:{stream_kind}:0"]


def test_the_narration_is_encoded_at_its_bit_rate() -> None:
    """
    The narration track asks the encoder for the bit rate it was given.
    """
    options = NarrationTrack(path=TRACK_FILE, bit_rate=NARRATION_BIT_RATE).options(
        input_index=INPUT_INDEX
    )
    assert options[options.index("-b:a") + 1] == str(
        NARRATION_BIT_RATE.amount_per_second.magnitude
    )


def test_a_track_is_labelled_with_its_language() -> None:
    """
    A track is tagged with its language's ISO 639-2 code, the form mp4 players read.
    """
    options = SubtitleTrack(
        path=TRACK_FILE, language=Language.AMERICAN_ENGLISH
    ).options(input_index=INPUT_INDEX)
    assert f"language={Language.AMERICAN_ENGLISH.three_letter_code}" in options


def test_the_sound_takes_the_narration_over_the_video_and_the_subtitle_allowance() -> (
    None
):
    """
    The sound's share of a size budget is the narration's bit rate over the video's
    length plus the room kept for subtitles.
    """
    multiplexer = MediaMultiplexer(
        ffmpeg=FfmpegEncoderProgram(path=Path("ffmpeg")),
        audio_bit_rate=BitRate(amount_per_second=DataSize(magnitude=8_000)),
        subtitle_allowance=DataSize(magnitude=100),
    )
    assert multiplexer.size_of_sound(duration=timedelta(seconds=10)) == DataSize(
        magnitude=80_100
    )


# %% the tracks joined


def test_the_subtitles_are_joined_only_when_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    A subtitle file becomes a track when it is given, and no subtitle track is asked
    for otherwise.
    """
    commands = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, check: commands.append(command)
    )
    multiplexer = MediaMultiplexer(ffmpeg=FfmpegEncoderProgram(path=Path("ffmpeg")))
    video, soundtrack, subtitles = (
        tmp_path / "video.mp4",
        tmp_path / "narration.wav",
        tmp_path / "subtitles.srt",
    )
    multiplexer.joined(
        video=VideoFile(path=video), soundtrack=soundtrack, path=tmp_path / "joined.mp4"
    )
    multiplexer.joined(
        video=VideoFile(path=video),
        soundtrack=soundtrack,
        path=tmp_path / "joined.mp4",
        subtitles=subtitles,
    )
    without, with_subtitles = commands
    assert str(subtitles) not in without
    assert str(subtitles) in with_subtitles


def test_the_tracks_are_joined_by_the_multiplexer_program(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    Joining runs the encoder program once, with the video and the soundtrack as its
    inputs and the joined file as its output.
    """
    commands = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, check: commands.append(command)
    )
    multiplexer = MediaMultiplexer(ffmpeg=FfmpegEncoderProgram(path=Path("ffmpeg")))
    multiplexer.joined(
        video=VideoFile(path=tmp_path / "video.mp4"),
        soundtrack=tmp_path / "narration.wav",
        path=tmp_path / "joined.mp4",
    )
    (command,) = commands
    assert command[0] == str(multiplexer.ffmpeg.path)

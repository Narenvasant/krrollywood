"""
Tests for :mod:`krrollywood.encoding`: frames written out as an H.264 video that fits a
size budget, and the file that came out read back.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from krrood_image.image import ColorImage
from krrollywood.encoding import FfmpegEncoderProgram, H264Encoder, VideoFile
from krrollywood.exceptions import NothingToRead
from krrollywood.frame import Resolution
from krrollywood.slides import SingleFrameSlide
from krrollywood.timeline import TimelineScene, TimelineStyle, VideoTimeline
from krrood.units import DataSize

FRAME_SIZE = Resolution(width=320, height=480)
FRAMES_PER_SECOND = 20
VIDEO_LENGTH = timedelta(seconds=2)
SIZE_BUDGET = DataSize.from_bytes(count=1_000_000)
BACKGROUND_GREY = 30
SQUARE_COLOUR = (250, 120, 30)
SQUARE_ROWS = slice(100, 200)
SQUARE_WIDTH = 40
SQUARE_SPEED = 4
COLOUR_TOLERANCE = 40


def moving_frames(count: int) -> list[ColorImage]:
    """
    :return: Frames a moving square crosses, so there is something to encode.
    """
    frames = []
    for index in range(count):
        pixels = FRAME_SIZE.blank(grey=BACKGROUND_GREY).pixels.copy()
        left = index * SQUARE_SPEED % FRAME_SIZE.width
        pixels[SQUARE_ROWS, left : left + SQUARE_WIDTH] = SQUARE_COLOUR
        frames.append(ColorImage(pixels=pixels))
    return frames


@pytest.fixture(scope="module")
def encoded(tmp_path_factory: pytest.TempPathFactory) -> VideoFile:
    """
    Two seconds of a moving square, encoded once.
    """
    frames = moving_frames(round(VIDEO_LENGTH.total_seconds() * FRAMES_PER_SECOND))
    timeline = VideoTimeline(
        scenes=[
            TimelineScene(
                role_taker=SingleFrameSlide(
                    picture=frame, held_for=timedelta(seconds=1 / FRAMES_PER_SECOND)
                )
            )
            for frame in frames
        ],
        style=TimelineStyle(frames_per_second=FRAMES_PER_SECOND, dissolve=timedelta(0)),
    )
    path = tmp_path_factory.mktemp("encoded") / "square.mp4"
    return H264Encoder().encode(timeline=timeline, path=path, size_budget=SIZE_BUDGET)


# %% what comes out


def test_the_encoded_file_has_the_timeline_size_rate_and_length(
    encoded: VideoFile,
) -> None:
    """
    The file read back has the frame size, frame rate and length the timeline was
    encoded with.
    """
    assert encoded.resolution == FRAME_SIZE
    assert encoded.frames_per_second == pytest.approx(FRAMES_PER_SECOND)
    assert encoded.duration.total_seconds() == pytest.approx(
        VIDEO_LENGTH.total_seconds(), abs=0.1
    )


def test_the_encoded_file_stays_inside_its_size_budget(encoded: VideoFile) -> None:
    """
    Two-pass encoding keeps the file within the size it was given, and not empty.
    """
    assert DataSize(magnitude=0) < encoded.size <= SIZE_BUDGET


def test_the_frames_read_back_resemble_the_ones_written(encoded: VideoFile) -> None:
    """
    A frame decoded from the file shows what was drawn there, within the loss the
    encoding allows.
    """
    first = encoded.frame_at(moment=timedelta(0))
    assert first.pixels.shape == FRAME_SIZE.shape
    # the orange square stands at the left edge in the first frame
    square = first.pixels[SQUARE_ROWS.start + 50, SQUARE_WIDTH // 2]
    assert square.astype(int).tolist() == pytest.approx(
        list(SQUARE_COLOUR), abs=COLOUR_TOLERANCE
    )


def test_a_moment_past_the_end_of_the_file_shows_its_last_frame(
    encoded: VideoFile,
) -> None:
    """
    Reading past the end holds the last frame rather than failing.
    """
    last = timedelta(seconds=(encoded.frame_count - 1) / encoded.frames_per_second)
    past_the_end = encoded.frame_at(moment=encoded.duration + VIDEO_LENGTH)
    assert (past_the_end.pixels == encoded.frame_at(moment=last).pixels).all()


def test_a_file_without_frames_has_nothing_to_read(tmp_path: Path) -> None:
    """
    A file that does not exist raises :class:`NothingToRead` when a frame is asked of it.
    """
    with pytest.raises(NothingToRead):
        VideoFile(path=tmp_path / "missing.mp4").frame_at(moment=timedelta(0))


# %% the program the encoding is done by


def test_the_program_runs_quietly_with_the_arguments_given_after_its_own() -> None:
    """
    The command starts with the program's path and ends with the arguments given, its
    own options in between.
    """
    program = FfmpegEncoderProgram(path=Path("ffmpeg"))
    arguments = ["-i", "in.mkv", "out.mp4"]
    command = program.command(arguments=arguments)
    assert command[0] == str(program.path)
    assert command[-len(arguments) :] == arguments

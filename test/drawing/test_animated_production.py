"""
A video mixing a slide, an animated scene said over and a picture held, made end to end
in the dark theme with boxed captions and a progress bar over it.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from krrood_image.image import ColorImage
from krrollywood.animation import AnimatedScene
from krrollywood.cache import SceneCache
from krrollywood.captions import BoxedCaption
from krrollywood.drawing import AnimationPalette, ManimRenderer, RenderQuality
from krrollywood.encoding import EncoderPreset, H264Encoder, VideoFile
from krrollywood.frame import Resolution
from krrollywood.narration import NarratedLine, NarratedScene, Storyboard
from krrollywood.overlays import ProgressBar
from krrollywood.paintings import TitleCard
from krrollywood.production import VideoProduction
from krrollywood.slides import SingleFrameSlide, TextCard
from krrollywood.speech import SoundLevel
from krrollywood.theme import VideoTheme
from krrollywood.timeline import TimelineStyle

from ..voices import EvenlyPacedTextToSpeech

RESOLUTION = Resolution.standard()
"""
The size the slides draw at, which every scene of one video shares.
"""

FRAMES_PER_SECOND = 10
"""
A rate low enough to keep the rendering quick.
"""

PAUSE = timedelta(seconds=0.2)
"""
The silence between two lines of one scene, in the storyboard and the animated scene
alike.
"""

VOICE = EvenlyPacedTextToSpeech(
    time_per_word=timedelta(seconds=0.25),
    sample_rate=16_000,
    level=SoundLevel(decibels=-20.0),
)
"""
A voice at a rate an audio encoder takes, quiet enough not to clip.
"""


def gradient() -> ColorImage:
    """
    :return: A picture that changes across the frame, so there is something to encode.
    """
    pixels = RESOLUTION.blank(grey=0).pixels.copy()
    pixels[..., 0] = np.linspace(0, 255, RESOLUTION.width, dtype=np.uint8)
    return ColorImage(pixels=pixels)


def mixed_storyboard(*, cache_root: Path) -> Storyboard:
    """
    :param cache_root: Where the animated scene keeps its frames.
    :return: A title card, an animated scene said over and a picture, in the dark theme.
    """
    lines = (
        NarratedLine(written="An animated scene."),
        NarratedLine(written="Paced by this line."),
    )
    return Storyboard(
        scenes=[
            NarratedScene(
                role_taker=TextCard(
                    heading="A mixed video",
                    line="two ways to draw",
                    held_for=timedelta(seconds=1),
                    theme=VideoTheme.dark(),
                ),
                lines=(NarratedLine(written="This video draws its scenes two ways."),),
            ),
            NarratedScene(
                role_taker=AnimatedScene(
                    renderer=ManimRenderer(
                        painting=TitleCard(
                            heading="Animated", standfirst="in a mixed video"
                        ),
                        palette=AnimationPalette.from_theme(theme=VideoTheme.dark()),
                        cache=SceneCache(name="test_mixed_video", root=cache_root),
                        quality=RenderQuality.LOW,
                    ),
                    lines=lines,
                    voice=VOICE,
                    pause=PAUSE,
                    resolution=RESOLUTION,
                    frames_per_second=FRAMES_PER_SECOND,
                ),
                lines=lines,
            ),
            NarratedScene(
                role_taker=SingleFrameSlide(
                    picture=gradient(), held_for=timedelta(seconds=1)
                )
            ),
        ],
        pause=PAUSE,
    )


def production(*, cache_root: Path) -> VideoProduction:
    """
    :param cache_root: Where the animated scene keeps its frames.
    :return: The mixed storyboard made quickly by the test voice, with boxed captions and
        a progress bar.
    """
    return VideoProduction(
        storyboard=mixed_storyboard(cache_root=cache_root),
        voice=VOICE,
        timeline_style=TimelineStyle(
            frames_per_second=FRAMES_PER_SECOND,
            dissolve=timedelta(seconds=0.2),
            overlays=[ProgressBar(theme=VideoTheme.dark())],
        ),
        captions=BoxedCaption(),
        encoder=H264Encoder(preset=EncoderPreset.FAST),
    )


@pytest.fixture(scope="module")
def cache_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Where the animated scene keeps its frames, shared so it is drawn once.
    """
    return tmp_path_factory.mktemp("mixed_cache")


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory, cache_root: Path) -> VideoFile:
    """
    The mixed video, made once.
    """
    return production(cache_root=cache_root).written_to(
        path=tmp_path_factory.mktemp("mixed") / "mixed.mp4"
    )


# %% the video that comes out


def test_the_mixed_video_plays_at_the_size_and_rate_it_was_given(
    mixed: VideoFile,
) -> None:
    """
    The animated scene shares the size and rate of the slides around it.
    """
    assert mixed.resolution == RESOLUTION
    assert mixed.frames_per_second == pytest.approx(FRAMES_PER_SECOND)


def test_the_mixed_video_lasts_as_long_as_its_scenes(
    mixed: VideoFile, cache_root: Path
) -> None:
    """
    The file is as long as the narrated timeline, to within a frame and a half.
    """
    timeline = production(cache_root=cache_root).narrated_timeline()

    assert mixed.duration.total_seconds() == pytest.approx(
        timeline.duration.total_seconds(), abs=1.5 / FRAMES_PER_SECOND
    )


def test_the_progress_bar_runs_over_every_scene(mixed: VideoFile) -> None:
    """
    The bar along the top has grown between the start and the end of the video.
    """
    thickness = ProgressBar().thickness
    early = mixed.frame_at(moment=timedelta(seconds=0.1)).pixels[:thickness]
    late = mixed.frame_at(moment=mixed.duration * 0.9).pixels[:thickness]

    assert not np.array_equal(early, late)

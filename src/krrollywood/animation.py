"""
An animated scene paced by the narration said over it: one beat per line, the steps of a
beat scaled down to fit it and never stretched, and the rest of the beat waited out.

Nothing here draws, so the beats are measured without the drawing library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property

from krrood_image.image import ColorImage
from typing_extensions import Any, Sequence

from krrollywood.exceptions import BeatMiscount
from krrollywood.frame import Resolution
from krrollywood.narration import NarratedLine
from krrollywood.speech import TextToSpeech
from krrollywood.video import Video

# %% one step of a beat


@dataclass(frozen=True, kw_only=True)
class AnimationStep:
    """
    One step of a beat: whatever plays together.
    """

    length: timedelta = timedelta(seconds=1)
    """
    How long the step runs where its beat has room for it; the steps of a beat that ask
    for more time than it has are scaled down together.
    """

    drawn: tuple[Any, ...] = ()
    """
    What the drawing library plays for the step, each either something it can play or
    something returning one once the steps before have run; a step with none waits.
    """


# %% one beat


@dataclass(frozen=True, kw_only=True)
class NarrationBeat:
    """
    The time one line of narration gives a scene to play its steps in.
    """

    line: NarratedLine
    """
    The line said over the beat.
    """

    said_for: timedelta
    """
    How long the voice takes to say the line.
    """

    pause: timedelta
    """
    The silence after the line, before the next begins.
    """

    shortest_step: timedelta = timedelta(seconds=1 / 15)
    """
    How long the shortest step runs, so a beat of many steps still shows each.
    """

    headroom: timedelta = timedelta(seconds=0.1)
    """
    The time kept free at the end of a beat, so its last step ends before the next line
    begins.
    """

    @property
    def duration(self) -> timedelta:
        """
        How long the beat lasts.
        """
        return self.said_for + self.pause

    def step_lengths(self, *, steps: Sequence[AnimationStep]) -> list[timedelta]:
        """
        :param steps: The steps of this beat, in order.
        :return: How long each step runs: its length, scaled down with the others where
            the steps together ask for more time than the beat has, and left alone where
            they ask for less.
        """
        asked = sum((step.length for step in steps), timedelta(0))
        if not asked:
            return []
        room = max(self.duration - self.headroom, timedelta(0))
        scale = min(1.0, room / asked)
        return [max(step.length * scale, self.shortest_step) for step in steps]

    def time_left(self, *, steps: Sequence[AnimationStep]) -> timedelta:
        """
        :param steps: The steps of this beat, in order.
        :return: How much of the beat is left once its steps have played, waited out so
            the next beat starts with its line.
        """
        played = sum(self.step_lengths(steps=steps), timedelta(0))
        return max(self.duration - played, timedelta(0))


# %% the beats of one scene


@dataclass(frozen=True, kw_only=True)
class BeatSchedule:
    """
    The beats one scene plays against, in order.
    """

    beats: tuple[NarrationBeat, ...]
    """
    One beat per line of narration said over the scene.
    """

    @classmethod
    def from_lines(
        cls,
        *,
        lines: Sequence[NarratedLine],
        voice: TextToSpeech,
        pause: timedelta,
    ) -> BeatSchedule:
        """
        :param lines: The lines said over the scene, in order.
        :param voice: What says them, measured for how long each takes.
        :param pause: How long it is between one line and the next.
        :return: One beat per line, each as long as its line and the pause.
        """
        return cls(
            beats=tuple(
                NarrationBeat(
                    line=line,
                    said_for=line.spoken_by(voice=voice).duration,
                    pause=pause,
                )
                for line in lines
            )
        )

    @property
    def duration(self) -> timedelta:
        """
        How long every beat together lasts.
        """
        return sum((beat.duration for beat in self.beats), timedelta(0))

    def check_played(self, *, played_beats: int) -> None:
        """
        :param played_beats: How many beats the scene played.
        :raises BeatMiscount: If that is not one beat per line.
        """
        if played_beats != len(self.beats):
            raise BeatMiscount(played_beats=played_beats, line_count=len(self.beats))


# %% what draws the frames


@dataclass(kw_only=True)
class AnimationRenderer(ABC):
    """
    Whatever turns a scene's beats into the frames it plays.
    """

    @abstractmethod
    def drawn_frames(
        self,
        *,
        schedule: BeatSchedule,
        resolution: Resolution,
        frames_per_second: int,
    ) -> list[ColorImage]:
        """
        :param schedule: The beats the scene plays against.
        :param resolution: The size every frame has.
        :param frames_per_second: The rate the frames are drawn at.
        :return: Every frame of the scene, in order.
        """


# %% the scene


@dataclass(kw_only=True)
class AnimatedScene(Video):
    """
    A drawn scene, its steps paced by the lines said over it.

    It is drawn once and keeps its frames, reading them back for every moment asked of
    it, so the picture is compressed only where the video is encoded.
    """

    renderer: AnimationRenderer
    """
    What draws the frames.
    """

    lines: tuple[NarratedLine, ...]
    """
    The lines said over the scene, one beat each.
    """

    voice: TextToSpeech
    """
    What says them, measured for how long each takes.
    """

    pause: timedelta
    """
    How long it is between one line and the next, as the storyboard leaves it.
    """

    resolution: Resolution = field(default_factory=Resolution.standard)
    """
    The size every frame has.
    """

    frames_per_second: int = 25
    """
    The rate the scene is drawn at: the timeline's, so no frame is skipped or shown
    twice.
    """

    @cached_property
    def schedule(self) -> BeatSchedule:
        """
        The beats this scene plays against.
        """
        return BeatSchedule.from_lines(
            lines=self.lines, voice=self.voice, pause=self.pause
        )

    @cached_property
    def frames(self) -> list[ColorImage]:
        """
        Every frame of the scene, drawn on the first reading and kept after it.
        """
        return self.renderer.drawn_frames(
            schedule=self.schedule,
            resolution=self.resolution,
            frames_per_second=self.frames_per_second,
        )

    @property
    def duration(self) -> timedelta:
        """
        How long the drawn scene lasts.
        """
        return timedelta(seconds=len(self.frames) / self.frames_per_second)

    def frame_at(self, *, moment: timedelta) -> ColorImage:
        """
        :param moment: A moment of the scene, from its start.
        :return: The frame drawn for that moment.
        """
        index = int(moment.total_seconds() * self.frames_per_second)
        return self.frames[min(index, len(self.frames) - 1)]

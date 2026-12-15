"""
A renderer for tests: it draws no picture, only frames numbered in their grey, so a test
reads back which frame an animated scene showed without Manim.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood_image.image import ColorImage

from krrollywood.animation import AnimationRenderer, BeatSchedule
from krrollywood.frame import Resolution


@dataclass(kw_only=True)
class NumberedFramesRenderer(AnimationRenderer):
    """
    Draws as many frames as the beats last, each a single grey that is its number.
    """

    drawings: int = 0
    """
    How many times it has been asked to draw.
    """

    def drawn_frames(
        self,
        *,
        schedule: BeatSchedule,
        resolution: Resolution,
        frames_per_second: int,
    ) -> list[ColorImage]:
        self.drawings += 1
        count = round(schedule.duration.total_seconds() * frames_per_second)
        return [resolution.blank(grey=index % 256) for index in range(count)]

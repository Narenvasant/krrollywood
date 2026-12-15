"""
What is drawn over a whole video rather than one scene of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta


from krrood_image.image import ColorImage
from krrollywood.theme import VideoTheme
from krrollywood.timeline import Overlay


@dataclass(kw_only=True)
class ProgressBar(Overlay):
    """
    A thin bar along the top of every frame, filled in the theme's accent as far as the
    video has played, so it grows on across the scenes as one bar.
    """

    theme: VideoTheme = field(default_factory=VideoTheme.neutral)
    """
    The colours of the bar: the accent for what has played, the panel colour for what
    has not.
    """

    thickness: int = 5
    """
    Pixels the bar is high.
    """

    def drawn_over(
        self, *, frame: ColorImage, moment: timedelta, runs_for: timedelta
    ) -> ColorImage:
        """
        :param frame: The frame of the scenes at that moment.
        :param moment: The moment, from the video's start.
        :param runs_for: How long the video lasts.
        :return: A copy of the frame with the bar drawn along its top.
        """
        width = frame.resolution.width
        played = round(width * min(max(moment / runs_for, 0.0), 1.0))
        drawn = frame.pixels.copy()
        drawn[: self.thickness, :played] = tuple(
            self.theme.accent.to_red_green_blue_bytes()
        )
        drawn[: self.thickness, played:] = tuple(
            self.theme.panel.to_red_green_blue_bytes()
        )
        return ColorImage(pixels=drawn)
